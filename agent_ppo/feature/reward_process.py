#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################


import torch
import torch.nn.functional as F

from agent_ppo.conf.conf import Config
from isaac_env.reward_provider_base import RewardProviderBase

ARENA_SIZE = torch.tensor([5.0, 5.0, 3.0])


class RewardProcess(RewardProviderBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._history = {}
        self._step_cache = {}

    def bind_reward_state(self, reward_state):
        previous_num_envs = self._history.get("phase").shape[0] if self._history else None
        super().bind_reward_state(reward_state)
        current_num_envs = (
            int(reward_state.num_envs) if reward_state is not None and hasattr(reward_state, "num_envs") else None
        )
        force_reset = previous_num_envs is None or current_num_envs is None or previous_num_envs != current_num_envs
        self._ensure_history(force_reset=force_reset)
        self._step_cache = {}

    def _env(self):
        if self.reward_state is None:
            raise RuntimeError("RewardProcess requires a bound env before computing rewards.")
        return self.reward_state

    @staticmethod
    def _mask_to_float(mask: torch.Tensor) -> torch.Tensor:
        return mask.float().view(-1)

    def _ensure_history(self, force_reset: bool = False):
        env = self._env()
        num_envs = int(env.num_envs)
        device = env.device

        if force_reset or not self._history or self._history["goal_distance"].shape[0] != num_envs:
            self._history = {
                "goal_distance": torch.zeros(num_envs, device=device),
                "phase": torch.full((num_envs,), -1, dtype=torch.long, device=device),
                "episode_step": torch.full((num_envs,), -1, dtype=torch.long, device=device),
                "initialized": torch.zeros(num_envs, dtype=torch.bool, device=device),
            }
            self._step_cache = {}

    def _drone_state(self):
        return self._env().drone_state

    def _drone_pos(self):
        return self._drone_state()[..., :3]

    def _current_step_id(self):
        return self._env().progress_buf.long().view(-1)

    def _prepare_step_context(self):
        env = self._env()
        self._ensure_history()

        step_id = self._current_step_id()
        current_phase = env.phase.long().view(-1)
        drone_pos = self._drone_pos()
        goal_position = env.goal_marker_positions
        goal_distance = torch.norm(goal_position - drone_pos, dim=-1).view(-1)

        history = self._history
        # Treat the first visible step or a time rollback as a fresh history baseline.
        # 将首个可见 step 或时间回退视为新的历史基线。
        reset_mask = (~history["initialized"]) | (step_id <= 1) | (step_id < history["episode_step"])
        if reset_mask.any():
            history["goal_distance"][reset_mask] = goal_distance[reset_mask]
            history["phase"][reset_mask] = current_phase[reset_mask]

        return {
            "goal_distance": goal_distance,
            "phase": current_phase,
            "step_id": step_id,
        }

    def _update_step_cache(self):
        env = self._env()
        ctx = self._prepare_step_context()
        history = self._history
        cached_step_id = self._step_cache.get("step_id")
        if cached_step_id is not None and torch.equal(cached_step_id, ctx["step_id"]):
            return self._step_cache

        reset_mask = (~history["initialized"]) | (ctx["step_id"] <= history["episode_step"])
        reset_mask = reset_mask.bool()
        nav_mask = ctx["phase"] == env.nav_phase

        raw_goal_progress = torch.clamp(
            history["goal_distance"] - ctx["goal_distance"],
            min=-env.arrival_radius,
            max=env.arrival_radius,
        )
        goal_progress = torch.where(reset_mask, torch.zeros_like(raw_goal_progress), raw_goal_progress)
        goal_progress = goal_progress * nav_mask.float()
        enter_hover = (history["phase"] == env.nav_phase) & (ctx["phase"] == env.hover_phase) & (~reset_mask)

        history["goal_distance"].copy_(ctx["goal_distance"])
        history["phase"].copy_(ctx["phase"])
        history["episode_step"].copy_(ctx["step_id"])
        history["initialized"].fill_(True)

        # late_stage：步数 >= nav_max_steps * 75%，终点奖励用折扣替代屏蔽
        remaining = (env.waypoint_visited < 0.5) & env.active_waypoint_mask
        remaining_count = remaining.sum(dim=-1).float()
        has_remaining = (remaining_count > 0).float()
        total_wp = env.active_waypoint_mask.sum(dim=-1).float().clamp(min=1.0)
        collected_count = total_wp - remaining_count
        discount = collected_count / total_wp

        late_threshold = int(Config.NAV_MAX_STEPS * 0.75)
        late_stage = (ctx["step_id"] >= late_threshold).float()
        goal_factor = torch.where(late_stage > 0.5, discount, 1.0 - has_remaining)

        self._step_cache = {
            "step_id": ctx["step_id"].clone(),
            "goal_progress": goal_progress,
            "enter_hover": enter_hover.float(),
            "goal_factor": goal_factor,
        }
        return self._step_cache

    def _reward_target_progress(self, **kwargs):
        env = self._env()
        scale = Config.REWARD_DISTANCE_SCALE
        multiplier = Config.DISTANCE_REWARD_MULTIPLIER
        cache = self._update_step_cache()
        target_progress = cache["goal_progress"] / max(float(env.arrival_radius), 1.0e-6)
        return target_progress * scale * multiplier * cache["goal_factor"]

    def _reward_goal_reached(self, **kwargs):
        cache = self._update_step_cache()
        return cache["enter_hover"] * Config.GOAL_REACHED_REWARD * cache["goal_factor"]

    def _reward_in_arena(self, **kwargs):
        env = self._env()
        out_of_bounds = env._compute_out_of_bounds(self._drone_pos())
        in_arena_reward = Config.IN_ARENA_REWARD
        out_of_arena_penalty = Config.OUT_OF_ARENA_PENALTY
        return torch.where(
            out_of_bounds.view(-1),
            torch.full((env.num_envs,), -out_of_arena_penalty, device=env.device),
            torch.full((env.num_envs,), in_arena_reward, device=env.device),
        )

    def _reward_obstacle_proximity(self, **kwargs):
        env = self._env()
        N = int(env.num_envs)
        drone_pos = self._drone_pos().reshape(N, 3)
        velocity = env.drone_state[..., 7:10].reshape(N, 3)
        hover_mask = (env.phase.reshape(-1) == env.hover_phase).float()

        # ── 障碍物：预期制动距离 + 静态安全边距 ──
        obs_pos = env.obstacle_positions.reshape(N, 8, 3)
        obs_radii = env.obstacle_radii.reshape(N, 8)
        obs_active = env.active_obstacle_mask.reshape(N, 8)

        obs_rpos = obs_pos - drone_pos.unsqueeze(1)  # (N, 8, 3)
        obs_dist_center = obs_rpos.norm(dim=-1)  # (N, 8)
        obs_dist_surface = obs_dist_center - obs_radii - env.drone_radius  # (N, 8)

        # 接近速度：速度在 drone→obstacle 方向的分量（仅正值）
        obs_dir = obs_rpos / obs_dist_center.unsqueeze(-1).clamp(min=1e-6)
        approach_speed = (velocity.unsqueeze(1) * obs_dir).sum(dim=-1).clamp(min=0)

        # 预期制动距离 = v² / (2a)
        braking_dist = approach_speed ** 2 / (2.0 * Config.R_OBSTACLE_MAX_DECEL)

        # 动态安全边距 = 静态边距 + 制动距离
        dynamic_safe = Config.R_OBSTACLE_SAFE_MARGIN + braking_dist
        obs_penalty = F.relu(dynamic_safe - obs_dist_surface) * obs_active.float()
        max_obs_penalty = obs_penalty.max(dim=-1).values

        # ── 墙壁：同样的动态安全边距 ──
        arena = ARENA_SIZE.to(drone_pos.device)
        dp = drone_pos
        wall_dists = torch.stack([
            dp[:, 0] - 0.05, arena[0] - dp[:, 0] - 0.05,
            dp[:, 1] - 0.05, arena[1] - dp[:, 1] - 0.05,
            dp[:, 2] - 0.05, arena[2] - dp[:, 2] - 0.05,
        ], dim=-1)
        wall_approach_speed = torch.stack([
            -velocity[:, 0], velocity[:, 0],
            -velocity[:, 1], velocity[:, 1],
            -velocity[:, 2], velocity[:, 2],
        ], dim=-1).clamp(min=0)
        wall_braking = wall_approach_speed ** 2 / (2.0 * Config.R_OBSTACLE_MAX_DECEL)
        wall_dynamic_safe = Config.R_OBSTACLE_SAFE_MARGIN + wall_braking
        wall_penalty = F.relu(wall_dynamic_safe - wall_dists)
        max_wall_penalty = wall_penalty.max(dim=-1).values

        phase_weight = 1.0 - hover_mask * 0.3
        return -Config.R_OBSTACLE_PROXIMITY * (max_obs_penalty + max_wall_penalty) * phase_weight


__all__ = ["RewardProcess"]
