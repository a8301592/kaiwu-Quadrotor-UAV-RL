#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
RewardShaper — agent 侧奖励塑形。

奖励项：
  episode_fail        — 碰撞/出界跳变惩罚（workflow 检测）
  waypoint_collected  — 新途径点奖励
  waypoint_distance   — 途径点距离进展
  all_waypoints_bonus — 全途径点收集完成奖励
  hover_stability     — 位置精度(exp(-5d)) + 线速度惩罚 + 角速度惩罚 + 存活
  action_smoothness   — L2 一阶差分: -λ × ||a_t - a_{t-1}||_2
  action_jerk         — 二阶差分(jerk)
  vel_smoothness      — 加速度变化惩罚
  goal_approach_speed — 导航终点动态刹车减速区（距离×1.5限速）
  time_penalty        — 导航阶段每步时间惩罚

环境侧（reward_process.py）：
  target_progress     — 距离进展
  goal_reached        — 到达终点奖励
  obstacle_proximity  — 障碍物+墙壁动态安全距离
"""

import torch
import torch.nn.functional as F

from agent_ppo.conf.conf import Config

START_POS = torch.tensor([0.5, 2.5, 0.15])


class RewardShaper:
    """有状态的奖励塑形器，跟踪历史用于跳变检测和距离进展。"""

    def __init__(self, num_envs: int, device: str = "cuda", hover_max_steps: int = None):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self._hover_max_steps = hover_max_steps or getattr(Config, "HOVER_MAX_STEPS", 150)
        self._initialized = False
        # 缓存常量 tensor
        self._start_pos = START_POS.to(device).unsqueeze(0)  # (1, 3)
        self._init_state(num_envs)

    def _init_state(self, num_envs: int):
        dev = self.device
        self._prev_wp_visited = torch.zeros(num_envs, 8, device=dev)
        self._prev_wp_count = torch.zeros(num_envs, device=dev)
        self._prev_action = torch.zeros(num_envs, Config.ACTION_DIM, device=dev)
        self._prev_prev_action = torch.zeros(num_envs, Config.ACTION_DIM, device=dev)
        self._prev_closest_wp_dist = torch.zeros(num_envs, device=dev)
        self._prev_vel = torch.zeros(num_envs, 3, device=dev)
        self._prev_accel = torch.zeros(num_envs, 3, device=dev)
        # per-env reset 标记：reset 后第一步跳过进展/跳变计算
        self._fresh_reset = torch.ones(num_envs, device=dev, dtype=torch.bool)
        # 每环境步数计数（用于 late_stage 判定）
        self._step_count = torch.zeros(num_envs, device=dev, dtype=torch.long)

    def _ensure_capacity(self, obs_flat: torch.Tensor):
        B = obs_flat.shape[0]
        if B != self.num_envs:
            self.num_envs = B
            self._init_state(B)

    def compute(self, obs_flat: torch.Tensor, actions_flat: torch.Tensor, stats: dict) -> dict:
        """计算 agent 侧塑形奖励。

        Args:
            obs_flat: (B, 95) 步后观测。
            actions_flat: (B, ACTION_DIM) 本步动作。
            stats: extra_info["stats"]，值是 (B,1) 数组。

        Returns:
            各奖励项 tensor (B,) + "total" 和 "out_of_bounds" 标记。
        """
        self._ensure_capacity(obs_flat)
        B = obs_flat.shape[0]
        dev = self.device
        rewards = {}

        # ── 从观测提取公共数据 ──
        drone_pos = self._start_pos - obs_flat[:, 51:54]  # (B, 3)
        velocity = obs_flat[:, 27:30]                       # (B, 3) 线速度
        ang_vel = obs_flat[:, 30:33]                        # (B, 3) 角速度

        # 阶段
        hover_mask = (obs_flat[:, 58] > 0.5).float()  # hover phase
        nav_mask = (obs_flat[:, 57] > 0.5).float()     # nav phase

        # 目标距离
        goal_dist = obs_flat[:, 0:3].norm(dim=-1)  # (B,)

        # 途径点
        wp_rpos = obs_flat[:, 59:83].reshape(B, 8, 3)   # (B, 8, 3)
        wp_visited = obs_flat[:, 83:91]                   # (B, 8)
        active_wp = wp_rpos.norm(dim=-1) > 1e-4           # (B, 8)

        # 从 stats 提取
        def _stat(key):
            if stats is not None and key in stats:
                return torch.as_tensor(stats[key], device=dev, dtype=torch.float32).reshape(B)
            return torch.zeros(B, device=dev)

        hover_precision = _stat("hover_precision")
        wp_count = _stat("waypoints_visited")

        # reset 后第一步的有效标记
        valid = (~self._fresh_reset).float()

        # late_stage：步数 >= nav_max_steps * 75%，屏蔽途径点奖励
        self._step_count += 1
        late_threshold = int(Config.NAV_MAX_STEPS * 0.75)
        late_stage = (self._step_count >= late_threshold) & (nav_mask > 0.5)
        not_late = (~late_stage).float()

        # ── 1. episode_fail — 已移至 workflow 通过 dones+stats 检测 ──
        rewards["episode_fail"] = torch.zeros(B, device=dev)

        # ── 2. obstacle_proximity — 已移至环境侧 reward_process.py ──

        # ── 3. waypoint_collected — 新途径点奖励（每收集一个 = 1.0/总途径点数） ──
        wp_total = _stat("waypoints_total").clamp(min=1.0)
        per_wp_reward = Config.R_WAYPOINT_COLLECTED / wp_total
        if self._initialized:
            newly_collected = F.relu(wp_count - self._prev_wp_count).clamp(max=5.0)
            rewards["waypoint_collected"] = newly_collected * per_wp_reward * valid * (1.0 - hover_mask) * not_late
        else:
            rewards["waypoint_collected"] = torch.zeros(B, device=dev)

        # ── 4. waypoint_distance — 最近未访问途径点距离进展（3D空间） ──
        wp_dist = wp_rpos.norm(dim=-1)  # (B, 8) 3D距离
        pending = (wp_visited < 0.5) & active_wp  # 未访问且存在
        pending_dist = torch.where(pending, wp_dist, wp_dist.new_full(wp_dist.shape, 1e6))
        closest_wp_dist = pending_dist.min(dim=-1).values  # (B,)

        if self._initialized:
            # 收集航点时目标切换会导致距离跳变，用当前距离重置基线避免负尖峰
            collected = (newly_collected > 0.5) & valid.bool()
            self._prev_closest_wp_dist[collected] = closest_wp_dist[collected]

            wp_progress = torch.clamp(
                self._prev_closest_wp_dist - closest_wp_dist, min=-0.5, max=0.5
            ) * nav_mask * valid
            rewards["waypoint_distance"] = wp_progress * Config.R_WAYPOINT_DISTANCE * not_late
        else:
            rewards["waypoint_distance"] = torch.zeros(B, device=dev)

        # ── 4b. all_waypoints_bonus — 全途径点收集完成奖励 ──
        if self._initialized:
            prev_remaining = F.relu(wp_total.clamp(min=1.0) - self._prev_wp_count)
            curr_remaining = F.relu(wp_total.clamp(min=1.0) - wp_count)
            just_completed_all = ((prev_remaining > 0) & (curr_remaining <= 0)).float()
            rewards["all_waypoints_bonus"] = just_completed_all * Config.R_ALL_WAYPOINTS_BONUS * valid * (1.0 - hover_mask) * not_late
        else:
            rewards["all_waypoints_bonus"] = torch.zeros(B, device=dev)

        # ── 悬停阶段奖励：受 TRAIN_HOVER_ENABLED 控制 ──
        hover_enabled = float(Config.TRAIN_HOVER_ENABLED)
        hover_gate = hover_mask * hover_enabled

        # ── 5. hover_stability — 位置精度+线速度惩罚+角速度惩罚+存活（仅悬停阶段） ──
        # 位置精度奖励：距离负指数，越靠近中心得分呈指数级递增
        hover_pos_reward = torch.exp(-5.0 * goal_dist) * Config.R_HOVER_PROXIMITY_BONUS
        # 线速度惩罚：强烈抑制悬停期间任何位移
        hover_vel_penalty = -Config.R_HOVER_VEL_PENALTY * velocity.norm(dim=-1)
        # 角速度惩罚：抑制机身晃动（消除马桶效应 Toilet Bowl Effect）
        hover_ang_vel_penalty = -Config.R_HOVER_ANG_VEL_PENALTY * ang_vel.norm(dim=-1)
        rewards["hover_stability"] = (
            hover_pos_reward + hover_vel_penalty + hover_ang_vel_penalty + Config.R_HOVER_SURVIVAL_BONUS
        ) * hover_gate

        # ── 6. action_smoothness — L2 范数一阶差分 ──
        if self._initialized:
            action_diff = actions_flat - self._prev_action
            smoothness_penalty = action_diff.norm(dim=-1) * valid  # ||a_t - a_{t-1}||_2
        else:
            action_diff = torch.zeros(B, Config.ACTION_DIM, device=dev)
            smoothness_penalty = torch.zeros(B, device=dev)
        rewards["action_smoothness"] = -Config.R_ACTION_SMOOTHNESS * smoothness_penalty * hover_gate

        # ── 6b. action_jerk — 二阶差分（jerk） ──
        if self._initialized:
            prev_action_diff = self._prev_action - self._prev_prev_action
            jerk = (action_diff - prev_action_diff).norm(dim=-1) * valid  # ||Δa_t - Δa_{t-1}||_2
        else:
            jerk = torch.zeros(B, device=dev)
        rewards["action_jerk"] = -Config.R_ACTION_JERK * jerk * hover_gate

        # ── 6c. vel_smoothness — 速度加速度变化惩罚 ──
        if self._initialized:
            accel = velocity - self._prev_vel  # 线加速度近似
            accel_change = (accel - self._prev_accel).norm(dim=-1) * valid
        else:
            accel_change = torch.zeros(B, device=dev)
        rewards["vel_smoothness"] = -Config.R_VEL_SMOOTHNESS * accel_change * hover_gate

        # ── 7. goal_approach_speed — 导航终点动态刹车减速区 ──
        # 在导航阶段且距离终点 < R_GOAL_APPROACH_RADIUS 时，随距离收紧限速
        in_brake_zone = (goal_dist < Config.R_GOAL_APPROACH_RADIUS) & (nav_mask > 0.5)
        goal_dir = obs_flat[:, 0:3] / goal_dist.clamp(min=1e-6).unsqueeze(-1)  # 终点方向单位向量
        approach_speed = (velocity * goal_dir).sum(dim=-1)                       # 接近速度分量
        max_allowed_speed = goal_dist * 1.5                                       # 距离越近限速越低
        overspeed = F.relu(approach_speed - max_allowed_speed)                    # 仅惩罚超速部分
        rewards["goal_approach_speed"] = -Config.R_GOAL_APPROACH_SPEED * overspeed * in_brake_zone.float()

        # ── 8. time_penalty — 导航阶段每步 -0.01 ──
        rewards["time_penalty"] = -Config.R_TIME_PENALTY * nav_mask

        # ── 更新历史状态 ──
        self._prev_wp_visited.copy_(wp_visited)
        self._prev_wp_count.copy_(wp_count)
        self._prev_prev_action.copy_(self._prev_action)
        self._prev_action.copy_(actions_flat)
        self._prev_closest_wp_dist.copy_(closest_wp_dist)
        if self._initialized:
            self._prev_accel.copy_(velocity - self._prev_vel)
        self._prev_vel.copy_(velocity)
        self._fresh_reset.fill_(False)
        self._initialized = True

        # 求总奖励
        rewards["total"] = sum(v for k, v in rewards.items())
        rewards["out_of_bounds"] = torch.zeros(B, device=dev)
        return rewards

    def reset_env(self, indices: torch.Tensor):
        """重置已完成环境的历史状态。"""
        if indices.numel() == 0:
            return
        idx = indices.long()
        self._prev_wp_visited[idx] = 0
        self._prev_wp_count[idx] = 0
        self._prev_action[idx] = 0
        self._prev_prev_action[idx] = 0
        self._prev_closest_wp_dist[idx] = 0
        self._prev_vel[idx] = 0
        self._prev_accel[idx] = 0
        self._fresh_reset[idx] = True
        self._step_count[idx] = 0
