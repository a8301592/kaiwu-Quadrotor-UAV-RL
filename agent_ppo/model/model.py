#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
ObservationProcessor + ActorCritic for drone obstacle navigation.

Feature pipeline:
    95-dim raw obs → ObservationProcessor → 66-dim structured features → MLP Actor/Critic

Architecture:
    Actor:  66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 4   (Gaussian mean)
    Critic: 66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 1   (state value)
    log_std: independent learnable parameter, initialized to 0.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# =========================================================================
# Observation Preprocessor — pure tensor ops, no learnable parameters
# =========================================================================

class ObservationProcessor:
    """从 95 维原始观测中提取结构化特征（66 维）。

    95-dim observation layout (OmniDrones):
        target_rpos:      [0:3]     goal/endpoint relative position
        obstacle_rpos:    [3:27]    8 × 3 obstacle relative positions
        linear_velocity:  [27:30]   (vx, vy, vz)
        angular_velocity: [30:33]   (wx, wy, wz)
        rotation_matrix:  [33:42]   9-dim flattened 3×3 rotation
        hover_timer:      [42:43]   hover phase elapsed time
        obstacle_radii:   [43:51]   8 obstacle radii
        start_rpos:       [51:54]   start position relative offset
        goal_rpos:        [54:57]   final goal relative position
        phase_onehot:     [57:59]   [nav, hover] one-hot
        waypoint_rpos:    [59:83]   8 × 3 waypoint relative positions
        waypoint_visited: [83:91]   8 visited flags
        time_encoding:    [91:95]   4-dim time progress

    Output feature vector layout (66 dims):
        [ 0: 1] heading_alignment        (1)  — cosine(vel_dir, active_target_dir)
        [ 1: 4] linear_velocity          (3)
        [ 4: 7] angular_velocity         (3)
        [ 7:16] rotation_matrix          (9)
        [16:17] hover_timer              (1)
        [17:19] phase_onehot             (2)
        [19:23] time_encoding            (4)
        [23:63] sorted_obstacle_feats    (40) — 8 × (rel_pos(3) + radius(1) + dist(1))
        [63:66] active_target            (3)  — nearest pending waypoint or goal
    """

    _SLICE_TARGET = slice(0, 3)
    _SLICE_OBS_RPOS = slice(3, 27)
    _SLICE_LIN_VEL = slice(27, 30)
    _SLICE_ANG_VEL = slice(30, 33)
    _SLICE_ROT_MAT = slice(33, 42)
    _SLICE_HOVER = slice(42, 43)
    _SLICE_OBS_RADII = slice(43, 51)
    _SLICE_PHASE = slice(57, 59)
    _SLICE_WP_RPOS = slice(59, 83)
    _SLICE_WP_VIS = slice(83, 91)
    _SLICE_TIME = slice(91, 95)

    NUM_OBSTACLES = 8
    NUM_WAYPOINTS = 8

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return self.process(obs)

    def process(self, obs: torch.Tensor) -> torch.Tensor:
        """Process raw observations into structured features.

        Args:
            obs: (B, 95) raw observation tensor.

        Returns:
            features: (B, 66) structured feature tensor.
        """
        B = obs.shape[0]

        # ---- Drone kinematics ----
        vel = obs[:, self._SLICE_LIN_VEL]       # (B, 3)
        ang_vel = obs[:, self._SLICE_ANG_VEL]   # (B, 3)
        rot = obs[:, self._SLICE_ROT_MAT]       # (B, 9)
        hover = obs[:, self._SLICE_HOVER]       # (B, 1)
        phase = obs[:, self._SLICE_PHASE]       # (B, 2)
        time_enc = obs[:, self._SLICE_TIME]     # (B, 4)

        # ---- Sorted obstacles (40 dims) ----
        # 8 × (rel_pos(3) + radius(1) + euclidean_dist(1)), sorted nearest-first.
        obs_rpos = obs[:, self._SLICE_OBS_RPOS].reshape(B, self.NUM_OBSTACLES, 3)
        obs_radii = obs[:, self._SLICE_OBS_RADII]                    # (B, 8)
        distances = obs_rpos.norm(dim=-1)                             # (B, 8)

        # Inactive obstacles (radius == 0) pushed to the end.
        active = obs_radii > 0
        sort_dist = torch.where(active, distances, torch.full_like(distances, 1e6))
        sort_idx = sort_dist.argsort(dim=-1)                          # (B, 8) ascending

        idx3 = sort_idx.unsqueeze(-1).expand(-1, -1, 3)              # (B, 8, 3)
        sorted_rpos = obs_rpos.gather(1, idx3)                       # (B, 8, 3)
        sorted_radii = obs_radii.gather(1, sort_idx).unsqueeze(-1)   # (B, 8, 1)
        sorted_dist = distances.gather(1, sort_idx).unsqueeze(-1)    # (B, 8, 1)

        obstacle_feats = torch.cat(
            [sorted_rpos, sorted_radii, sorted_dist], dim=-1
        ).reshape(B, 40)                                              # (B, 40)

        # ---- Nearest unvisited waypoint ----
        wp_rpos = obs[:, self._SLICE_WP_RPOS].reshape(B, self.NUM_WAYPOINTS, 3)
        wp_visited = obs[:, self._SLICE_WP_VIS]                      # (B, 8)
        wp_dist = wp_rpos.norm(dim=-1)                                # (B, 8)

        unvisited = (wp_visited < 0.5) & (wp_dist > 1e-4)
        masked_dist = torch.where(
            unvisited, wp_dist, torch.full_like(wp_dist, 1e6)
        )
        nearest_idx = masked_dist.argmin(dim=-1)                      # (B,)

        batch_idx = torch.arange(B, device=obs.device)
        nearest_wp = wp_rpos[batch_idx, nearest_idx]                  # (B, 3)

        # ---- Active target: dynamic navigation goal (3 dims) ----
        # 导航阶段有未访问途径点→指向最近航点；否则（含悬停阶段）→锁死终点
        target = obs[:, self._SLICE_TARGET]                           # (B, 3)
        has_pending = unvisited.any(dim=-1, keepdim=True)             # (B, 1)
        is_nav_phase = phase[:, 0:1] > 0.5                            # (B, 1) bool
        valid_pending = has_pending & is_nav_phase                    # (B, 1)
        active_target = torch.where(valid_pending, nearest_wp, target)  # (B, 3)

        # ---- Heading alignment (1 dim) ----
        # Cosine similarity between velocity direction and active target direction.
        vel_dir = vel / (vel.norm(dim=-1, keepdim=True) + 1e-5)
        target_dir = active_target / (active_target.norm(dim=-1, keepdim=True) + 1e-5)
        heading_alignment = (vel_dir * target_dir).sum(dim=-1, keepdim=True)  # (B, 1)

        # ---- Concatenate ----
        features = torch.cat([
            heading_alignment,  #  1   [0:1]
            vel,                #  3   [1:4]
            ang_vel,            #  3   [4:7]
            rot,                #  9   [7:16]
            hover,              #  1   [16:17]
            phase,              #  2   [17:19]
            time_enc,           #  4   [19:23]
            obstacle_feats,     # 40   [23:63]
            active_target,      #  3   [63:66]
        ], dim=-1)  # Total: 66

        return features


# =========================================================================
# Actor-Critic Network (stateless)
# =========================================================================

class ActorCritic(nn.Module):
    """Stateless MLP Actor-Critic with observation preprocessing.

    Actor:  66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 4
    Critic: 66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 1  (no value clipping)
    log_std: nn.Parameter(action_dim), initialized to 0.

    Actions are clamped to [-1, 1] for environment execution (in train_workflow).
    No distribution state is stored — fully safe for DDP / deepcopy.
    """

    FEAT_DIM = 66

    def __init__(self, obs_dim=95, action_dim=4):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.processor = ObservationProcessor()

        d = self.FEAT_DIM

        # Actor layers
        self.actor_fc1 = nn.Linear(d, 256)
        self.actor_fc2 = nn.Linear(256, 256)
        self.actor_fc3 = nn.Linear(256, 128)
        self.actor_out = nn.Linear(128, action_dim)

        # Critic layers
        self.critic_fc1 = nn.Linear(d, 256)
        self.critic_fc2 = nn.Linear(256, 256)
        self.critic_fc3 = nn.Linear(256, 128)
        self.critic_out = nn.Linear(128, 1)

        # Independent learnable log_std, initialized to 0 → std = 1.0
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        Normal.set_default_validate_args = False
        self._init_weights()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_weights(self):
        """Orthogonal init: hidden sqrt(2), actor-out 0.01, critic-out 1.0."""
        gain_hidden = math.sqrt(2.0)

        for layer in (self.actor_fc1, self.actor_fc2, self.actor_fc3):
            nn.init.orthogonal_(layer.weight, gain=gain_hidden)
            nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)
        nn.init.constant_(self.actor_out.bias, 0.0)

        for layer in (self.critic_fc1, self.critic_fc2, self.critic_fc3):
            nn.init.orthogonal_(layer.weight, gain=gain_hidden)
            nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(self.critic_out.weight, gain=1.0)
        nn.init.constant_(self.critic_out.bias, 0.0)

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _actor_forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.actor_fc1(feats))
        x = F.elu(self.actor_fc2(x))
        x = F.elu(self.actor_fc3(x))
        return self.actor_out(x)

    def _critic_forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = F.elu(self.critic_fc1(feats))
        x = F.elu(self.critic_fc2(x))
        x = F.elu(self.critic_fc3(x))
        return self.critic_out(x)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(self, obs: torch.Tensor):
        """Forward pass: process obs → sample actions → compute values & log-probs.

        Args:
            obs: (B, 95) raw observation tensor.

        Returns:
            actions:   (B, action_dim) — raw (unclamped) for PPO consistency
            values:    (B,)
            log_probs: (B,)
        """
        feats = self.processor(obs)
        action_mean = self._actor_forward(feats)
        values = self._critic_forward(feats).squeeze(-1)

        std = torch.exp(self.log_std)
        dist = Normal(action_mean, std)

        # 原始采样，不 clamp — 保证 log_prob 与 PPO 重要性采样一致
        raw_actions = dist.sample()
        log_probs = dist.log_prob(raw_actions).sum(dim=-1)

        return raw_actions, values, log_probs

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """Stateless evaluation for PPO update: log-probs and entropy.

        Args:
            obs:     (B, 95) raw observation tensor.
            actions: (B, action_dim) actions taken during rollout.

        Returns:
            log_probs: (B,)
            entropy:   (B,)
        """
        feats = self.processor(obs)
        action_mean = self._actor_forward(feats)
        std = torch.exp(self.log_std)
        dist = Normal(action_mean, std)

        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, entropy

    def evaluate(self, obs: torch.Tensor) -> torch.Tensor:
        """State-value estimate (pure linear output, no clipping)."""
        feats = self.processor(obs)
        return self._critic_forward(feats).squeeze(-1)

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action for evaluation, clamped to [-1, 1]."""
        with torch.no_grad():
            feats = self.processor(obs)
            action_mean = self._actor_forward(feats)
        return action_mean.clamp(-1.0, 1.0)

    def train(self, mode=True):
        super().train(mode)
        return self

    def test(self):
        return self.eval()
