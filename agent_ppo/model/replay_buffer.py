#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
On-policy ReplayBuffer for flat-observation PPO training.

Stores raw observations, actions, rewards, values, log_probs, and dones.
Pre-allocated tensors with circular-buffer wrap-around semantics.
"""

import torch


class ReplayBuffer:
    """Fixed-size on-policy replay buffer for flat observations."""

    def __init__(self, num_envs: int, num_steps: int, action_dim: int,
                 obs_dim: int, device: str = "cpu"):
        self.observations = torch.zeros(num_steps, num_envs, obs_dim, device=device)
        self.actions = torch.zeros(num_steps, num_envs, action_dim, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, device=device)
        self.values = torch.zeros(num_steps, num_envs, device=device)
        self.log_probs = torch.zeros(num_steps, num_envs, device=device)
        self.dones = torch.zeros(num_steps, num_envs, device=device)

        self._num_steps = num_steps
        self.step: int = 0
        self.is_full: bool = False

    def add(self, observations, actions, rewards, values, log_probs, dones):
        """Add one step of experience for all environments."""
        if self.step >= self._num_steps:
            self.is_full = True
            self.step = 0

        idx = self.step
        self.observations[idx].copy_(observations)
        self.actions[idx].copy_(actions)
        self.rewards[idx].copy_(rewards)
        self.values[idx].copy_(values)
        self.log_probs[idx].copy_(log_probs)
        self.dones[idx].copy_(dones)
        self.step += 1

    def get(self) -> dict:
        """Return all stored experience as a dict of tensors."""
        if self.step == 0 and not self.is_full:
            raise ValueError("ReplayBuffer is empty — call add() before get().")

        actual_steps = self._num_steps if self.is_full else self.step
        s = slice(0, actual_steps)

        return {
            "observations": self.observations[s],
            "actions": self.actions[s],
            "rewards": self.rewards[s],
            "values": self.values[s],
            "log_probs": self.log_probs[s],
            "dones": self.dones[s],
        }

    def clear(self):
        """Zero out all tensors and reset state."""
        self.observations.zero_()
        self.actions.zero_()
        self.rewards.zero_()
        self.values.zero_()
        self.log_probs.zero_()
        self.dones.zero_()
        self.step = 0
        self.is_full = False
