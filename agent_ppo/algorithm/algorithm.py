#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO algorithm implementation for Drone Obstacle Navigation.
无人机避障导航 PPO 算法实现。
"""

import torch
import torch.optim as optim
import os
from agent_ppo.conf.conf import Config


class Algorithm:
    def __init__(
        self,
        model,
        device="cuda",
        logger=None,
        monitor=None,
    ):
        self.model = model
        self.device = device
        self.logger = logger
        self.monitor = monitor

        self.gamma = Config.GAMMA
        self.lam = Config.LAM
        self.clip_param = Config.CLIP_PARAM
        self.value_loss_coef = Config.VALUE_LOSS_COEF
        self.entropy_coef = Config.ENTROPY_COEF
        self.max_grad_norm = Config.MAX_GRAD_NORM
        self.num_epochs = Config.NUM_LEARNING_EPOCHS
        self.num_minibatches = Config.NUM_MINI_BATCHES

        # 分组学习率：actor + critic（无共享层）
        actor_params = [p for n, p in self.model.named_parameters()
                        if n.startswith("actor_") or n == "log_std"]
        critic_params = [p for n, p in self.model.named_parameters()
                         if n.startswith("critic_")]

        critic_lr = getattr(Config, "CRITIC_LEARNING_RATE", Config.LEARNING_RATE * 2)
        self.optimizer = optim.Adam([
            {"params": actor_params, "lr": Config.LEARNING_RATE},
            {"params": critic_params, "lr": critic_lr},
        ])

        # 学习率衰减调度器
        if getattr(Config, "LR_DECAY_ENABLED", False):
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=Config.LR_DECAY_STEP,
                gamma=Config.LR_DECAY_RATE,
            )
        else:
            self.scheduler = None

    def step_scheduler(self):
        """推进学习率调度器一步。"""
        if self.scheduler is not None:
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            lr_min = getattr(Config, "LR_MIN", 1e-6)
            if current_lr < lr_min:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_min

    def compute_gae(self, rewards, values, dones, next_values):
        """Compute Generalized Advantage Estimation (GAE).
        计算广义优势估计（GAE）。

        Args:
            rewards: [num_steps, num_envs] reward sequence.
            values: [num_steps, num_envs] value estimates.
            dones: [num_steps, num_envs] episode termination flags.
            next_values: [num_envs] value estimate of the last step.

        Returns:
            returns: [num_steps, num_envs] discounted returns.
            advantages: [num_steps, num_envs] advantage estimates.
        """
        num_steps = rewards.shape[0]
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)

        gae = 0
        for step in reversed(range(num_steps)):
            if step == num_steps - 1:
                next_non_terminal = 1.0 - dones[step].float()
                next_value = next_values
            else:
                next_non_terminal = 1.0 - dones[step].float()
                next_value = values[step + 1]

            delta = rewards[step] + self.gamma * next_value * next_non_terminal - values[step]
            gae = delta + self.gamma * self.lam * next_non_terminal * gae
            advantages[step] = gae
            returns[step] = gae + values[step]

        return returns, advantages

    def prepare_training_data(self, replay_buffer, next_values):
        """Prepare flattened training data from ReplayBuffer with GAE computation.

        Args:
            replay_buffer: ReplayBuffer instance.
            next_values: [num_envs] value estimate of the last step.

        Returns:
            Dict with flattened observation data + PPO scalars.
        """
        data = replay_buffer.get()

        rewards = data["rewards"]
        values = data["values"]
        dones = data["dones"]
        returns, advantages = self.compute_gae(rewards, values, dones, next_values)

        def flat(t):
            if t.dim() == 2:
                return t.reshape(-1)
            elif t.dim() == 3:
                return t.reshape(-1, t.shape[-1])
            return t.reshape(-1)

        return {
            "actions": flat(data["actions"]),
            "old_log_probs": flat(data["log_probs"]),
            "old_values": flat(data["values"]),
            "returns": returns.reshape(-1),
            "advantages": advantages.reshape(-1),
            "observations": flat(data["observations"]),
        }

    def learn(self, training_data):
        """PPO learning update with flat-observation data.

        Args:
            training_data: Dict from prepare_training_data().

        Returns:
            Dictionary of loss metrics and PPO diagnostics.
        """
        actions = training_data["actions"]
        old_log_probs = training_data["old_log_probs"]
        old_values = training_data["old_values"]
        returns = training_data["returns"]
        advantages = training_data["advantages"]
        observations = training_data["observations"]

        total_samples = actions.shape[0]
        batch_size = total_samples // self.num_minibatches

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        sum_policy_loss = 0.0
        sum_value_loss = 0.0
        sum_entropy = 0.0
        sum_total_loss = 0.0
        sum_approx_kl = 0.0
        sum_clip_fraction = 0.0
        num_updates = 0

        for epoch in range(self.num_epochs):
            indices = torch.randperm(total_samples, device=actions.device)

            for i in range(self.num_minibatches):
                start = i * batch_size
                end = start + batch_size
                batch_indices = indices[start:end]

                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_old_values = old_values[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                self.model.train()
                new_log_probs, entropy = self.model.evaluate_actions(batch_obs, batch_actions)
                values = self.model.evaluate(batch_obs)
                entropy = entropy.mean()

                log_ratio = new_log_probs - batch_old_log_probs
                ratio = torch.exp(log_ratio)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 裁剪 value 防止灾难性梯度更新
                values_clipped = batch_old_values + torch.clamp(
                    values - batch_old_values, -self.clip_param, self.clip_param
                )
                value_loss_unclipped = torch.nn.functional.huber_loss(values, batch_returns, delta=10.0)
                value_loss_clipped = torch.nn.functional.huber_loss(values_clipped, batch_returns, delta=10.0)
                value_loss = torch.max(value_loss_unclipped, value_loss_clipped)
                loss = policy_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_fraction = ((ratio - 1.0).abs() > self.clip_param).float().mean().item()

                sum_policy_loss += policy_loss.item()
                sum_value_loss += value_loss.item()
                sum_entropy += entropy.item()
                sum_total_loss += loss.item()
                sum_approx_kl += approx_kl
                sum_clip_fraction += clip_fraction
                num_updates += 1

        n = max(num_updates, 1)
        avg_losses = {
            "policy_loss": round(sum_policy_loss / n, 2),
            "value_loss": round(sum_value_loss / n, 2),
            "entropy_loss": round(sum_entropy / n, 2),
            "total_loss": round(sum_total_loss / n, 2),
        }

        if self.monitor:
            self.monitor.put_data({os.getpid(): avg_losses})
        return avg_losses
