#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Drone Obstacle Navigation Agent class based on kaiwudrl BaseAgent interface.
"""

import os
import torch
import numpy as np
from kaiwudrl.interface.agent import BaseAgent
from agent_ppo.model.model import ActorCritic
from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device="cuda", logger=None, monitor=None):
        self.device = device
        self.logger = logger
        self.monitor = monitor

        self.action_dim = Config.ACTION_DIM
        self.num_envs = None

        self.model = ActorCritic(
            obs_dim=Config.OBS_DIM_RAW,
            action_dim=Config.ACTION_DIM,
        ).to(device)
        self.algorithm = Algorithm(model=self.model, device=device, logger=logger, monitor=monitor)

    def predict(self, obs):
        """Sample actions for training.

        Args:
            obs: Observation tensor (num_envs, 1, OBS_DIM_RAW) or similar.

        Returns:
            actions, values, log_probs — 3-tuple.
        """
        if isinstance(obs, tuple):
            obs = obs[0]
        if isinstance(obs, np.ndarray):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        elif isinstance(obs, torch.Tensor) and obs.device != torch.device(self.device):
            obs = obs.to(self.device)

        original_shape = obs.shape
        obs_flat = obs.view(-1, Config.OBS_DIM_RAW)
        self.num_envs = obs_flat.shape[0]

        self.model.train()
        actions, values, log_probs = self.model(obs_flat)

        if len(original_shape) == 3:
            actions = actions.view(original_shape[0], original_shape[1], -1)
            values = values.view(original_shape[0], original_shape[1])
            log_probs = log_probs.view(original_shape[0], original_shape[1])

        return actions, values, log_probs

    def exploit(self, obs):
        """Deterministic actions for evaluation.

        Args:
            obs: Observation tensor.

        Returns:
            actions.
        """
        if isinstance(obs, tuple):
            obs = obs[0]
        if isinstance(obs, np.ndarray):
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        elif isinstance(obs, torch.Tensor) and obs.device != torch.device(self.device):
            obs = obs.to(self.device)

        original_shape = obs.shape
        obs_flat = obs.view(-1, Config.OBS_DIM_RAW)

        self.model.eval()
        with torch.no_grad():
            actions = self.model.act_inference(obs_flat)

        if len(original_shape) == 3:
            actions = actions.view(original_shape[0], original_shape[1], -1)
        return actions

    def learn(self, training_data):
        """Run one learning update.

        Args:
            training_data: Dict from Algorithm.prepare_training_data().
        Returns:
            Loss dictionary.
        """
        return self.algorithm.learn(training_data)

    def save_model(self, path=None, id="1"):
        """Save model parameters."""
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        torch.save(self.model.state_dict(), model_file_path)
        self.logger.info(f"saved model to {model_file_path}")

    def load_model(self, path=None, id="1"):
        """Load model parameters if the checkpoint exists."""
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        if os.path.exists(model_file_path):
            self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
            self.logger.info(f"loaded model from {model_file_path}")
        else:
            raise FileNotFoundError(f"model file not found: {model_file_path}")
