#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PPO hyperparameters and model configuration for Drone Obstacle Navigation.
无人机避障导航 PPO 超参数及模型配置。
"""


class Config:
    # ========== Fixed Task Dimensions / 固定任务维度 ==========
    TASK_NAME = "ObstacleHover"
    OBS_DIM_RAW = 95
    OBS_DIM = OBS_DIM_RAW  # 95
    ACTION_DIM = 4
    MAX_WAYPOINTS = 8

    # ========== Drone State Layout / 无人机状态布局 ==========
    DRONE_STATE_VEL_SLICE = slice(3, 6)  # linear velocity (vx, vy, vz)
    DRONE_STATE_QUAT_SLICE = slice(6, 10)  # quaternion (w, x, y, z)

    # ========== Model Architecture / MLP 模型结构 ==========
    ACTOR_HIDDEN_DIMS = [256, 256, 128]
    CRITIC_HIDDEN_DIMS = [256, 256, 128]
    ACTIVATION = "elu"
    INIT_NOISE_STD = 1.0
    FIXED_STD = False
    LOG_STD_MIN = -2.0                # exp(-2.0)=0.135，最小 sigma
    LOG_STD_MAX = 0.5                 # exp(0.5)=1.65，最大 sigma

    # ========== Training Hyperparameters / 训练超参数 ==========
    LEARNING_RATE = 0.0005
    CRITIC_LEARNING_RATE = 0.001    # 2x actor lr
    CLIP_PARAM = 0.1
    GAMMA = 0.998
    LAM = 0.95
    VALUE_LOSS_COEF = 0.5
    ENTROPY_COEF = 0.0005
    MAX_GRAD_NORM = 10.0

    # ========== 学习率调度 / 学习率调度 ==========
    LR_DECAY_ENABLED = True
    LR_DECAY_RATE = 0.8       # 每次衰减 ×0.8（平滑）
    LR_DECAY_STEP = 200       # 每 200 epochs 衰减一次
    LR_MIN = 1e-5             # 保证后期仍有微调能力

    # ========== Training Schedule / 训练调度 ==========
    NUM_LEARNING_EPOCHS = 4
    NUM_MINI_BATCHES = 16
    NUM_STEPS_PER_ENV = 128

    # ========== Reward Coefficients / 奖励系数 ==========
    REWARD_DISTANCE_SCALE = 0.6
    DISTANCE_REWARD_MULTIPLIER = 0.18
    GOAL_REACHED_REWARD = 3.0
    IN_ARENA_REWARD = 0.0
    OUT_OF_ARENA_PENALTY = 0.0

    # ========== Agent-Side Reward Shaping / Agent 侧奖励塑形 ==========
    TRAIN_HOVER_ENABLED = True           # 阶段1=False(仅导航)，阶段2=True(导航+悬停)
    R_EPISODE_FAIL = 3.0                # 碰撞/出界跳变惩罚
    R_WAYPOINT_COLLECTED = 1.0          # 每个新途径点奖励（评分权重 wp=40%）
    R_WAYPOINT_DISTANCE = 0.6           # 途径点距离进展系数
    R_ALL_WAYPOINTS_BONUS = 0.5         # 全途径点收集完成奖励
    R_OBSTACLE_PROXIMITY = 0.2          # 障碍物接近惩罚系数
    R_OBSTACLE_SAFE_MARGIN = 0.15       # 静态安全边距（米）
    R_OBSTACLE_MAX_DECEL = 2.0          # 最大减速度（m/s²），用于计算制动距离
    R_HOVER_PRECISION_WEIGHT = 0.02     # 悬停精度惩罚系数
    R_HOVER_PROXIMITY_RADIUS = 0.2      # 悬停接近奖励半径（米）
    R_HOVER_PROXIMITY_BONUS = 0.05      # 悬停位置精度奖励系数（负指数 exp(-5d)）
    R_HOVER_SURVIVAL_BONUS = 0.005      # 悬停存活奖励/步（降低以削弱纯存活激励）
    R_HOVER_VEL_PENALTY = 0.05          # 悬停线速度惩罚系数（抑制位移）
    R_HOVER_ANG_VEL_PENALTY = 0.01      # 悬停角速度惩罚系数（抑制晃动/马桶效应）
    R_GOAL_APPROACH_SPEED = 0.05        # 接近终点超速惩罚系数
    R_GOAL_APPROACH_RADIUS = 1.5        # 刹车减速生效半径（米）
    R_TIME_PENALTY = 0.0001             # 导航阶段时间惩罚/步
    R_ACTION_SMOOTHNESS = 0.001         # L2 范数一阶差分平滑度系数（||a_t - a_{t-1}||_2）
    R_ACTION_JERK = 0.002               # 二阶差分(jerk)系数，累计≈一阶
    R_VEL_SMOOTHNESS = 0.005            # 速度加速度变化惩罚系数，累计≈一阶
    NAV_MAX_STEPS = 1500                # 导航阶段最大步数（must match TOML）
    HOVER_MAX_STEPS = 150               # hover phase max steps (must match TOML)
