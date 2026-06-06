[README.md](https://github.com/user-attachments/files/28658064/README.md)
# agent_ppo — 无人机避障导航 PPO 智能体

基于 **PPO (Proximal Policy Optimization)** 算法的四旋翼无人机避障导航智能体，运行于腾讯 AI Arena (KaiwuDRL + Isaac Sim) 平台。

## 任务描述

**ObstacleHover**：无人机需要在 3D 竞技场中依次完成：

1. **导航阶段** — 从起点出发，避开障碍物，可选收集途径点（waypoint），到达终点
2. **悬停阶段** — 在终点区域稳定悬停指定时长，同时保持位置精度和姿态稳定

评分维度包括导航成功率、悬停精度、途径点收集率、飞行时间和动作平滑度。

## 项目结构

```
agent_ppo/
├── agent.py                  # Agent 入口：predict / exploit / learn / save/load
├── algorithm/
│   └── algorithm.py          # PPO 算法：GAE、minibatch 更新、学习率调度
├── conf/
│   ├── conf.py               # 超参数 & 奖励系数配置
│   ├── monitor_builder.py    # 监控面板配置
│   └── train_env_conf.toml   # 环境参数（障碍物/途径点/步数等）
├── feature/
│   ├── definition.py         # ReplayBuffer（在线策略经验回放）
│   ├── reward_process.py     # 环境侧奖励：距离进展、终点到达、障碍物接近
│   └── reward_shaper.py      # Agent 侧奖励塑形：途径点、悬停、平滑度等
├── model/
│   ├── model.py              # ObservationProcessor + ActorCritic 网络
│   └── replay_buffer.py      # 在线策略经验回放缓冲区
└── workflow/
    └── train_workflow.py     # 训练主循环：rollout → learn → log → checkpoint
```

## 模型架构

### 观测预处理

原始 95 维观测 → `ObservationProcessor` → 66 维结构化特征：

| 特征 | 维度 | 说明 |
|------|------|------|
| heading_alignment | 1 | 速度方向与目标方向余弦相似度 |
| linear_velocity | 3 | 线速度 (vx, vy, vz) |
| angular_velocity | 3 | 角速度 (wx, wy, wz) |
| rotation_matrix | 9 | 展平的 3×3 旋转矩阵 |
| hover_timer | 1 | 悬停阶段计时 |
| phase_onehot | 2 | 导航/悬停阶段 one-hot |
| time_encoding | 4 | 时间进度编码 |
| sorted_obstacle_feats | 40 | 8×(相对位置 + 半径 + 距离)，按距离排序 |
| active_target | 3 | 当前导航目标（最近未访问途径点或终点） |

### Actor-Critic 网络

```
Actor:  66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 4   (Gaussian mean)
Critic: 66 → 256 (ELU) → 256 (ELU) → 128 (ELU) → 1   (state value)
log_std: 可学习参数，初始化为 0
```

- 正交初始化：隐藏层 `sqrt(2)`，Actor 输出 `0.01`，Critic 输出 `1.0`
- 无状态设计，支持 DDP / deepcopy

## 奖励设计

### 环境侧 (`reward_process.py`)

| 奖励项 | 说明 |
|--------|------|
| target_progress | 当前目标距离进展（接近为正，远离为负） |
| goal_reached | 首次到达终点的一次性奖励 |
| obstacle_proximity | 障碍物 + 墙壁动态安全距离惩罚（含制动距离预估） |

### Agent 侧 (`reward_shaper.py`)

| 奖励项 | 说明 |
|--------|------|
| waypoint_collected | 收集新途径点奖励 |
| waypoint_distance | 最近未访问途径点距离进展 |
| all_waypoints_bonus | 全途径点收集完成奖励 |
| hover_stability | 悬停位置精度 + 速度/角速度惩罚 + 存活奖励 |
| action_smoothness | 动作一阶差分 L2 惩罚 |
| action_jerk | 动作二阶差分 (jerk) 惩罚 |
| vel_smoothness | 加速度变化惩罚 |
| goal_approach_speed | 终点接近区域动态刹车 |
| time_penalty | 导航阶段每步时间惩罚 |
| episode_fail | 碰撞/出界跳变惩罚 |

## 训练超参数

| 参数 | 值 |
|------|----|
| 学习率 (Actor) | 0.0005 |
| 学习率 (Critic) | 0.001 |
| PPO clip | 0.1 |
| GAE λ | 0.95 |
| Discount γ | 0.998 |
| Entropy coef | 0.0005 |
| Minibatch 数 | 16 |
| Epoch per update | 4 |
| Steps per env | 128 |
| 并行环境数 | 2048 |
| 学习率调度 | 每 200 epoch ×0.8，下限 1e-5 |
| 价值函数损失 | Huber (delta=10.0) + 裁剪 |
| 梯度裁剪 | max_norm = 10.0 |

## 关键特性

- **无状态网络**：Actor-Critic 无内部状态，全批次并行安全
- **障碍物距离排序**：按距离升序排列，方便网络学习近邻避障
- **动态安全边距**：障碍物惩罚考虑当前速度的预期制动距离 (`v²/2a`)
- **Late-stage 折扣**：导航后期自动降低途径点奖励权重，引导无人机前往终点
- **终点刹车减速**：接近终点时动态限速，避免冲过目标
- **双学习率**：Critic 学习率为 Actor 的 2 倍，加速价值函数收敛
- **学习率衰减**：StepLR + 下限保护，防止后期学习率过低

## 依赖

- Python 3.8+
- PyTorch (CUDA)
- KaiwuDRL (腾讯 AI Arena 训练框架)
- Isaac Sim (GPU 并行仿真)
- NumPy
