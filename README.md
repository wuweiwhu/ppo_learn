# PPO (Proximal Policy Optimization) 完整实现

这是一个**面向教育目的**的PPO算法完整实现，注重代码可读性和工程实践。

## 📚 项目特点

1. **详尽的注释**: 每一行关键代码都有详细注释，解释其原理和作用
2. **模块化设计**: 清晰的代码结构，便于理解和扩展
3. **工程实践**: 包含训练、评估、可视化等完整工具链
4. **类型提示**: 使用Python类型提示，提高代码可维护性

## 🗂️ 项目结构

```
ppo_project/
├── ppo/                    # PPO算法核心实现
│   ├── __init__.py
│   ├── agent.py           # PPO智能体（核心算法）
│   ├── network.py         # 神经网络定义
│   ├── memory.py          # 经验回放缓冲区
│   └── trainer.py         # 训练流程控制器
├── config.py              # 配置管理
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
├── visualize.py           # 可视化工具
├── utils.py               # 辅助工具函数
├── requirements.txt       # 依赖列表
└── README.md             # 本文件
```

## 🚀 快速开始

### 1. 安装依赖

```bash
cd ppo_project
pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 基本训练
python train.py --env CartPole-v1 --total_timesteps 100000

# 使用自定义参数
python train.py \
    --env CartPole-v1 \
    --total_timesteps 500000 \
    --lr_actor 3e-4 \
    --lr_critic 1e-3 \
    --gamma 0.99 \
    --clip_epsilon 0.2 \
    --n_epochs 4 \
    --batch_size 64
```

### 3. 评估模型

```bash
python evaluate.py --checkpoint checkpoints/ppo_final.pth --num_episodes 10

# 带渲染评估
python evaluate.py --checkpoint checkpoints/ppo_final.pth --render --delay 0.02
```

### 4. 可视化

```bash
# 绘制训练曲线（需要先实现日志保存功能）
python visualize.py plot --log logs/training_log.json

# 录制游戏视频
python visualize.py video --checkpoint checkpoints/ppo_final.pth --num_episodes 3

# 分析策略
python visualize.py analyze --checkpoint checkpoints/ppo_final.pth
```

## 📖 PPO算法原理

### 核心思想

PPO (Proximal Policy Optimization) 是一种**策略梯度**算法，主要解决传统策略梯度方法训练不稳定的问题。

### 关键创新: Clipped Surrogate Objective

PPO引入了一个简单但有效的裁剪机制来限制策略更新幅度：

```
L^{CLIP}(θ) = Ê_t[min(r_t(θ)Â_t, clip(r_t(θ), 1-ε, 1+ε)Â_t)]

其中:
- r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)  (重要性采样比率)
- Â_t 是优势函数估计
- ε 是裁剪超参数 (通常 0.1 或 0.2)
```

**为什么裁剪有效？**

- **当优势为正 (好动作)**: 限制比率不要太大，防止过度优化某个动作
- **当优势为负 (坏动作)**: 限制比率不要太小，防止彻底抛弃某个动作

### 训练流程

```
while 未收敛:
    1. Collect: 用当前策略收集N步数据
    2. Compute: 使用GAE计算优势函数
    3. Update: 对数据重复K个epoch进行小批量更新
       - 计算新策略下的动作概率
       - 计算比率 ratio = π_new / π_old
       - 应用裁剪目标函数
       - 更新网络参数
    4. Discard: 丢弃旧数据 (on-policy特性)
```

### GAE (Generalized Advantage Estimation)

GAE是一种平衡偏差和方差的优势估计方法：

```
δ_t = r_t + γV(s_{t+1}) - V(s_t)  (TD误差)
A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
```

- λ=0: 仅使用单步TD (低方差，高偏差)
- λ=1: 使用完整回报 (高方差，无偏差)
- λ=0.95: 经验上较好的平衡

## 🔧 超参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lr_actor` | 3e-4 | 策略网络学习率 |
| `lr_critic` | 1e-3 | 价值网络学习率 |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE参数 |
| `clip_epsilon` | 0.2 | PPO裁剪阈值 |
| `n_epochs` | 4 | 每个update的epoch数 |
| `batch_size` | 64 | 小批量大小 |
| `entropy_coef` | 0.01 | 熵奖励系数 |
| `value_coef` | 0.5 | 价值损失系数 |

## 📝 关键代码解读

### 1. PPO损失计算 (`ppo/agent.py`)

```python
# 计算重要性采样比率
ratio = torch.exp(new_log_probs - old_log_probs)

# 裁剪目标
surr1 = ratio * advantages
surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages
policy_loss = -torch.min(surr1, surr2).mean()
```

### 2. GAE计算 (`ppo/memory.py`)

```python
# 从后向前计算
for t in reversed(range(len(rewards))):
    delta = rewards[t] + gamma * next_value - values[t]
    gae = delta + gamma * lambda_ * gae
    advantages.insert(0, gae)
```

### 3. 多epoch更新 (`ppo/trainer.py`)

```python
for epoch in range(n_epochs):
    for batch in generate_batches(data, batch_size):
        loss, info = agent.update(batch)
```

## 🎯 扩展建议

### 1. 状态归一化

在实际工程中，状态归一化非常重要：

```python
# 使用RunningMeanStd进行在线归一化
class VecNormalize:
    def __init__(self, env):
        self.running_stats = RunningMeanStd(env.observation_space.shape)
    
    def normalize(self, obs):
        self.running_stats.update(obs)
        return (obs - self.running_stats.mean) / np.sqrt(self.running_stats.var + 1e-8)
```

### 2. 并行环境

使用多个并行环境收集数据可以大大提高样本效率：

```python
from gymnasium.vector import AsyncVectorEnv

# 创建8个并行环境
envs = AsyncVectorEnv([lambda: gym.make("CartPole-v1") for _ in range(8)])
```

### 3. 学习率调度

```python
from torch.optim.lr_scheduler import LinearLR

# 线性衰减学习率
scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_updates)
```

### 4. 早期停止 (KL Early Stopping)

如果新旧策略差异过大（KL散度超过阈值），可以提前停止更新：

```python
if approx_kl > target_kl:
    break  # 提前停止当前update
```

## 📊 训练监控指标

| 指标 | 说明 | 健康范围 |
|------|------|---------|
| `policy_loss` | 策略损失 | 逐渐减小 |
| `value_loss` | 价值损失 | 逐渐减小 |
| `entropy` | 策略熵 | 0.5-1.5 (离散) |
| `clip_fraction` | 被裁剪的样本比例 | 0.1-0.3 |
| `approx_kl` | 策略变化程度 | < 0.02 |

## 🔗 相关资源

- [Proximal Policy Optimization Algorithms (原论文)](https://arxiv.org/abs/1707.06347)
- [OpenAI Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [Gymnasium Documentation](https://gymnasium.farama.org/)

## 📄 License

MIT License
