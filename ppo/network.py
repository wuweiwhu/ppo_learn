"""
神经网络定义模块

PPO使用Actor-Critic架构：
1. Actor (策略网络): 根据状态输出动作分布 π(a|s)
2. Critic (价值网络): 估计状态价值 V(s)

这种架构允许同时学习策略和价值函数，提高样本效率
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
import numpy as np
from typing import Tuple


class BaseNetwork(nn.Module):
    """
    基础网络类，包含共享的特征提取层
    
    实际工程中，Actor和Critic通常共享底层的特征提取网络，
    这样可以减少参数量，同时让策略和价值共享状态表示
    """
    
    def __init__(self, input_dim: int, hidden_dims: list):
        """
        Args:
            input_dim: 输入特征维度 (状态空间维度)
            hidden_dims: 隐藏层维度列表，如 [256, 256]
        """
        super().__init__()
        
        # 构建多层感知机 (MLP)
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            # 线性层 + LayerNorm + ReLU激活
            # 使用LayerNorm替代BatchNorm，因为我们在处理序列数据
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            ])
            prev_dim = hidden_dim
            
        self.feature_net = nn.Sequential(*layers)
        self.feature_dim = prev_dim  # 输出特征维度
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，提取特征
        
        Args:
            x: 输入状态，形状 (batch_size, input_dim) 或 (input_dim,)
        Returns:
            特征向量，形状 (batch_size, feature_dim) 或 (feature_dim,)
        """
        return self.feature_net(x)


class ActorNetwork(nn.Module):
    """
    策略网络 (Actor)
    
    功能: 根据当前状态输出动作的概率分布
    
    对于离散动作空间: 输出每个动作的概率 (Softmax)
    对于连续动作空间: 输出高斯分布的均值和对数标准差
    """
    
    def __init__(
        self, 
        state_dim: int, 
        action_dim: int,
        hidden_dims: list = [256, 256],
        action_type: str = "discrete"
    ):
        """
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度
            action_type: "discrete" 或 "continuous"
        """
        super().__init__()
        self.action_type = action_type
        
        # 共享的特征提取层
        self.base = BaseNetwork(state_dim, hidden_dims)
        
        # 输出层
        if action_type == "discrete":
            # 离散动作: 输出每个动作的对数概率
            self.logits_layer = nn.Linear(self.base.feature_dim, action_dim)
        else:
            # 连续动作: 输出高斯分布的均值和对数标准差
            self.mean_layer = nn.Linear(self.base.feature_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
            # 注意: log_std可以是可学习参数，也可以固定
            # 这里使用可学习参数，让网络自适应动作探索程度
            
    def forward(self, state: torch.Tensor) -> torch.distributions.Distribution:
        """
        前向传播，返回动作分布
        
        Args:
            state: 输入状态
        Returns:
            动作分布 (Categorical 或 Normal)
        """
        features = self.base(state)
        
        if self.action_type == "discrete":
            logits = self.logits_layer(features)
            # Categorical分布自动应用softmax
            return Categorical(logits=logits)
        else:
            mean = self.mean_layer(features)
            std = torch.exp(self.log_std)
            return Normal(mean, std)
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[np.ndarray, torch.Tensor]:
        """
        采样动作，用于与环境交互
        
        Args:
            state: 输入状态
            deterministic: 是否使用确定性策略（选择概率最大的动作）
        Returns:
            action: 采样得到的动作 (numpy数组，用于环境)
            log_prob: 动作的对数概率 (用于计算PPO目标)
        """
        dist = self.forward(state)
        
        if deterministic:
            if self.action_type == "discrete":
                action = torch.argmax(dist.probs, dim=-1)
            else:
                action = dist.mean
        else:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        
        # 对于连续动作，多个维度的log_prob需要求和
        if self.action_type == "continuous" and len(log_prob.shape) > 1:
            log_prob = log_prob.sum(dim=-1)
            
        return action.cpu().numpy(), log_prob


class CriticNetwork(nn.Module):
    """
    价值网络 (Critic)
    
    功能: 估计当前状态的价值 V(s)
    
    这个估计用于:
    1. 计算优势函数 A(s,a) = Q(s,a) - V(s)
    2. 作为baseline减少策略梯度的方差
    """
    
    def __init__(
        self, 
        state_dim: int,
        hidden_dims: list = [256, 256]
    ):
        """
        Args:
            state_dim: 状态空间维度
            hidden_dims: 隐藏层维度
        """
        super().__init__()
        
        # 共享的特征提取层
        self.base = BaseNetwork(state_dim, hidden_dims)
        
        # 输出层: 输出标量价值估计
        self.value_layer = nn.Linear(self.base.feature_dim, 1)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播，返回状态价值估计
        
        Args:
            state: 输入状态
        Returns:
            value: 状态价值 V(s)，形状 (batch_size, 1)
        """
        features = self.base(state)
        value = self.value_layer(features)
        return value


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic联合网络
    
    在实际工程中，通常将Actor和Critic放在同一个网络中，
    共享特征提取层，这样可以：
    1. 减少参数数量
    2. 共享状态表示
    3. 更方便地进行端到端训练
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: list = [256, 256],
        action_type: str = "discrete"
    ):
        super().__init__()
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dims, action_type)
        self.critic = CriticNetwork(state_dim, hidden_dims)
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.distributions.Distribution, torch.Tensor]:
        """
        同时获取策略分布和价值估计
        
        Args:
            state: 输入状态
        Returns:
            dist: 动作分布
            value: 状态价值估计
        """
        dist = self.actor(state)
        value = self.critic(state)
        return dist, value
    
    def get_action_and_value(self, state: torch.Tensor, action: torch.Tensor = None):
        """
        获取动作、对数概率、熵和价值估计
        
        这是PPO更新时需要的所有信息
        """
        dist, value = self.forward(state)
        
        if action is None:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        if len(log_prob.shape) > 1:
            log_prob = log_prob.sum(dim=-1)
            
        entropy = dist.entropy()
        if len(entropy.shape) > 1:
            entropy = entropy.sum(dim=-1)
            
        return action, log_prob, entropy, value.squeeze(-1)


def create_networks(config, state_dim: int, action_dim: int, action_type: str = "discrete"):
    """
    创建Actor和Critic网络的工厂函数
    
    Args:
        config: 配置对象
        state_dim: 状态维度
        action_dim: 动作维度
        action_type: 动作类型
        
    Returns:
        actor: Actor网络
        critic: Critic网络
    """
    actor = ActorNetwork(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=config.hidden_dims,
        action_type=action_type
    )
    
    critic = CriticNetwork(
        state_dim=state_dim,
        hidden_dims=config.hidden_dims
    )
    
    return actor, critic
