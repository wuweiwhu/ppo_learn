"""
经验回放缓冲模块

PPO是on-policy算法，需要收集一批完整的轨迹数据后进行一次更新
这个模块负责存储和采样训练数据

关键概念:
- Trajectory: 一条完整的回合轨迹 (s0,a0,r0,s1,a1,r1,...)
- Rollout: 收集到的批量数据，用于一次策略更新
- Advantage: 优势函数，衡量某动作比平均好多少
"""

import torch
import numpy as np
from typing import List, Tuple, Dict, Optional


class PPOMemory:
    """
    PPO经验回放缓冲区
    
    存储一个rollout的数据，包括:
    - states: 状态序列
    - actions: 动作序列  
    - rewards: 奖励序列
    - values: 价值估计序列
    - log_probs: 动作对数概率序列
    - dones: 回合结束标记序列
    
    PPO与其他算法的区别:
    1. 需要存储旧策略的log_prob用于计算重要性采样比率
    2. 需要计算advantage和returns用于训练
    3. 数据只用一次就丢弃 (on-policy)
    """
    
    def __init__(self, device: str = "cpu"):
        """
        Args:
            device: 计算设备 ("cpu" 或 "cuda")
        """
        self.device = device
        self.clear()
        
    def clear(self):
        """清空缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        self.next_states = []  # 用于计算TD目标
        
    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
        next_state: np.ndarray
    ):
        """
        添加一条经验
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            value: 当前状态的价值估计 V(s)
            log_prob: 动作的对数概率 log π(a|s)
            done: 是否回合结束
            next_state: 下一状态
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
        self.next_states.append(next_state)
        
    def get(self) -> Dict[str, torch.Tensor]:
        """
        获取所有存储的数据
        
        Returns:
            包含所有数据的字典，转换为torch.Tensor
        """
        return {
            'states': torch.FloatTensor(np.array(self.states)).to(self.device),
            'actions': torch.FloatTensor(np.array(self.actions)).to(self.device),
            'rewards': torch.FloatTensor(self.rewards).to(self.device),
            'values': torch.FloatTensor(self.values).to(self.device),
            'log_probs': torch.FloatTensor(self.log_probs).to(self.device),
            'dones': torch.FloatTensor(self.dones).to(self.device),
            'next_states': torch.FloatTensor(np.array(self.next_states)).to(self.device),
        }
    
    def compute_gae(
        self,
        next_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ) -> Tuple[List[float], List[float]]:
        """
        使用GAE (Generalized Advantage Estimation) 计算优势函数和回报
        
        GAE是一种平衡偏差和方差的优势估计方法：
        - λ=0: 使用TD误差，低方差但高偏差
        - λ=1: 使用蒙特卡洛回报，高方差但无偏差
        - λ=0.95: 经验上较好的平衡
        
        公式:
        δ_t = r_t + γ*V(s_{t+1}) - V(s_t)  (TD误差)
        A_t = δ_t + (γλ)*δ_{t+1} + (γλ)²*δ_{t+2} + ...
        
        Returns:
            advantages: 优势函数值列表
            returns: 折扣回报列表 (用于训练Critic)
        """
        rewards = self.rewards
        values = self.values + [next_value]  # 添加最后状态的价值
        dones = self.dones
        
        advantages = []
        gae = 0
        
        # 从后向前计算GAE (反向传播)
        for t in reversed(range(len(rewards))):
            # 如果回合结束，下一状态的value不应该传递
            # (1 - dones[t]) 作为mask
            next_value_masked = values[t + 1] * (1 - dones[t])
            
            # TD误差: δ = r + γ*V(s') - V(s)
            delta = rewards[t] + gamma * next_value_masked - values[t]
            
            # GAE累加: A = δ + γλ * A_next
            # 如果回合结束，gae应该重置为0
            gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
            
            advantages.insert(0, gae)
            
        # 计算returns = advantages + values (用于训练Critic)
        returns = [a + v for a, v in zip(advantages, values[:-1])]
        
        return advantages, returns
    
    def generate_batches(
        self,
        advantages: List[float],
        returns: List[float],
        batch_size: int
    ) -> List[Dict[str, torch.Tensor]]:
        """
        生成训练批次
        
        PPO会从收集的数据中随机采样小批次，进行多次epoch训练
        这是PPO能高效利用样本的关键
        
        Args:
            advantages: GAE计算的优势函数值
            returns: 折扣回报
            batch_size: 小批次大小
            
        Returns:
            批次列表，每个批次是一个字典
        """
        data = self.get()
        n_samples = len(self.states)
        
        # 添加advantages和returns到数据字典
        data['advantages'] = torch.FloatTensor(advantages).to(self.device)
        data['returns'] = torch.FloatTensor(returns).to(self.device)
        
        # 生成随机索引
        indices = np.arange(n_samples)
        
        # 创建批次
        batches = []
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_indices = indices[start:end]
            
            batch = {
                'states': data['states'][batch_indices],
                'actions': data['actions'][batch_indices],
                'old_log_probs': data['log_probs'][batch_indices],
                'advantages': data['advantages'][batch_indices],
                'returns': data['returns'][batch_indices],
            }
            batches.append(batch)
            
        return batches
    
    def __len__(self) -> int:
        """返回当前存储的经验数量"""
        return len(self.states)


class RolloutBuffer:
    """
    更高效的RolloutBuffer实现，使用numpy预分配内存
    
    适合大规模并行环境的数据收集
    """
    
    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        action_dim: int,
        device: str = "cpu"
    ):
        """
        Args:
            buffer_size: 缓冲区最大容量
            state_dim: 状态维度
            action_dim: 动作维度
            device: 计算设备
        """
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # 预分配内存
        self.states = np.zeros((buffer_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)
        
        self.pos = 0  # 当前写入位置
        self.full = False
        
    def add(self, state, action, reward, value, log_prob, done):
        """添加一条经验"""
        idx = self.pos % self.buffer_size
        
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.values[idx] = value
        self.log_probs[idx] = log_prob
        self.dones[idx] = done
        
        self.pos += 1
        if self.pos >= self.buffer_size:
            self.full = True
            
    def compute_advantages(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        为多个并行环境计算GAE
        
        Args:
            last_values: 最后状态的价值估计，用于引导
        """
        # 实现类似上面的GAE计算，但支持批量处理
        # 这里简化处理，实际使用时根据环境数量调整
        pass
        
    def get(self) -> Dict[str, torch.Tensor]:
        """获取所有数据"""
        size = self.buffer_size if self.full else self.pos
        return {
            'states': torch.from_numpy(self.states[:size]).to(self.device),
            'actions': torch.from_numpy(self.actions[:size]).to(self.device),
            'rewards': torch.from_numpy(self.rewards[:size]).to(self.device),
            'values': torch.from_numpy(self.values[:size]).to(self.device),
            'log_probs': torch.from_numpy(self.log_probs[:size]).to(self.device),
            'dones': torch.from_numpy(self.dones[:size]).to(self.device),
        }
        
    def clear(self):
        """清空缓冲区"""
        self.pos = 0
        self.full = False
