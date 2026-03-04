"""
PPO智能体核心实现模块

这是整个项目最重要的文件，实现了PPO算法的核心逻辑：
1. 策略更新 (Actor更新)
2. 价值更新 (Critic更新)
3. 重要性采样比率裁剪

PPO核心思想:
相比传统的策略梯度方法，PPO通过限制策略更新幅度来防止策略崩溃，
用简单的裁剪操作替代TRPO中复杂的约束优化。
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, Optional

from .network import ActorNetwork, CriticNetwork


class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 智能体
    
    PPO算法步骤:
    1. 使用当前策略收集一批轨迹数据
    2. 计算GAE优势估计
    3. 重复N个epoch:
       - 对每个小批次:
         - 计算新策略下的动作概率
         - 计算比率 ratio = π_new / π_old
         - 裁剪目标函数: min(ratio*A, clip(ratio)*A)
         - 更新策略网络
         - 更新价值网络
    4. 丢弃旧数据，重复步骤1
    
    关键公式:
    L^{CLIP}(θ) = Ê_t[min(r_t(θ)Â_t, clip(r_t(θ), 1-ε, 1+ε)Â_t)]
    
    其中:
    - r_t(θ) = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)  (重要性采样比率)
    - Â_t 是优势函数估计
    - ε 是裁剪超参数 (通常0.1或0.2)
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_type: str = "discrete",
        config=None
    ):
        """
        初始化PPO智能体
        
        Args:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            action_type: "discrete" 或 "continuous"
            config: 配置对象，包含所有超参数
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_type = action_type
        self.config = config
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # ==================== 创建网络 ====================
        # Actor (策略网络): 输入状态，输出动作分布
        self.actor = ActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dims=config.hidden_dims if config else [256, 256],
            action_type=action_type
        ).to(self.device)
        
        # Critic (价值网络): 输入状态，输出价值估计 V(s)
        self.critic = CriticNetwork(
            state_dim=state_dim,
            hidden_dims=config.hidden_dims if config else [256, 256]
        ).to(self.device)
        
        # ==================== 创建优化器 ====================
        # PPO通常使用Adam优化器，Actor和Critic使用不同学习率
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=config.lr_actor if config else 3e-4
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=config.lr_critic if config else 1e-3
        )
        
        # ==================== 训练统计信息 ====================
        self.training_step = 0
        self.policy_losses = []
        self.value_losses = []
        self.entropy_losses = []
        self.clip_fractions = []
        
    def select_action(
        self, 
        state: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """
        选择动作 (与环境交互时使用)
        
        Args:
            state: 当前状态
            deterministic: 是否确定性选择 (评估时使用)
            
        Returns:
            action: 选中的动作
            log_prob: 动作的对数概率 (π_old，用于后续PPO更新)
            value: 当前状态价值估计
        """
        # 转换为tensor并添加batch维度
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():  # 不计算梯度，节省内存
            # 获取动作分布
            dist = self.actor(state_tensor)
            
            # 获取价值估计
            value = self.critic(state_tensor).squeeze().item()
            
            if deterministic:
                # 确定性模式: 选择概率最大的动作
                if self.action_type == "discrete":
                    action = torch.argmax(dist.probs, dim=-1)
                else:
                    action = dist.mean
            else:
                # 随机采样
                action = dist.sample()
                
            # 计算对数概率
            log_prob = dist.log_prob(action)
            
            # 连续动作需要对所有维度求和
            if self.action_type == "continuous" and len(log_prob.shape) > 1:
                log_prob = log_prob.sum(dim=-1)
                
        return action.cpu().numpy(), log_prob.item(), value
    
    def evaluate(
        self,
        states: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估状态和动作 (训练时使用)
        
        Args:
            states: 状态张量
            actions: 动作张量
            
        Returns:
            log_probs: 新策略下的动作对数概率 π_new(a|s)
            values: 状态价值估计 V(s)
            entropy: 策略分布的熵 (用于鼓励探索)
        """
        # 获取新策略下的动作分布
        dist = self.actor(states)
        
        # 获取价值估计
        values = self.critic(states).squeeze(-1)
        
        # 计算新策略下的动作对数概率
        log_probs = dist.log_prob(actions)
        
        # 连续动作处理
        if self.action_type == "continuous":
            if len(log_probs.shape) > 1:
                log_probs = log_probs.sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
        else:
            entropy = dist.entropy()
            
        return log_probs, values, entropy
    
    def compute_ppo_loss(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算PPO损失函数
        
        这是PPO算法的核心实现！
        
        损失函数组成:
        1. 策略损失 (Actor): L^{CLIP}
        2. 价值损失 (Critic): MSE(V_pred, V_target)
        3. 熵奖励: 鼓励探索
        
        Args:
            batch: 包含训练数据的字典
            
        Returns:
            total_loss: 总损失
            info: 包含各分量损失的字典，用于日志记录
        """
        states = batch['states']
        actions = batch['actions']
        old_log_probs = batch['old_log_probs']
        advantages = batch['advantages']
        returns = batch['returns']
        
        # ==================== 1. 评估当前策略 ====================
        # 在新策略下重新评估状态和动作
        log_probs, values, entropy = self.evaluate(states, actions)
        
        # ==================== 2. 计算重要性采样比率 ====================
        # ratio = π_new(a|s) / π_old(a|s)
        # 用对数概率相减再指数化，数值更稳定
        ratio = torch.exp(log_probs - old_log_probs)
        
        # ==================== 3. PPO Clip 损失 ====================
        # 这是PPO的核心创新！
        
        # 未裁剪的目标
        surr1 = ratio * advantages
        
        # 裁剪后的目标
        # torch.clamp(ratio, 1-ε, 1+ε) 将比率限制在 [1-ε, 1+ε] 范围内
        eps = self.config.clip_epsilon if self.config else 0.2
        surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages
        
        # 策略损失: 取两者最小值
        # 这样做的效果:
        # - 当advantage > 0 (好动作)，限制ratio不要太大，防止过度优化
        # - 当advantage < 0 (坏动作)，限制ratio不要太小，防止彻底抛弃某个动作
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # 计算裁剪比例（用于监控）
        clip_fraction = ((ratio - 1.0).abs() > eps).float().mean().item()
        
        # ==================== 4. 价值损失 ====================
        # Critic的损失: 预测价值与目标回报的均方误差
        value_loss = nn.MSELoss()(values, returns)
        
        # ==================== 5. 熵奖励 ====================
        # 策略熵: 衡量策略的随机程度
        # 高熵 = 更随机 = 更多探索
        # 低熵 = 更确定 = 更多利用
        # 添加负的熵损失，相当于正的熵奖励，鼓励探索
        entropy_loss = -entropy.mean()
        
        # ==================== 6. 总损失 ====================
        # 加权组合三个损失
        v_coef = self.config.value_coef if self.config else 0.5
        e_coef = self.config.entropy_coef if self.config else 0.01
        
        total_loss = policy_loss + v_coef * value_loss + e_coef * entropy_loss
        
        # 返回损失和详细信息
        info = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.mean().item(),
            'clip_fraction': clip_fraction,
            'approx_kl': (old_log_probs - log_probs).mean().item(),  # KL散度估计
            'ratio': ratio.mean().item(),
        }
        
        return total_loss, info
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        执行一次参数更新
        
        Args:
            batch: 训练批次数据
            
        Returns:
            info: 训练信息字典
        """
        # 计算损失
        total_loss, info = self.compute_ppo_loss(batch)
        
        # ==================== 梯度下降 ====================
        # 梯度清零
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        
        # 反向传播
        total_loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        max_grad_norm = self.config.max_grad_norm if self.config else 0.5
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
        
        # 参数更新
        self.actor_optimizer.step()
        self.critic_optimizer.step()
        
        self.training_step += 1
        
        return info
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'training_step': self.training_step,
        }, path)
        print(f"Model saved to {path}")
        
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        self.training_step = checkpoint['training_step']
        print(f"Model loaded from {path}")
        
    def get_training_stats(self) -> Dict[str, list]:
        """获取训练统计信息"""
        return {
            'policy_losses': self.policy_losses,
            'value_losses': self.value_losses,
            'entropy_losses': self.entropy_losses,
            'clip_fractions': self.clip_fractions,
        }
