"""
PPO训练器模块

训练流程控制器，负责：
1. 管理训练循环
2. 数据收集
3. 多epoch更新
4. 日志记录和模型保存

这是连接算法和实际训练的桥梁，包含完整的训练管线
"""

import os
import time
import numpy as np
import torch
from typing import Dict, List, Optional
from collections import deque

from .agent import PPOAgent
from .memory import PPOMemory


class PPOTrainer:
    """
    PPO训练器
    
    训练流程:
    while 总步数 < 目标步数:
        1. 收集数据 (Collect)
           - 使用当前策略与环境交互，收集N步数据
        2. 计算优势 (Compute Advantage)
           - 使用GAE计算优势函数和回报
        3. 更新策略 (Update)
           - 重复K个epoch，对数据进行多次小批次更新
        4. 日志和保存
           - 记录训练指标，定期保存模型
    """
    
    def __init__(
        self,
        env,
        agent: PPOAgent,
        config,
        log_dir: str = "logs",
        checkpoint_dir: str = "checkpoints"
    ):
        """
        Args:
            env: Gymnasium环境
            agent: PPO智能体
            config: 配置对象
            log_dir: 日志目录
            checkpoint_dir: 检查点保存目录
        """
        self.env = env
        self.agent = agent
        self.config = config
        
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 经验回放缓冲区
        self.memory = PPOMemory(device=agent.device)
        
        # 训练状态
        self.total_timesteps = 0
        self.episode_num = 0
        self.update_num = 0
        
        # 用于计算平滑奖励
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        
        # 记录训练开始时间
        self.start_time = time.time()
        
    def collect_rollout(self) -> Dict[str, any]:
        """
        收集一批训练数据
        
        这是on-policy算法的关键步骤，需要使用当前策略收集新数据
        
        Returns:
            info: 收集过程的信息，包括回合奖励等
        """
        # 清空旧数据
        self.memory.clear()
        
        # 记录收集过程的信息
        episode_rewards = []
        episode_lengths = []
        current_episode_reward = 0
        current_episode_length = 0
        
        # 获取初始状态
        state, _ = self.env.reset(seed=self.config.seed + self.episode_num)
        
        # 收集指定步数的数据
        steps_collected = 0
        while steps_collected < self.config.steps_per_update:
            # 使用当前策略选择动作
            action, log_prob, value = self.agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # 存储经验
            # 注意: 对于离散动作，需要转换为标量
            if self.agent.action_type == "discrete":
                action_to_store = np.array([action.item() if isinstance(action, np.ndarray) else action])
            else:
                action_to_store = action if isinstance(action, np.ndarray) else np.array([action])
                
            self.memory.add(
                state=state,
                action=action_to_store,
                reward=reward,
                value=value,
                log_prob=log_prob,
                done=done,
                next_state=next_state
            )
            
            # 更新统计
            current_episode_reward += reward
            current_episode_length += 1
            steps_collected += 1
            self.total_timesteps += 1
            
            # 状态转移
            state = next_state
            
            # 回合结束处理
            if done:
                episode_rewards.append(current_episode_reward)
                episode_lengths.append(current_episode_length)
                
                # 重置环境
                state, _ = self.env.reset()
                current_episode_reward = 0
                current_episode_length = 0
                self.episode_num += 1
        
        # 获取最后一个状态的价值（用于GAE计算）
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.agent.device)
            last_value = self.agent.critic(state_tensor).squeeze().item()
        
        # 收集信息
        collect_info = {
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths,
            'steps_collected': steps_collected,
            'last_value': last_value,
        }
        
        return collect_info
    
    def update_policy(self, last_value: float) -> Dict[str, float]:
        """
        执行策略更新
        
        PPO的核心特点: 对同一批数据进行多次epoch的更新
        
        Args:
            last_value: 最后状态的价值估计
            
        Returns:
            info: 更新过程的平均损失信息
        """
        # ==================== 1. 计算GAE和回报 ====================
        advantages, returns = self.memory.compute_gae(
            next_value=last_value,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda
        )
        
        # 转换为numpy数组
        advantages = np.array(advantages)
        returns = np.array(returns)
        
        # 标准化优势函数（可选，但通常能提升稳定性）
        if self.config.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # ==================== 2. 多epoch训练 ====================
        # PPO的创新点之一：重复利用数据
        
        all_infos = []
        
        for epoch in range(self.config.n_epochs):
            # 生成随机批次
            batches = self.memory.generate_batches(
                advantages=advantages.tolist(),
                returns=returns.tolist(),
                batch_size=self.config.batch_size
            )
            
            for batch in batches:
                # 执行参数更新
                info = self.agent.update(batch)
                all_infos.append(info)
        
        # 计算平均损失
        avg_info = {}
        if all_infos:
            for key in all_infos[0].keys():
                avg_info[key] = np.mean([info[key] for info in all_infos])
        
        self.update_num += 1
        
        return avg_info
    
    def train(self):
        """
        主训练循环
        
        这是训练的核心函数，管理整个训练流程
        """
        print("=" * 60)
        print("Starting PPO Training")
        print("=" * 60)
        print(f"Total timesteps: {self.config.total_timesteps}")
        print(f"Steps per update: {self.config.steps_per_update}")
        print(f"Number of epochs: {self.config.n_epochs}")
        print("=" * 60)
        
        while self.total_timesteps < self.config.total_timesteps:
            # ==================== 1. 数据收集 ====================
            collect_info = self.collect_rollout()
            
            # 更新episode统计
            self.episode_rewards.extend(collect_info['episode_rewards'])
            self.episode_lengths.extend(collect_info['episode_lengths'])
            
            # ==================== 2. 策略更新 ====================
            update_info = self.update_policy(collect_info['last_value'])
            
            # ==================== 3. 日志输出 ====================
            if self.update_num % self.config.log_interval == 0:
                self._log_progress(collect_info, update_info)
            
            # ==================== 4. 保存模型 ====================
            if self.update_num % self.config.save_interval == 0:
                self._save_checkpoint()
        
        # 训练结束，保存最终模型
        self._save_checkpoint(suffix="final")
        print("\n" + "=" * 60)
        print("Training completed!")
        print("=" * 60)
    
    def _log_progress(self, collect_info: Dict, update_info: Dict):
        """打印训练进度"""
        elapsed_time = time.time() - self.start_time
        fps = self.total_timesteps / elapsed_time
        
        # 计算平均奖励
        if self.episode_rewards:
            mean_reward = np.mean(self.episode_rewards)
            std_reward = np.std(self.episode_rewards)
            mean_length = np.mean(self.episode_lengths)
        else:
            mean_reward = 0
            std_reward = 0
            mean_length = 0
        
        print(f"\n{'='*60}")
        print(f"Update: {self.update_num} | Timesteps: {self.total_timesteps}/{self.config.total_timesteps}")
        print(f"FPS: {fps:.0f} | Elapsed: {elapsed_time/60:.1f}min")
        print(f"-" * 60)
        print(f"Episodes completed: {self.episode_num}")
        print(f"Mean episode reward: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"Mean episode length: {mean_length:.1f}")
        print(f"-" * 60)
        print(f"Policy loss: {update_info.get('policy_loss', 0):.4f}")
        print(f"Value loss: {update_info.get('value_loss', 0):.4f}")
        print(f"Entropy: {update_info.get('entropy', 0):.4f}")
        print(f"Clip fraction: {update_info.get('clip_fraction', 0)*100:.1f}%")
        print(f"Approx KL: {update_info.get('approx_kl', 0):.4f}")
        print(f"{'='*60}")
    
    def _save_checkpoint(self, suffix: str = None):
        """保存模型检查点"""
        if suffix:
            filename = f"ppo_{suffix}.pth"
        else:
            filename = f"ppo_step_{self.total_timesteps}.pth"
        
        path = os.path.join(self.checkpoint_dir, filename)
        self.agent.save(path)
    
    def evaluate(self, num_episodes: int = 10, render: bool = False) -> Dict[str, float]:
        """
        评估当前策略
        
        Args:
            num_episodes: 评估回合数
            render: 是否渲染环境
            
        Returns:
            评估统计信息
        """
        eval_rewards = []
        eval_lengths = []
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                if render:
                    self.env.render()
                    
                # 确定性选择动作
                action, _, _ = self.agent.select_action(state, deterministic=True)
                state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'all_rewards': eval_rewards,
        }
