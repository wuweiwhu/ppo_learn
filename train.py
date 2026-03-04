"""
PPO训练脚本

这是项目的入口脚本，用于启动训练流程

使用方法:
    python train.py --env CartPole-v1 --total_timesteps 500000
"""

import argparse
import gymnasium as gym
import torch
import numpy as np
import random
import os

from config import PPOConfig, print_config
from ppo.agent import PPOAgent
from ppo.trainer import PPOTrainer


def set_seed(seed: int):
    """
    设置随机种子，保证实验可复现
    
    在强化学习中，需要同时设置:
    - Python random
    - NumPy random
    - PyTorch random
    - 环境随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保CUDA操作确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_env(env_name: str, seed: int, max_episode_steps: int = None):
    """
    创建并包装环境
    
    Args:
        env_name: 环境名称
        seed: 随机种子
        max_episode_steps: 每回合最大步数限制
        
    Returns:
        env: 创建的环境
    """
    # 创建环境
    env = gym.make(env_name)
    
    # 可选：限制回合长度，防止某些环境陷入无限循环
    if max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    
    # 记录原始奖励（用于监控，不归一化）
    env = gym.wrappers.RecordEpisodeStatistics(env)
    
    return env


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Train PPO agent")
    
    # 环境参数
    parser.add_argument(
        "--env", 
        type=str, 
        default="CartPole-v1",
        help="Gymnasium environment name"
    )
    
    # 训练参数
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=500000,
        help="Total training timesteps"
    )
    
    parser.add_argument(
        "--steps_per_update",
        type=int,
        default=2048,
        help="Steps to collect before each update"
    )
    
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=4,
        help="Number of epochs per update"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for training"
    )
    
    # PPO特定参数
    parser.add_argument(
        "--lr_actor",
        type=float,
        default=3e-4,
        help="Learning rate for actor"
    )
    
    parser.add_argument(
        "--lr_critic",
        type=float,
        default=1e-3,
        help="Learning rate for critic"
    )
    
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor"
    )
    
    parser.add_argument(
        "--gae_lambda",
        type=float,
        default=0.95,
        help="GAE lambda parameter"
    )
    
    parser.add_argument(
        "--clip_epsilon",
        type=float,
        default=0.2,
        help="PPO clipping parameter"
    )
    
    parser.add_argument(
        "--entropy_coef",
        type=float,
        default=0.01,
        help="Entropy coefficient"
    )
    
    parser.add_argument(
        "--value_coef",
        type=float,
        default=0.5,
        help="Value loss coefficient"
    )
    
    # 其他参数
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    parser.add_argument(
        "--hidden_dims",
        type=int,
        nargs="+",
        default=[256, 256],
        help="Hidden layer dimensions"
    )
    
    parser.add_argument(
        "--log_interval",
        type=int,
        default=10,
        help="Logging interval (in updates)"
    )
    
    parser.add_argument(
        "--save_interval",
        type=int,
        default=100,
        help="Model save interval (in updates)"
    )
    
    parser.add_argument(
        "--log_dir",
        type=str,
        default="logs",
        help="Directory for logs"
    )
    
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory for checkpoints"
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    # ==================== 1. 解析参数和配置 ====================
    args = parse_args()
    
    # 创建配置对象
    config = PPOConfig(
        env_name=args.env,
        total_timesteps=args.total_timesteps,
        steps_per_update=args.steps_per_update,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        seed=args.seed,
        hidden_dims=args.hidden_dims,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    
    # 打印配置
    print_config(config)
    
    # ==================== 2. 设置随机种子 ====================
    set_seed(config.seed)
    
    # ==================== 3. 创建环境 ====================
    print(f"\nCreating environment: {config.env_name}")
    env = make_env(config.env_name, config.seed, config.max_episode_steps)
    
    # 获取环境信息
    state_dim = env.observation_space.shape[0]
    
    # 判断动作空间类型
    if hasattr(env.action_space, 'n'):
        # 离散动作空间
        action_dim = env.action_space.n
        action_type = "discrete"
        print(f"Action space: Discrete ({action_dim} actions)")
    else:
        # 连续动作空间
        action_dim = env.action_space.shape[0]
        action_type = "continuous"
        print(f"Action space: Continuous ({action_dim} dimensions)")
    
    print(f"State space: {state_dim} dimensions")
    
    # ==================== 4. 创建智能体 ====================
    print("\nCreating PPO agent...")
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_type=action_type,
        config=config
    )
    
    # 打印网络结构
    print("\nActor network:")
    print(agent.actor)
    print(f"\nTotal parameters: {sum(p.numel() for p in agent.actor.parameters())}")
    
    print("\nCritic network:")
    print(agent.critic)
    print(f"\nTotal parameters: {sum(p.numel() for p in agent.critic.parameters())}")
    
    # ==================== 5. 创建训练器并训练 ====================
    trainer = PPOTrainer(
        env=env,
        agent=agent,
        config=config,
        log_dir=args.log_dir,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # 开始训练
    trainer.train()
    
    # ==================== 6. 最终评估 ====================
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    eval_results = trainer.evaluate(num_episodes=10, render=False)
    print(f"Mean reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    print(f"All episode rewards: {eval_results['all_rewards']}")
    
    # 关闭环境
    env.close()
    
    print("\nDone!")


if __name__ == "__main__":
    main()
