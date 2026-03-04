"""
PPO评估脚本

用于加载训练好的模型并进行评估/演示

使用方法:
    python evaluate.py --checkpoint checkpoints/ppo_final.pth --env CartPole-v1
"""

import argparse
import gymnasium as gym
import torch
import numpy as np
import time

from ppo.agent import PPOAgent
from config import PPOConfig


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Evaluate PPO agent")
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    
    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        help="Environment name"
    )
    
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=10,
        help="Number of episodes to evaluate"
    )
    
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    parser.add_argument(
        "--delay",
        type=float,
        default=0.02,
        help="Delay between frames when rendering (seconds)"
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # ==================== 1. 创建环境 ====================
    print(f"Creating environment: {args.env}")
    render_mode = "human" if args.render else None
    env = gym.make(args.env, render_mode=render_mode)
    
    # 获取环境信息
    state_dim = env.observation_space.shape[0]
    
    if hasattr(env.action_space, 'n'):
        action_dim = env.action_space.n
        action_type = "discrete"
    else:
        action_dim = env.action_space.shape[0]
        action_type = "continuous"
    
    print(f"State dim: {state_dim}, Action dim: {action_dim}, Action type: {action_type}")
    
    # ==================== 2. 创建并加载模型 ====================
    config = PPOConfig()
    
    print("\nCreating agent...")
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_type=action_type,
        config=config
    )
    
    print(f"Loading checkpoint from {args.checkpoint}")
    agent.load(args.checkpoint)
    
    # ==================== 3. 评估 ====================
    print(f"\nEvaluating for {args.num_episodes} episodes...")
    print("=" * 60)
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(args.num_episodes):
        state, _ = env.reset(seed=args.seed + episode)
        episode_reward = 0
        episode_length = 0
        done = False
        
        print(f"\nEpisode {episode + 1}/{args.num_episodes}")
        
        while not done:
            # 确定性选择动作
            action, _, _ = agent.select_action(state, deterministic=True)
            
            # 执行动作
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            # 渲染延迟
            if args.render:
                time.sleep(args.delay)
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"  Reward: {episode_reward:.2f} | Length: {episode_length}")
    
    # ==================== 4. 打印统计结果 ====================
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.1f}")
    print(f"Min reward: {np.min(episode_rewards):.2f}")
    print(f"Max reward: {np.max(episode_rewards):.2f}")
    print("=" * 60)
    
    env.close()


if __name__ == "__main__":
    main()
