"""
可视化脚本

用于：
1. 从训练日志生成训练曲线图
2. 录制智能体玩游戏视频
3. 分析策略行为
"""

import argparse
import json
import os
import gymnasium as gym
import torch
import numpy as np
from pathlib import Path

from ppo.agent import PPOAgent
from config import PPOConfig
from utils import plot_training_curves


def visualize_training_log(log_path: str, save_dir: str = "plots"):
    """
    从日志文件可视化训练曲线
    
    Args:
        log_path: 日志文件路径
        save_dir: 图像保存目录
    """
    # 加载日志
    with open(log_path, 'r') as f:
        log_data = json.load(f)
    
    print(f"Loaded log from {log_path}")
    print(f"Total episodes: {len(log_data.get('episode_rewards', []))}")
    print(f"Total updates: {len(log_data.get('policy_losses', []))}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 生成图像路径
    filename = Path(log_path).stem + "_curves.png"
    save_path = os.path.join(save_dir, filename)
    
    # 绘制曲线
    plot_training_curves(log_data, save_path=save_path, show=True)


def record_video(
    checkpoint_path: str,
    env_name: str = "CartPole-v1",
    num_episodes: int = 3,
    save_dir: str = "videos",
    seed: int = 42
):
    """
    录制智能体玩游戏视频
    
    Args:
        checkpoint_path: 模型检查点路径
        env_name: 环境名称
        num_episodes: 录制回合数
        save_dir: 视频保存目录
        seed: 随机种子
    """
    try:
        import imageio
    except ImportError:
        print("Please install imageio: pip install imageio imageio-ffmpeg")
        return
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建环境
    env = gym.make(env_name, render_mode="rgb_array")
    
    # 获取环境信息
    state_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, 'n'):
        action_dim = env.action_space.n
        action_type = "discrete"
    else:
        action_dim = env.action_space.shape[0]
        action_type = "continuous"
    
    # 创建并加载智能体
    config = PPOConfig()
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_type=action_type,
        config=config
    )
    agent.load(checkpoint_path)
    
    print(f"Recording {num_episodes} episodes...")
    
    for episode in range(num_episodes):
        frames = []
        
        state, _ = env.reset(seed=seed + episode)
        done = False
        episode_reward = 0
        
        while not done:
            # 捕获帧
            frame = env.render()
            frames.append(frame)
            
            # 选择动作
            action, _, _ = agent.select_action(state, deterministic=True)
            
            # 执行动作
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        # 保存视频
        filename = f"{env_name}_episode{episode+1}_reward{episode_reward:.0f}.mp4"
        filepath = os.path.join(save_dir, filename)
        
        imageio.mimsave(filepath, frames, fps=30)
        print(f"Saved video: {filepath} (Reward: {episode_reward:.0f})")
    
    env.close()


def analyze_policy(checkpoint_path: str, env_name: str = "CartPole-v1"):
    """
    分析策略网络的行为
    
    输出策略的一些统计信息，如动作分布等
    """
    # 创建环境
    env = gym.make(env_name)
    
    state_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, 'n'):
        action_dim = env.action_space.n
        action_type = "discrete"
    else:
        action_dim = env.action_space.shape[0]
        action_type = "continuous"
    
    # 加载智能体
    config = PPOConfig()
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_type=action_type,
        config=config
    )
    agent.load(checkpoint_path)
    
    print("=" * 60)
    print("Policy Analysis")
    print("=" * 60)
    
    # 收集一些动作数据
    state, _ = env.reset()
    action_counts = np.zeros(action_dim)
    total_steps = 1000
    
    for _ in range(total_steps):
        action, _, _ = agent.select_action(state, deterministic=False)
        if action_type == "discrete":
            action_counts[action] += 1
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            state, _ = env.reset()
    
    if action_type == "discrete":
        print(f"\nAction distribution over {total_steps} steps:")
        for i in range(action_dim):
            print(f"  Action {i}: {action_counts[i]/total_steps*100:.1f}%")
    
    # 分析网络参数
    total_params = sum(p.numel() for p in agent.actor.parameters())
    print(f"\nActor network parameters: {total_params:,}")
    
    total_params = sum(p.numel() for p in agent.critic.parameters())
    print(f"Critic network parameters: {total_params:,}")
    
    env.close()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Visualize PPO training")
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # 绘制训练曲线命令
    plot_parser = subparsers.add_parser("plot", help="Plot training curves")
    plot_parser.add_argument("--log", type=str, required=True, help="Path to log file")
    plot_parser.add_argument("--save_dir", type=str, default="plots", help="Directory to save plots")
    
    # 录制视频命令
    video_parser = subparsers.add_parser("video", help="Record gameplay video")
    video_parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    video_parser.add_argument("--env", type=str, default="CartPole-v1", help="Environment name")
    video_parser.add_argument("--num_episodes", type=int, default=3, help="Number of episodes")
    video_parser.add_argument("--save_dir", type=str, default="videos", help="Directory to save videos")
    
    # 分析策略命令
    analyze_parser = subparsers.add_parser("analyze", help="Analyze policy")
    analyze_parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    analyze_parser.add_argument("--env", type=str, default="CartPole-v1", help="Environment name")
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    if args.command == "plot":
        visualize_training_log(args.log, args.save_dir)
    elif args.command == "video":
        record_video(args.checkpoint, args.env, args.num_episodes, args.save_dir)
    elif args.command == "analyze":
        analyze_policy(args.checkpoint, args.env)
    else:
        print("Please specify a command: plot, video, or analyze")


if __name__ == "__main__":
    main()
