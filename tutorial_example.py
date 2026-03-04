"""
PPO教程示例脚本

这个脚本逐步展示PPO的每个组件是如何工作的，
适合作为学习PPO的入门教程
"""

import torch
import numpy as np
import gymnasium as gym

from ppo.agent import PPOAgent
from ppo.memory import PPOMemory
from config import PPOConfig


def tutorial_step1_understand_networks():
    """
    步骤1: 理解Actor-Critic网络
    
    Actor: 策略网络，输入状态，输出动作分布
    Critic: 价值网络，输入状态，输出价值估计
    """
    print("=" * 60)
    print("步骤1: Actor-Critic网络介绍")
    print("=" * 60)
    
    # 创建简单的环境
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"\n环境: CartPole-v1")
    print(f"  状态维度: {state_dim} (车位置, 车速, 杆角度, 杆角速度)")
    print(f"  动作维度: {action_dim} (左移, 右移)")
    
    # 创建配置和智能体
    config = PPOConfig()
    agent = PPOAgent(state_dim, action_dim, "discrete", config)
    
    # 重置环境
    state, _ = env.reset(seed=42)
    print(f"\n当前状态: {state}")
    
    # 使用Actor选择动作
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        dist = agent.actor(state_tensor)
        action_probs = dist.probs.numpy()[0]
        
    print(f"\nActor (策略网络) 输出:")
    print(f"  动作0 (左移) 概率: {action_probs[0]:.3f}")
    print(f"  动作1 (右移) 概率: {action_probs[1]:.3f}")
    print(f"  → 策略根据当前状态决定向左或向右推")
    
    # 使用Critic估计价值
    with torch.no_grad():
        value = agent.critic(state_tensor).item()
        
    print(f"\nCritic (价值网络) 输出:")
    print(f"  状态价值 V(s): {value:.3f}")
    print(f"  → 评估当前状态的好坏（预期能获得多少累积奖励）")
    
    env.close()
    print("\n")


def tutorial_step2_collect_experience():
    """
    步骤2: 收集经验
    
    展示智能体如何与环境交互收集数据
    """
    print("=" * 60)
    print("步骤2: 收集经验")
    print("=" * 60)
    
    env = gym.make("CartPole-v1")
    config = PPOConfig()
    agent = PPOAgent(4, 2, "discrete", config)
    memory = PPOMemory()
    
    print("\n收集5步经验...")
    print("-" * 40)
    
    state, _ = env.reset(seed=42)
    
    for step in range(5):
        # 选择动作
        action, log_prob, value = agent.select_action(state)
        
        # 执行动作
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # 存储经验
        memory.add(state, np.array([action]), reward, value, log_prob, done, next_state)
        
        print(f"Step {step+1}:")
        print(f"  State:     [{state[0]:+.2f}, {state[1]:+.2f}, {state[2]:+.2f}, {state[3]:+.2f}]")
        print(f"  Action:    {action} {'(左)' if action == 0 else '(右)'}")
        print(f"  Reward:    {reward}")
        print(f"  Value:     {value:.3f}")
        print(f"  Log Prob:  {log_prob:.3f}")
        print(f"  Done:      {done}")
        
        state = next_state
        if done:
            break
    
    print(f"\n共收集 {len(memory)} 条经验")
    print("这些经验将用于训练，但PPO是on-policy算法，只用一次就丢弃")
    
    env.close()
    print("\n")


def tutorial_step3_gae_calculation():
    """
    步骤3: GAE计算
    
    展示如何使用GAE计算优势函数
    """
    print("=" * 60)
    print("步骤3: GAE (Generalized Advantage Estimation)")
    print("=" * 60)
    
    env = gym.make("CartPole-v1")
    config = PPOConfig()
    agent = PPOAgent(4, 2, "discrete", config)
    memory = PPOMemory()
    
    # 收集一小段经验
    state, _ = env.reset(seed=42)
    for _ in range(10):
        action, log_prob, value = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        memory.add(state, np.array([action]), reward, value, log_prob, done, next_state)
        state = next_state
        if done:
            break
    
    # 获取最后状态的价值
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        last_value = agent.critic(state_tensor).item()
    
    print(f"\n收集数据: {len(memory)} 步")
    print(f"最后状态价值估计: {last_value:.3f}")
    print("\nGAE计算:")
    print("-" * 40)
    print("公式: A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...")
    print("其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)")
    print("-" * 40)
    
    # 计算GAE
    advantages, returns = memory.compute_gae(last_value, gamma=0.99, gae_lambda=0.95)
    
    print("\n计算结果 (前5步):")
    for i in range(min(5, len(advantages))):
        print(f"  Step {i}: Advantage = {advantages[i]:+.3f}, Return = {returns[i]:+.3f}")
    
    print(f"\nAdvantage的含义:")
    print(f"  > 0: 动作比平均好 (鼓励)")
    print(f"  < 0: 动作比平均差 (抑制)")
    
    env.close()
    print("\n")


def tutorial_step4_ppo_loss():
    """
    步骤4: PPO损失函数
    
    详细解释PPO的核心创新：裁剪目标函数
    """
    print("=" * 60)
    print("步骤4: PPO Clip 损失函数")
    print("=" * 60)
    
    print("\n这是PPO最核心的创新！")
    print("-" * 40)
    
    # 模拟数据
    advantages = torch.tensor([1.0, -0.5, 2.0, -1.0])  # 优势函数
    old_log_probs = torch.tensor([-0.5, -0.3, -0.4, -0.6])  # 旧策略的log prob
    new_log_probs = torch.tensor([-0.4, -0.5, -0.2, -0.8])  # 新策略的log prob
    
    # 计算比率
    ratio = torch.exp(new_log_probs - old_log_probs)
    
    print("\n假设我们有4个样本:")
    print(f"  Advantages:    {advantages.numpy()}")
    print(f"  Old log probs: {old_log_probs.numpy()}")
    print(f"  New log probs: {new_log_probs.numpy()}")
    print(f"  Ratios:        {ratio.numpy()}")
    
    # PPO裁剪
    eps = 0.2
    print(f"\n裁剪阈值 ε = {eps}")
    print(f"裁剪范围: [{1-eps}, {1+eps}] = [{1-eps:.1f}, {1+eps:.1f}]")
    
    # 未裁剪目标
    surr1 = ratio * advantages
    
    # 裁剪目标
    clipped_ratio = torch.clamp(ratio, 1 - eps, 1 + eps)
    surr2 = clipped_ratio * advantages
    
    print("\n计算过程:")
    print("-" * 40)
    for i in range(len(ratio)):
        print(f"\n样本 {i+1} (Advantage = {advantages[i]:+.1f}):")
        print(f"  Ratio: {ratio[i]:.3f}")
        print(f"  Clipped Ratio: {clipped_ratio[i]:.3f}")
        print(f"  Unclipped target: {surr1[i]:+.3f}")
        print(f"  Clipped target:   {surr2[i]:+.3f}")
        
        if advantages[i] > 0:
            print(f"  → Advantage > 0 (好动作)，取 min({surr1[i]:+.3f}, {surr2[i]:+.3f}) = {min(surr1[i], surr2[i]):+.3f}")
            print(f"  → 限制比率不要过大，防止过度优化")
        else:
            print(f"  → Advantage < 0 (坏动作)，取 min({surr1[i]:+.3f}, {surr2[i]:+.3f}) = {min(surr1[i], surr2[i]):+.3f}")
            print(f"  → 限制比率不要过小，防止彻底抛弃")
    
    # 最终损失
    policy_loss = -torch.min(surr1, surr2).mean()
    print(f"\n最终策略损失: {policy_loss:.3f}")
    print("\n")


def tutorial_step5_full_training_loop():
    """
    步骤5: 完整训练循环
    
    展示一个简化的训练循环
    """
    print("=" * 60)
    print("步骤5: 完整训练循环")
    print("=" * 60)
    
    env = gym.make("CartPole-v1")
    config = PPOConfig(
        total_timesteps=10000,  # 少量步数用于演示
        steps_per_update=512,    # 每512步更新一次
        n_epochs=4,
        batch_size=64,
        log_interval=1,
    )
    agent = PPOAgent(4, 2, "discrete", config)
    memory = PPOMemory(device=agent.device)
    
    print("\n开始训练 (简化版)...")
    print(f"配置: {config.steps_per_update}步/update, {config.n_epochs} epochs, batch_size={config.batch_size}")
    print("-" * 40)
    
    state, _ = env.reset(seed=42)
    total_timesteps = 0
    update_count = 0
    
    while total_timesteps < config.total_timesteps:
        # ====== 1. 收集数据 ======
        memory.clear()
        episode_reward = 0
        
        for _ in range(config.steps_per_update):
            action, log_prob, value = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            memory.add(state, np.array([action]), reward, value, log_prob, done, next_state)
            
            episode_reward += reward
            total_timesteps += 1
            state = next_state
            
            if done:
                state, _ = env.reset()
        
        # 获取最后状态价值
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            last_value = agent.critic(state_tensor).squeeze().item()
        
        # ====== 2. 计算GAE ======
        advantages, returns = memory.compute_gae(
            last_value, config.gamma, config.gae_lambda
        )
        
        # 标准化优势
        advantages = (np.array(advantages) - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # ====== 3. 更新策略 (多epoch) ======
        batches = memory.generate_batches(
            advantages.tolist(), returns.tolist(), config.batch_size
        )
        
        for epoch in range(config.n_epochs):
            for batch in batches:
                loss, info = agent.compute_ppo_loss(batch)
                # 简化的更新 (实际使用优化器)
        
        update_count += 1
        
        if update_count % config.log_interval == 0:
            print(f"Update {update_count:3d} | Steps {total_timesteps:5d} | "
                  f"Policy Loss: {info['policy_loss']:+.4f} | "
                  f"Clip Frac: {info['clip_fraction']*100:5.1f}%")
    
    print("-" * 40)
    print("训练完成!")
    
    # 测试
    print("\n测试训练后的策略:")
    state, _ = env.reset(seed=123)
    total_reward = 0
    
    for _ in range(500):
        action, _, _ = agent.select_action(state, deterministic=True)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    
    print(f"  测试回合奖励: {total_reward}")
    
    env.close()
    print("\n")


def main():
    """运行所有教程步骤"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 15 + "PPO算法教程" + " " * 32 + "║")
    print("║" + " " * 8 + "Proximal Policy Optimization" + " " * 22 + "║")
    print("╚" + "=" * 58 + "╝")
    print("\n")
    
    # 依次运行每个步骤
    tutorial_step1_understand_networks()
    input("按回车继续...")
    
    tutorial_step2_collect_experience()
    input("按回车继续...")
    
    tutorial_step3_gae_calculation()
    input("按回车继续...")
    
    tutorial_step4_ppo_loss()
    input("按回车继续...")
    
    tutorial_step5_full_training_loop()
    
    print("=" * 60)
    print("教程结束!")
    print("=" * 60)
    print("\n建议:")
    print("  1. 阅读代码中的详细注释")
    print("  2. 运行 python train.py 进行实际训练")
    print("  3. 尝试修改超参数观察效果")
    print("\n")


if __name__ == "__main__":
    main()
