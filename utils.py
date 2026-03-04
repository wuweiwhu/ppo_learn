"""
工具函数模块

包含辅助函数，如: 日志记录、绘图、视频录制等
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional


def save_training_logs(
    log_data: Dict[str, List],
    save_dir: str = "logs",
    filename: str = "training_log.json"
):
    """
    保存训练日志到JSON文件
    
    Args:
        log_data: 包含训练数据的字典
        save_dir: 保存目录
        filename: 文件名
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)
    
    # 将numpy类型转换为Python原生类型
    serializable_data = {}
    for key, value in log_data.items():
        if isinstance(value, (np.ndarray, list)):
            serializable_data[key] = [float(v) for v in value]
        else:
            serializable_data[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_data, f, indent=2)
    
    print(f"Training logs saved to {filepath}")


def plot_training_curves(
    log_data: Dict[str, List],
    save_path: str = None,
    show: bool = True
):
    """
    绘制训练曲线
    
    Args:
        log_data: 包含训练数据的字典，需要包含:
            - episode_rewards: 回合奖励列表
            - policy_losses: 策略损失列表
            - value_losses: 价值损失列表
        save_path: 保存路径
        show: 是否显示图像
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 回合奖励曲线
    if 'episode_rewards' in log_data and log_data['episode_rewards']:
        ax = axes[0, 0]
        rewards = log_data['episode_rewards']
        ax.plot(rewards, alpha=0.3, label='Raw')
        
        # 平滑曲线
        if len(rewards) >= 100:
            smoothed = np.convolve(rewards, np.ones(100)/100, mode='valid')
            ax.plot(range(99, len(rewards)), smoothed, label='Smoothed (100 ep)')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Episode Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 2. 策略损失曲线
    if 'policy_losses' in log_data and log_data['policy_losses']:
        ax = axes[0, 1]
        ax.plot(log_data['policy_losses'])
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Policy Loss')
        ax.grid(True, alpha=0.3)
    
    # 3. 价值损失曲线
    if 'value_losses' in log_data and log_data['value_losses']:
        ax = axes[1, 0]
        ax.plot(log_data['value_losses'])
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Value Loss')
        ax.grid(True, alpha=0.3)
    
    # 4. 熵曲线
    if 'entropies' in log_data and log_data['entropies']:
        ax = axes[1, 1]
        ax.plot(log_data['entropies'])
        ax.set_xlabel('Update')
        ax.set_ylabel('Entropy')
        ax.set_title('Policy Entropy')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()


def moving_average(data: List[float], window: int = 100) -> np.ndarray:
    """
    计算移动平均
    
    Args:
        data: 输入数据列表
        window: 窗口大小
        
    Returns:
        移动平均数组
    """
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


class RunningMeanStd:
    """
    运行时计算均值和标准差
    
    用于状态归一化，这是实际工程中非常重要的技巧
    可以帮助网络更好地学习，特别是当状态各维度量纲不同时
    """
    
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0
        
    def update(self, x):
        """更新统计量"""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)
        
    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        """使用Welford算法增量更新均值和方差"""
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = M2 / total_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = total_count


class Logger:
    """
    简单的训练日志记录器
    
    用于记录和保存训练过程中的各种指标
    """
    
    def __init__(self):
        self.data = {
            'episode_rewards': [],
            'episode_lengths': [],
            'policy_losses': [],
            'value_losses': [],
            'entropies': [],
            'clip_fractions': [],
            'timesteps': [],
        }
        
    def log_episode(self, reward: float, length: int, timestep: int):
        """记录回合信息"""
        self.data['episode_rewards'].append(reward)
        self.data['episode_lengths'].append(length)
        self.data['timesteps'].append(timestep)
        
    def log_update(self, policy_loss: float, value_loss: float, 
                   entropy: float, clip_fraction: float):
        """记录更新信息"""
        self.data['policy_losses'].append(policy_loss)
        self.data['value_losses'].append(value_loss)
        self.data['entropies'].append(entropy)
        self.data['clip_fractions'].append(clip_fraction)
        
    def save(self, filepath: str):
        """保存日志"""
        save_training_logs(self.data, os.path.dirname(filepath), 
                          os.path.basename(filepath))
        
    def get_summary(self) -> Dict:
        """获取训练摘要"""
        summary = {}
        
        if self.data['episode_rewards']:
            rewards = self.data['episode_rewards']
            summary['mean_reward'] = np.mean(rewards)
            summary['std_reward'] = np.std(rewards)
            summary['max_reward'] = np.max(rewards)
            summary['min_reward'] = np.min(rewards)
            summary['total_episodes'] = len(rewards)
            
        if self.data['timesteps']:
            summary['total_timesteps'] = self.data['timesteps'][-1]
            
        return summary


def format_time(seconds: float) -> str:
    """将秒数格式化为易读的时间字符串"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}h"
