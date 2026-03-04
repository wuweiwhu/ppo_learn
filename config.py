"""
PPO项目配置文件

这个文件集中管理所有超参数和配置，方便实验调参
"""

from dataclasses import dataclass
from typing import List


@dataclass
class PPOConfig:
    """
    PPO算法核心配置类
    
    PPO (Proximal Policy Optimization) 是一种基于策略梯度的强化学习算法，
    主要特点是通过限制策略更新的幅度来提高训练稳定性。
    """
    
    # ==================== 环境配置 ====================
    env_name: str = "CartPole-v1"  # Gymnasium环境名称
    # 可选环境: "CartPole-v1", "LunarLander-v2", "Pendulum-v1"
    max_episode_steps: int = 500   # 每回合最大步数
    
    # ==================== 网络架构 ====================
    hidden_dims: List[int] = None  # 隐藏层维度，在__post_init__中设置
    
    # ==================== PPO核心超参数 ====================
    
    # 学习率
    lr_actor: float = 3e-4   # 策略网络(Actor)学习率
    lr_critic: float = 1e-3  # 价值网络(Critic)学习率
    # 注意: Critic通常使用更高学习率，因为价值估计更稳定
    
    # 折扣因子
    gamma: float = 0.99      # 未来奖励折扣因子 (0-1)
    # gamma接近1表示智能体更关注长期奖励
    
    # GAE (Generalized Advantage Estimation) 参数
    gae_lambda: float = 0.95  # GAE平滑参数
    # lambda=1: 使用完整的回报 (高方差，低偏差)
    # lambda=0: 使用单步TD误差 (低方差，高偏差)
    # 0.95是经验上较好的平衡点
    
    # PPO Clip参数 (核心创新点!)
    clip_epsilon: float = 0.2  # 重要性采样比率裁剪阈值
    # PPO通过限制新旧策略比率在 [1-clip, 1+clip] 范围内来防止策略更新过大
    # 这是PPO相比TRPO的主要简化，用简单的clip操作替代复杂的约束优化
    
    # 训练参数
    n_epochs: int = 4          # 每批次数据复用训练次数
    batch_size: int = 64       # 小批量大小
    # PPO的关键特点：可以重复利用同一批数据进行多次更新
    
    # 损失函数系数
    value_coef: float = 0.5    # 价值损失系数
    entropy_coef: float = 0.01 # 熵奖励系数 (鼓励探索)
    # 熵越高，策略越随机，鼓励探索；熵越低，策略越确定
    
    # ==================== 训练流程配置 ====================
    
    # 数据收集
    steps_per_update: int = 2048  # 每次更新收集的步数
    # PPO是on-policy算法，需要收集一批新数据后才能更新
    
    total_timesteps: int = 500000  # 总训练步数
    
    # ==================== 其他配置 ====================
    max_grad_norm: float = 0.5     # 梯度裁剪阈值，防止梯度爆炸
    use_gae: bool = True           # 是否使用GAE计算优势函数
    normalize_advantage: bool = True  # 是否标准化优势函数
    
    # 日志和保存
    log_interval: int = 10         # 日志打印间隔（轮次）
    save_interval: int = 100       # 模型保存间隔（轮次）
    
    # 随机种子
    seed: int = 42
    
    def __post_init__(self):
        """初始化后处理，设置默认值"""
        if self.hidden_dims is None:
            self.hidden_dims = [256, 256]  # 默认两层256维隐藏层


def get_config() -> PPOConfig:
    """获取默认配置"""
    return PPOConfig()


def print_config(config: PPOConfig):
    """打印配置信息"""
    print("=" * 50)
    print("PPO Configuration")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"  {key}: {value}")
    print("=" * 50)
