"""
通用工具函数模块
包含所有强化学习算法共用的工具函数
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, List, Dict, Union
import gym
from gym import spaces


class SimpleRewardModel(nn.Module):
    """简单的奖励模型，用于演示目的"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        """
        初始化奖励模型
        
        Args:
            state_dim: 状态维度
            hidden_dim: 隐层维度
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim) 或 (state_dim,)
            
        Returns:
            奖励张量，形状为 (batch_size,) 或 (1,)
        """
        return self.network(state)


class SimplePolicy(nn.Module):
    """简单的策略网络，用于离散动作空间"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        """
        初始化策略网络
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度（动作数量）
            hidden_dim: 隐层维度
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播，返回动作的logits
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim) 或 (state_dim,)
            
        Returns:
            logits张量，形状为 (batch_size, action_dim) 或 (action_dim,)
        """
        return self.network(state)
    
    def get_action_probs(self, state: torch.Tensor) -> torch.Tensor:
        """
        获取动作概率分布
        
        Args:
            state: 状态张量
            
        Returns:
            动作概率张量
        """
        logits = self.forward(state)
        return torch.softmax(logits, dim=-1)
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[int, float]:
        """
        采样或获取最优动作
        
        Args:
            state: 状态张量
            deterministic: 是否使用确定性动作（greedy）
            
        Returns:
            (动作索引, 对数概率)
        """
        probs = self.get_action_probs(state)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
            log_prob = torch.log(probs[action] + 1e-8)
        else:
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
        return action.item(), log_prob.item()


class SimpleValueNetwork(nn.Module):
    """简单的价值网络，用于估计状态价值"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        """
        初始化价值网络
        
        Args:
            state_dim: 状态维度
            hidden_dim: 隐层维度
        """
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态张量，形状为 (batch_size, state_dim) 或 (state_dim,)
            
        Returns:
            价值张量，形状为 (batch_size,) 或 (1,)
        """
        return self.network(state).squeeze(-1)


class SimpleEnv(gym.Env):
    """
    简单的测试环境
    状态是一个连续向量，动作是离散的
    """
    
    def __init__(self, state_dim: int = 4, action_dim: int = 2, max_steps: int = 100):
        """
        初始化环境
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            max_steps: 最大步数
        """
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        
        # 定义动作空间和观察空间
        self.action_space = spaces.Discrete(action_dim)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(state_dim,), dtype=np.float32
        )
        
        # 初始化状态
        self.state = None
        self.step_count = 0
        
    def reset(self):
        """重置环境"""
        self.state = np.random.randn(self.state_dim).astype(np.float32)
        self.step_count = 0
        return self.state
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        执行一步
        
        Args:
            action: 动作索引
            
        Returns:
            (下一状态, 奖励, 是否完成, 信息字典)
        """
        # 简单的奖励函数：状态某个维度与动作相匹配时给予奖励
        reward = float(self.state[action % self.state_dim] > 0)
        
        # 转移到下一个状态
        self.state = np.random.randn(self.state_dim).astype(np.float32)
        self.step_count += 1
        
        # 检查是否完成
        done = self.step_count >= self.max_steps
        
        return self.state, reward, done, {}


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    next_value: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算广义优势估计 (GAE - Generalized Advantage Estimation)
    
    Args:
        rewards: 奖励序列，形状为 (trajectory_length,)
        values: 状态价值序列，形状为 (trajectory_length,)
        gamma: 折扣因子
        gae_lambda: GAE lambda 参数
        next_value: 终止状态的价值
        
    Returns:
        (优势序列, 回报序列)，均为形状 (trajectory_length,)
    """
    trajectory_length = len(rewards)
    advantages = np.zeros(trajectory_length)
    gae = 0.0
    
    # 从后向前计算
    for t in reversed(range(trajectory_length)):
        if t == trajectory_length - 1:
            next_val = next_value
        else:
            next_val = values[t + 1]
        
        # 时间差分误差 (TD error)
        delta = rewards[t] + gamma * next_val - values[t]
        
        # 累积GAE
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
    
    # 计算回报
    returns = advantages + values
    
    # 标准化优势
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    return advantages, returns


def convert_to_tensor(
    data: Union[np.ndarray, list],
    device: str = 'cpu',
    dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """
    将numpy数组或列表转换为torch张量
    
    Args:
        data: 输入数据
        device: 目标设备 ('cpu' 或 'cuda')
        dtype: 目标数据类型
        
    Returns:
        torch张量
    """
    if isinstance(data, np.ndarray):
        tensor = torch.from_numpy(data)
    else:
        tensor = torch.tensor(data)
    
    return tensor.to(device).to(dtype)


def set_seed(seed: int = 42):
    """
    设置随机种子
    
    Args:
        seed: 种子值
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


class TrajectorySampler:
    """
    轨迹采样器，用于收集环境交互数据
    """
    
    def __init__(self, env: gym.Env, policy: nn.Module, device: str = 'cpu'):
        """
        初始化采样器
        
        Args:
            env: gym环境
            policy: 策略网络
            device: 计算设备
        """
        self.env = env
        self.policy = policy
        self.device = device
        
    def sample_trajectory(self, max_steps: int = 100) -> Dict:
        """
        采样一条完整轨迹
        
        Args:
            max_steps: 最大步数
            
        Returns:
            包含轨迹数据的字典
        """
        states = []
        actions = []
        rewards = []
        log_probs = []
        
        state = self.env.reset()
        
        for _ in range(max_steps):
            states.append(state)
            
            # 转换为tensor并前向传播
            state_tensor = convert_to_tensor(state, device=self.device).unsqueeze(0)
            
            with torch.no_grad():
                logits = self.policy(state_tensor)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            
            action_idx = action.item()
            actions.append(action_idx)
            log_probs.append(log_prob.item())
            
            # 执行动作
            state, reward, done, _ = self.env.step(action_idx)
            rewards.append(reward)
            
            if done:
                break
        
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'log_probs': np.array(log_probs),
            'trajectory_length': len(states)
        }


def print_algo_info(algo_name: str, description: str):
    """
    打印算法信息
    
    Args:
        algo_name: 算法名称
        description: 算法描述
    """
    print("\n" + "="*60)
    print(f"算法: {algo_name}")
    print("="*60)
    print(description)
    print("="*60 + "\n")
