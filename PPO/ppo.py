"""
PPO (Proximal Policy Optimization) 算法实现
这是一个现代的强化学习算法，通过信任域优化来稳定训练
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, List
import sys
sys.path.insert(0, '/Users/tangzixia/Documents/Code/RLHF')

from common.utils import (
    SimplePolicy, SimpleValueNetwork, SimpleEnv,
    compute_gae, convert_to_tensor, set_seed, TrajectorySampler,
    print_algo_info
)


class PPOAgent:
    """
    PPO智能体
    
    PPO通过限制策略更新步长来实现稳定的策略梯度优化。
    关键特性：
    1. 使用剪裁的替代目标函数
    2. 多个epoch的小批量梯度更新
    3. 价值函数用于减少方差
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        num_epochs: int = 4,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        初始化PPO智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            learning_rate: 学习率
            gamma: 折扣因子
            gae_lambda: GAE lambda参数
            clip_ratio: PPO剪裁比率，推荐0.1-0.3
            entropy_coef: 熵正则化系数，鼓励探索
            value_coef: 价值函数损失系数
            num_epochs: 每个轨迹的训练epoch数
            batch_size: 小批量大小
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.device = device
        
        # 初始化策略网络
        self.policy = SimplePolicy(state_dim, action_dim).to(device)
        # 初始化价值网络
        self.value_net = SimpleValueNetwork(state_dim).to(device)
        
        # 初始化优化器
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=learning_rate)
        
        # 记录训练统计信息
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'mean_reward': []
        }
        
    def compute_policy_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        old_log_probs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算PPO策略损失
        
        PPO使用剪裁替代目标：
        L^CLIP = E_t[min(r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t)]
        其中 r_t 是重要性采样比率 π_new / π_old
        
        Args:
            states: 状态张量，形状 (batch_size, state_dim)
            actions: 动作张量，形状 (batch_size,)
            advantages: 优势张量，形状 (batch_size,)
            old_log_probs: 旧的对数概率，形状 (batch_size,)
            
        Returns:
            (策略损失, 熵)
        """
        # 获取新的对数概率
        logits = self.policy(states)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        new_log_probs = dist.log_prob(actions)
        
        # 计算重要性采样比率
        log_ratio = new_log_probs - old_log_probs
        ratio = torch.exp(log_ratio)
        
        # 计算策略梯度和剪裁
        unclipped_loss = -ratio * advantages
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
        clipped_loss = -clipped_ratio * advantages
        
        # 取较大的损失（更保守）
        policy_loss = torch.max(unclipped_loss, clipped_loss).mean()
        
        # 计算熵（正则化项，鼓励探索）
        entropy = dist.entropy().mean()
        
        return policy_loss - self.entropy_coef * entropy, entropy
    
    def compute_value_loss(
        self,
        states: torch.Tensor,
        returns: torch.Tensor
    ) -> torch.Tensor:
        """
        计算价值函数损失（MSE）
        
        Args:
            states: 状态张量，形状 (batch_size, state_dim)
            returns: 回报张量，形状 (batch_size,)
            
        Returns:
            价值损失
        """
        values = self.value_net(states)
        value_loss = nn.functional.mse_loss(values, returns)
        return value_loss
    
    def update(self, trajectory: Dict):
        """
        使用单个轨迹数据更新策略和价值网络
        
        Args:
            trajectory: 包含轨迹数据的字典
        """
        # 提取轨迹数据
        states = trajectory['states']
        actions = trajectory['actions']
        rewards = trajectory['rewards']
        old_log_probs = trajectory['log_probs']
        
        # 计算状态价值
        with torch.no_grad():
            state_tensors = convert_to_tensor(states, device=self.device)
            values = self.value_net(state_tensors).cpu().numpy()
        
        # 计算GAE
        advantages, returns = compute_gae(
            rewards, values, self.gamma, self.gae_lambda
        )
        
        # 转换为张量
        states_tensor = convert_to_tensor(states, device=self.device)
        actions_tensor = convert_to_tensor(actions, device=self.device, dtype=torch.long)
        advantages_tensor = convert_to_tensor(advantages, device=self.device)
        returns_tensor = convert_to_tensor(returns, device=self.device)
        old_log_probs_tensor = convert_to_tensor(old_log_probs, device=self.device)
        
        # 多个epoch的小批量更新
        num_samples = len(states)
        
        for epoch in range(self.num_epochs):
            # 随机打乱数据
            indices = np.random.permutation(num_samples)
            
            for i in range(0, num_samples, self.batch_size):
                batch_indices = indices[i:i + self.batch_size]
                
                # 提取小批量
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                
                # 更新策略
                policy_loss, entropy = self.compute_policy_loss(
                    batch_states, batch_actions, batch_advantages, batch_old_log_probs
                )
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.policy_optimizer.step()
                
                # 更新价值网络
                value_loss = self.compute_value_loss(batch_states, batch_returns)
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=0.5)
                self.value_optimizer.step()
                
                # 记录统计信息
                self.training_stats['policy_loss'].append(policy_loss.item())
                self.training_stats['value_loss'].append(value_loss.item())
                self.training_stats['entropy'].append(entropy.item())
        
        # 记录平均奖励
        mean_reward = np.mean(rewards)
        self.training_stats['mean_reward'].append(mean_reward)
    
    def train(self, env: SimpleEnv, num_iterations: int = 100, max_steps: int = 100):
        """
        训练PPO智能体
        
        Args:
            env: gym环境
            num_iterations: 迭代次数
            max_steps: 每个轨迹的最大步数
        """
        print_algo_info(
            "PPO (Proximal Policy Optimization)",
            "使用剪裁替代目标的策略梯度算法，" +
            "通过限制单步更新大小实现稳定训练。\n" +
            f"配置: clip_ratio={self.clip_ratio}, epochs={self.num_epochs}"
        )
        
        sampler = TrajectorySampler(env, self.policy, self.device)
        
        for iteration in range(num_iterations):
            # 采样轨迹
            trajectory = sampler.sample_trajectory(max_steps)
            
            # 更新策略
            self.update(trajectory)
            
            if (iteration + 1) % 10 == 0:
                mean_reward = np.mean(self.training_stats['mean_reward'][-10:])
                print(f"迭代 {iteration + 1}/{num_iterations} | "
                      f"平均奖励: {mean_reward:.4f}")
        
        return self.training_stats


if __name__ == "__main__":
    # 设置随机种子
    set_seed(42)
    
    # 创建环境
    env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)
    
    # 创建PPO智能体
    agent = PPOAgent(
        state_dim=4,
        action_dim=2,
        learning_rate=3e-4,
        clip_ratio=0.2,
        num_epochs=4,
        batch_size=32
    )
    
    # 训练
    stats = agent.train(env, num_iterations=50, max_steps=50)
    
    # 打印最终统计信息
    print("\n" + "="*60)
    print("PPO 训练完成")
    print("="*60)
    print(f"最后10次迭代的平均奖励: {np.mean(stats['mean_reward'][-10:]):.4f}")
    print(f"最后10次迭代的平均策略损失: {np.mean(stats['policy_loss'][-100:]):.4f}")
    print(f"最后10次迭代的平均价值损失: {np.mean(stats['value_loss'][-100:]):.4f}")
