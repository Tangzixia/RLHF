"""
GRPO (Generative Reward-guided Policy Optimization) 算法实现
这是一个结合生成模型和奖励指导的强化学习算法
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, List
import sys
sys.path.insert(0, '/Users/tangzixia/Documents/Code/RLHF')

from common.utils import (
    SimplePolicy, SimpleValueNetwork, SimpleRewardModel,
    SimpleEnv, compute_gae, convert_to_tensor, set_seed,
    TrajectorySampler, print_algo_info
)


class GRPOAgent:
    """
    GRPO (Generative Reward-guided Policy Optimization) 智能体
    
    GRPO是一个结合了以下特性的强化学习算法：
    1. 显式的奖励函数指导
    2. 策略梯度优化
    3. 生成式模型的思想
    4. 多目标平衡
    
    核心思想：
    - 使用奖励函数评估状态-动作对
    - 通过梯度上升最大化期望奖励
    - 加入KL散度正则化防止过度优化
    - 使用价值函数作为baseline减少方差
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        reward_scale: float = 1.0,
        kl_coef: float = 0.1,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        batch_size: int = 32,
        device: str = 'cpu'
    ):
        """
        初始化GRPO智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            learning_rate: 学习率
            gamma: 折扣因子
            gae_lambda: GAE lambda参数
            reward_scale: 奖励缩放系数
            kl_coef: KL散度正则化系数
            entropy_coef: 熵正则化系数
            value_coef: 价值函数损失系数
            batch_size: 小批量大小
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.reward_scale = reward_scale
        self.kl_coef = kl_coef
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.batch_size = batch_size
        self.device = device
        
        # 初始化策略网络
        self.policy = SimplePolicy(state_dim, action_dim).to(device)
        # 初始化参考策略（用于KL散度计算）
        self.reference_policy = SimplePolicy(state_dim, action_dim).to(device)
        self.reference_policy.load_state_dict(self.policy.state_dict())
        self.reference_policy.eval()
        for param in self.reference_policy.parameters():
            param.requires_grad = False
        
        # 初始化奖励模型
        self.reward_model = SimpleRewardModel(state_dim).to(device)
        # 初始化价值网络
        self.value_net = SimpleValueNetwork(state_dim).to(device)
        
        # 初始化优化器
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.reward_optimizer = optim.Adam(self.reward_model.parameters(), lr=learning_rate)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=learning_rate)
        
        # 记录训练统计
        self.training_stats = {
            'policy_loss': [],
            'value_loss': [],
            'reward_loss': [],
            'entropy': [],
            'mean_reward': [],
            'kl_divergence': []
        }
        
    def compute_log_probs(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        policy: nn.Module
    ) -> torch.Tensor:
        """
        计算策略的对数概率
        
        Args:
            states: 状态张量，形状 (batch_size, state_dim)
            actions: 动作张量，形状 (batch_size,)
            policy: 策略网络
            
        Returns:
            对数概率张量，形状 (batch_size,)
        """
        logits = policy(states)
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log(probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1) + 1e-8)
        return log_probs
    
    def compute_kl_divergence(
        self,
        states: torch.Tensor,
        actions: torch.Tensor
    ) -> torch.Tensor:
        """
        计算当前策略与参考策略之间的KL散度
        
        KL(π || π_ref) = E[log π(a|s) - log π_ref(a|s)]
        
        Args:
            states: 状态张量
            actions: 动作张量
            
        Returns:
            KL散度
        """
        log_probs = self.compute_log_probs(states, actions, self.policy)
        
        with torch.no_grad():
            ref_log_probs = self.compute_log_probs(states, actions, self.reference_policy)
        
        kl_div = (log_probs - ref_log_probs).mean()
        return kl_div
    
    def compute_policy_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        predicted_rewards: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算GRPO策略损失
        
        GRPO损失 = -E[log π(a|s) * (A_t + reward_scale * r_pred(s,a))]
                  + kl_coef * KL(π || π_ref)
                  - entropy_coef * H(π)
        
        Args:
            states: 状态张量
            actions: 动作张量
            advantages: 优势张量
            predicted_rewards: 预测的奖励张量
            
        Returns:
            (策略损失, 熵, KL散度)
        """
        # 计算对数概率
        logits = self.policy(states)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        
        # 结合优势和预测奖励
        combined_advantage = advantages + self.reward_scale * predicted_rewards
        
        # 策略梯度损失
        policy_loss = -(log_probs * combined_advantage).mean()
        
        # 计算KL散度约束
        kl_div = self.compute_kl_divergence(states, actions)
        
        # 计算熵
        entropy = dist.entropy().mean()
        
        # 总损失 = 策略梯度损失 + KL约束 - 熵奖励
        total_loss = policy_loss + self.kl_coef * kl_div - self.entropy_coef * entropy
        
        return total_loss, entropy, kl_div
    
    def compute_value_loss(
        self,
        states: torch.Tensor,
        returns: torch.Tensor
    ) -> torch.Tensor:
        """计算价值函数损失"""
        values = self.value_net(states)
        value_loss = nn.functional.mse_loss(values, returns)
        return value_loss
    
    def compute_reward_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor
    ) -> torch.Tensor:
        """
        计算奖励模型损失
        
        奖励模型用来预测环境奖励，从而指导策略优化
        
        Args:
            states: 状态张量
            actions: 动作张量
            rewards: 实际环境奖励
            
        Returns:
            奖励模型的MSE损失
        """
        # 构造(state, action)对的特征
        # 简单方法：将动作编码为one-hot向量并与状态拼接
        action_one_hot = torch.nn.functional.one_hot(actions, num_classes=self.action_dim).float()
        state_action_features = torch.cat([states, action_one_hot], dim=-1)
        
        # 预测奖励
        # 注意：这里我们使用状态来预测，实际应该使用state-action对
        # 为了简化，我们直接使用状态
        predicted_rewards = self.reward_model(states).squeeze(-1)
        
        # 计算MSE损失
        reward_loss = nn.functional.mse_loss(predicted_rewards, rewards)
        return reward_loss
    
    def update(self, trajectory: Dict):
        """
        使用单个轨迹数据更新策略、奖励模型和价值网络
        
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
        rewards_tensor = convert_to_tensor(rewards, device=self.device)
        
        # 多个epoch的小批量更新
        num_samples = len(states)
        
        for epoch in range(4):  # 4个epoch
            # 随机打乱数据
            indices = np.random.permutation(num_samples)
            
            for i in range(0, num_samples, self.batch_size):
                batch_indices = indices[i:i + self.batch_size]
                
                # 提取小批量
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_rewards = rewards_tensor[batch_indices]
                
                # 预测奖励
                with torch.enable_grad():
                    predicted_rewards = self.reward_model(batch_states).squeeze(-1)
                    
                    # 更新策略
                    policy_loss, entropy, kl_div = self.compute_policy_loss(
                        batch_states, batch_actions, batch_advantages, predicted_rewards
                    )
                    self.policy_optimizer.zero_grad()
                    policy_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                    self.policy_optimizer.step()
                
                # 更新奖励模型
                reward_loss = self.compute_reward_loss(
                    batch_states, batch_actions, batch_rewards
                )
                self.reward_optimizer.zero_grad()
                reward_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.reward_model.parameters(), max_norm=0.5)
                self.reward_optimizer.step()
                
                # 更新价值网络
                value_loss = self.compute_value_loss(batch_states, batch_returns)
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=0.5)
                self.value_optimizer.step()
                
                # 记录统计信息
                self.training_stats['policy_loss'].append(policy_loss.item())
                self.training_stats['value_loss'].append(value_loss.item())
                self.training_stats['reward_loss'].append(reward_loss.item())
                self.training_stats['entropy'].append(entropy.item())
                self.training_stats['kl_divergence'].append(kl_div.item())
        
        # 记录平均奖励
        mean_reward = np.mean(rewards)
        self.training_stats['mean_reward'].append(mean_reward)
    
    def train(self, env: SimpleEnv, num_iterations: int = 100, max_steps: int = 100):
        """
        训练GRPO智能体
        
        Args:
            env: gym环境
            num_iterations: 迭代次数
            max_steps: 每个轨迹的最大步数
        """
        print_algo_info(
            "GRPO (Generative Reward-guided Policy Optimization)",
            "结合显式奖励函数和策略梯度的强化学习算法。\n" +
            f"配置: reward_scale={self.reward_scale}, kl_coef={self.kl_coef}"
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
    
    # 创建GRPO智能体
    agent = GRPOAgent(
        state_dim=4,
        action_dim=2,
        learning_rate=3e-4,
        reward_scale=1.0,
        kl_coef=0.1,
        batch_size=32
    )
    
    # 训练
    stats = agent.train(env, num_iterations=50, max_steps=50)
    
    # 打印最终统计信息
    print("\n" + "="*60)
    print("GRPO 训练完成")
    print("="*60)
    print(f"最后10次迭代的平均奖励: {np.mean(stats['mean_reward'][-10:]):.4f}")
    print(f"最后100次更新的平均策略损失: {np.mean(stats['policy_loss'][-100:]):.4f}")
    print(f"最后100次更新的平均奖励模型损失: {np.mean(stats['reward_loss'][-100:]):.4f}")
    print(f"最后100次更新的平均KL散度: {np.mean(stats['kl_divergence'][-100:]):.4f}")
