"""
DPO (Direct Preference Optimization) 算法实现
这是一个用于对齐语言模型的算法，直接优化偏好而不需要奖励函数
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, List
import sys
sys.path.insert(0, '/Users/tangzixia/Documents/Code/RLHF')

from common.utils import (
    SimplePolicy, SimpleEnv,
    convert_to_tensor, set_seed,
    print_algo_info
)


class DPOTrainer:
    """
    DPO (Direct Preference Optimization) 训练器
    
    DPO是一个直接从偏好数据学习的方法，核心思想：
    1. 不需要显式的奖励函数
    2. 直接学习人类偏好
    3. 使用Bradley-Terry模型建模偏好
    4. 通过偏好数据优化策略
    
    关键公式:
    - Bradley-Terry模型: P(y_w > y_l | x) = 1 / (1 + exp(β(r(x,y_l) - r(x,y_w))))
    - DPO损失: L_DPO = -log σ(β * (log π(y_w|x) - log π(y_l|x)))
    
    其中:
    - y_w: 偏好的输出
    - y_l: 非偏好的输出
    - π: 被优化的策略
    - β: 温度参数
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 5e-4,
        beta: float = 0.5,
        device: str = 'cpu'
    ):
        """
        初始化DPO训练器
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            learning_rate: 学习率
            beta: DPO温度参数，控制对偏好的敏感性
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.beta = beta
        self.device = device
        
        # 初始化被优化的策略
        self.policy = SimplePolicy(state_dim, action_dim).to(device)
        # 初始化参考策略（保持不变，用于KL散度约束）
        self.reference_policy = SimplePolicy(state_dim, action_dim).to(device)
        # 复制初始权重到参考策略
        self.reference_policy.load_state_dict(self.policy.state_dict())
        self.reference_policy.eval()  # 冻结参考策略
        
        # 冻结参考策略的梯度
        for param in self.reference_policy.parameters():
            param.requires_grad = False
        
        # 优化器
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        
        # 记录训练统计
        self.training_stats = {
            'dpo_loss': [],
            'log_ratio': [],
            'accuracy': []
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
        # 收集选中动作的概率
        log_probs = torch.log(probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1) + 1e-8)
        return log_probs
    
    def compute_dpo_loss(
        self,
        states: torch.Tensor,
        preferred_actions: torch.Tensor,
        dispreferred_actions: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        """
        计算DPO损失
        
        DPO损失是二元分类损失，用于判断被优化策略下
        偏好的输出比非偏好的输出更好的概率
        
        L_DPO = -log σ(β * (log π(y_w|x) - log π(y_l|x) 
                - log π_ref(y_w|x) + log π_ref(y_l|x)))
        
        Args:
            states: 状态张量
            preferred_actions: 偏好动作
            dispreferred_actions: 非偏好动作
            
        Returns:
            (DPO损失, 准确率)
        """
        # 计算被优化策略的对数概率
        with torch.enable_grad():
            preferred_log_probs = self.compute_log_probs(
                states, preferred_actions, self.policy
            )
            dispreferred_log_probs = self.compute_log_probs(
                states, dispreferred_actions, self.policy
            )
        
        # 计算参考策略的对数概率（不求梯度）
        with torch.no_grad():
            ref_preferred_log_probs = self.compute_log_probs(
                states, preferred_actions, self.reference_policy
            )
            ref_dispreferred_log_probs = self.compute_log_probs(
                states, dispreferred_actions, self.reference_policy
            )
        
        # 计算策略比率的差异
        # log(π(y_w)/π(y_l)) - log(π_ref(y_w)/π_ref(y_l))
        policy_log_ratio = preferred_log_probs - dispreferred_log_probs
        ref_log_ratio = ref_preferred_log_probs - ref_dispreferred_log_probs
        
        # DPO损失的logit
        dpo_logits = self.beta * (policy_log_ratio - ref_log_ratio)
        
        # 二元交叉熵损失（目标是偏好动作的概率为1）
        loss = -torch.log(torch.sigmoid(dpo_logits) + 1e-8).mean()
        
        # 计算准确率（预测正确的样本比例）
        predictions = (dpo_logits > 0).float()
        accuracy = predictions.mean().item()
        
        return loss, accuracy
    
    def update_from_preferences(
        self,
        states: np.ndarray,
        preferred_actions: np.ndarray,
        dispreferred_actions: np.ndarray
    ):
        """
        从偏好数据更新策略
        
        Args:
            states: 状态数组，形状 (batch_size, state_dim)
            preferred_actions: 偏好动作数组
            dispreferred_actions: 非偏好动作数组
        """
        # 转换为张量
        states_tensor = convert_to_tensor(states, device=self.device)
        preferred_actions_tensor = convert_to_tensor(
            preferred_actions, device=self.device, dtype=torch.long
        )
        dispreferred_actions_tensor = convert_to_tensor(
            dispreferred_actions, device=self.device, dtype=torch.long
        )
        
        # 计算DPO损失
        loss, accuracy = self.compute_dpo_loss(
            states_tensor,
            preferred_actions_tensor,
            dispreferred_actions_tensor
        )
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
        self.optimizer.step()
        
        # 记录统计信息
        self.training_stats['dpo_loss'].append(loss.item())
        self.training_stats['accuracy'].append(accuracy)
    
    def train_from_preference_dataset(
        self,
        preference_data: List[Dict],
        num_epochs: int = 10,
        batch_size: int = 32
    ):
        """
        从偏好数据集训练
        
        Args:
            preference_data: 偏好数据列表，每个元素包含:
                - 'state': 状态
                - 'preferred_action': 偏好动作
                - 'dispreferred_action': 非偏好动作
            num_epochs: 训练epoch数
            batch_size: 小批量大小
        """
        print_algo_info(
            "DPO (Direct Preference Optimization)",
            "直接从人类偏好数据优化策略，" +
            "无需显式的奖励函数。\n" +
            f"配置: beta={self.beta}, learning_rate={self.learning_rate}"
        )
        
        num_samples = len(preference_data)
        
        for epoch in range(num_epochs):
            # 随机打乱数据
            indices = np.random.permutation(num_samples)
            epoch_loss = 0
            epoch_accuracy = 0
            num_batches = 0
            
            for i in range(0, num_samples, batch_size):
                batch_indices = indices[i:i + batch_size]
                
                # 收集小批量数据
                batch_states = []
                batch_preferred = []
                batch_dispreferred = []
                
                for idx in batch_indices:
                    data = preference_data[idx]
                    batch_states.append(data['state'])
                    batch_preferred.append(data['preferred_action'])
                    batch_dispreferred.append(data['dispreferred_action'])
                
                # 转换为数组
                batch_states = np.array(batch_states)
                batch_preferred = np.array(batch_preferred)
                batch_dispreferred = np.array(batch_dispreferred)
                
                # 更新
                self.update_from_preferences(
                    batch_states,
                    batch_preferred,
                    batch_dispreferred
                )
                
                epoch_loss += self.training_stats['dpo_loss'][-1]
                epoch_accuracy += self.training_stats['accuracy'][-1]
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            avg_accuracy = epoch_accuracy / num_batches
            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"损失: {avg_loss:.4f} | "
                  f"准确率: {avg_accuracy:.4f}")
        
        return self.training_stats


def generate_preference_data(
    env: SimpleEnv,
    num_samples: int = 100
) -> List[Dict]:
    """
    生成偏好数据
    
    通过在环境中采样两个动作，比较它们的奖励，
    将高奖励的动作作为偏好动作
    
    Args:
        env: 环境
        num_samples: 样本数量
        
    Returns:
        偏好数据列表
    """
    preference_data = []
    
    for _ in range(num_samples):
        state = env.reset()
        # 保存初始状态，确保两个动作在相同的状态下评估
        initial_state = state.copy()
        
        # 采样两个不同的动作
        action1 = env.action_space.sample()
        action2 = env.action_space.sample()
        
        # 在相同状态下评估动作1
        env.state = initial_state.copy()
        env.step_count = 0
        _, reward1, _, _ = env.step(action1)
        
        # 在相同状态下评估动作2
        env.state = initial_state.copy()
        env.step_count = 0
        _, reward2, _, _ = env.step(action2)
        
        # 确定偏好关系（确保action1 != action2）
        if action1 == action2:
            action2 = 1 - action1  # 如果相同，切换到另一个动作
        
        # 基于奖励确定偏好
        if reward1 > reward2:
            preferred_action = action1
            dispreferred_action = action2
        elif reward2 > reward1:
            preferred_action = action2
            dispreferred_action = action1
        else:
            # 奖励相等时，随机选择
            if np.random.rand() > 0.5:
                preferred_action = action1
                dispreferred_action = action2
            else:
                preferred_action = action2
                dispreferred_action = action1
        
        preference_data.append({
            'state': initial_state,
            'preferred_action': int(preferred_action),
            'dispreferred_action': int(dispreferred_action)
        })
    
    return preference_data


if __name__ == "__main__":
    # 设置随机种子
    set_seed(42)
    
    # 创建环境
    env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)
    
    # 生成偏好数据
    print("生成偏好数据...")
    preference_data = generate_preference_data(env, num_samples=200)
    print(f"生成了{len(preference_data)}个偏好样本")
    
    # 创建DPO训练器
    trainer = DPOTrainer(
        state_dim=4,
        action_dim=2,
        learning_rate=5e-4,
        beta=0.5
    )
    
    # 训练
    stats = trainer.train_from_preference_dataset(
        preference_data,
        num_epochs=20,
        batch_size=32
    )
    
    # 打印最终统计信息
    print("\n" + "="*60)
    print("DPO 训练完成")
    print("="*60)
    print(f"最后10个batch的平均损失: {np.mean(stats['dpo_loss'][-10:]):.4f}")
    print(f"最后10个batch的平均准确率: {np.mean(stats['accuracy'][-10:]):.4f}")
