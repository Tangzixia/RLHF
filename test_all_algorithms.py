"""
综合测试脚本 - 验证所有强化学习算法的实现
"""

import sys
sys.path.insert(0, '/Users/tangzixia/Documents/Code/RLHF')

import numpy as np
import torch
from common.utils import SimpleEnv, set_seed

# 导入所有算法
from PPO.ppo import PPOAgent
from DPO.dpo import DPOTrainer, generate_preference_data
from GRPO.grpo import GRPOAgent


def test_ppo():
    """测试PPO算法"""
    print("\n" + "="*70)
    print("测试 PPO (Proximal Policy Optimization)")
    print("="*70)
    
    set_seed(42)
    env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)
    
    agent = PPOAgent(
        state_dim=4,
        action_dim=2,
        learning_rate=3e-4,
        clip_ratio=0.2,
        num_epochs=4,
        batch_size=32
    )
    
    # 训练
    print("开始训练 (20 iterations)...")
    stats = agent.train(env, num_iterations=20, max_steps=50)
    
    # 验证结果
    print("\n✓ PPO 验证结果:")
    print(f"  - 策略损失数据点数: {len(stats['policy_loss'])}")
    print(f"  - 价值损失数据点数: {len(stats['value_loss'])}")
    print(f"  - 最后5次迭代的平均奖励: {np.mean(stats['mean_reward'][-5:]):.4f}")
    print(f"  - 最后20个更新的平均策略损失: {np.mean(stats['policy_loss'][-20:]):.6f}")
    print(f"  - 最后20个更新的平均价值损失: {np.mean(stats['value_loss'][-20:]):.6f}")
    print(f"  - 平均熵(探索指标): {np.mean(stats['entropy'][-20:]):.4f}")
    
    # 检查关键指标
    checks = [
        (len(stats['policy_loss']) > 0, "策略损失收集成功"),
        (len(stats['mean_reward']) == 20, "奖励数据完整"),
        (np.mean(stats['entropy'][-10:]) > 0, "熵值有效"),
    ]
    
    for check, desc in checks:
        print(f"  {'✓' if check else '✗'} {desc}")
    
    return all(check for check, _ in checks)


def test_dpo():
    """测试DPO算法"""
    print("\n" + "="*70)
    print("测试 DPO (Direct Preference Optimization)")
    print("="*70)
    
    set_seed(42)
    env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)
    
    # 生成偏好数据
    print("生成偏好数据...")
    preference_data = generate_preference_data(env, num_samples=100)
    print(f"生成了 {len(preference_data)} 个样本")
    
    trainer = DPOTrainer(
        state_dim=4,
        action_dim=2,
        learning_rate=5e-4,
        beta=0.5
    )
    
    # 训练
    print("开始训练 (10 epochs)...")
    stats = trainer.train_from_preference_dataset(
        preference_data,
        num_epochs=10,
        batch_size=32
    )
    
    # 验证结果
    print("\n✓ DPO 验证结果:")
    print(f"  - DPO损失数据点数: {len(stats['dpo_loss'])}")
    print(f"  - 准确率数据点数: {len(stats['accuracy'])}")
    print(f"  - 最后10个batch的平均损失: {np.mean(stats['dpo_loss'][-10:]):.6f}")
    print(f"  - 最后10个batch的平均准确率: {np.mean(stats['accuracy'][-10:]):.4f}")
    
    # 检查关键指标
    # DPO的损失应该下降，准确率表示偏好预测的正确性
    initial_loss = np.mean(stats['dpo_loss'][:10]) if len(stats['dpo_loss']) >= 10 else stats['dpo_loss'][0]
    final_loss = np.mean(stats['dpo_loss'][-10:])
    loss_decreased = final_loss < initial_loss
    
    checks = [
        (len(stats['dpo_loss']) > 0, "DPO损失收集成功"),
        (len(stats['accuracy']) > 0, "准确率收集成功"),
        (loss_decreased, "DPO损失下降"),
    ]
    
    for check, desc in checks:
        print(f"  {'✓' if check else '✗'} {desc}")
    
    return all(check for check, _ in checks)


def test_grpo():
    """测试GRPO算法"""
    print("\n" + "="*70)
    print("测试 GRPO (Generative Reward-guided Policy Optimization)")
    print("="*70)
    
    set_seed(42)
    env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)
    
    agent = GRPOAgent(
        state_dim=4,
        action_dim=2,
        learning_rate=3e-4,
        reward_scale=1.0,
        kl_coef=0.1,
        batch_size=32
    )
    
    # 训练
    print("开始训练 (20 iterations)...")
    stats = agent.train(env, num_iterations=20, max_steps=50)
    
    # 验证结果
    print("\n✓ GRPO 验证结果:")
    print(f"  - 策略损失数据点数: {len(stats['policy_loss'])}")
    print(f"  - 奖励损失数据点数: {len(stats['reward_loss'])}")
    print(f"  - 最后5次迭代的平均奖励: {np.mean(stats['mean_reward'][-5:]):.4f}")
    print(f"  - 最后20个更新的平均策略损失: {np.mean(stats['policy_loss'][-20:]):.6f}")
    print(f"  - 最后20个更新的平均奖励模型损失: {np.mean(stats['reward_loss'][-20:]):.6f}")
    print(f"  - 最后20个更新的平均KL散度: {np.mean(stats['kl_divergence'][-20:]):.4f}")
    
    # 检查关键指标
    checks = [
        (len(stats['policy_loss']) > 0, "策略损失收集成功"),
        (len(stats['reward_loss']) > 0, "奖励损失收集成功"),
        (np.mean(stats['kl_divergence'][-10:]) < 2.0, "KL约束有效"),
        (len(stats['mean_reward']) == 20, "奖励数据完整"),
    ]
    
    for check, desc in checks:
        print(f"  {'✓' if check else '✗'} {desc}")
    
    return all(check for check, _ in checks)


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("RLHF 强化学习算法综合测试")
    print("="*70)
    print("测试环境: 状态维度=4, 动作维度=2")
    print("="*70)
    
    results = {
        'PPO': test_ppo(),
        'DPO': test_dpo(),
        'GRPO': test_grpo()
    }
    
    # 打印最终总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    for algo_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{algo_name}: {status}")
    
    all_passed = all(results.values())
    print("\n" + "="*70)
    if all_passed:
        print("✓ 所有算法验证通过！")
        print("="*70)
        print("\n成功实现的算法:")
        print("  1. PPO - 通过剪裁替代目标实现稳定的策略优化")
        print("  2. DPO - 直接从偏好数据优化策略")
        print("  3. GRPO - 结合显式奖励函数的策略优化")
        return 0
    else:
        print("✗ 某些算法验证失败！")
        print("="*70)
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
