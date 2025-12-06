     # RLHF 算法快速参考指南

## 🚀 30秒快速开始

```bash
# 进入项目目录
cd /Users/tangzixia/Documents/Code/RLHF

# 运行综合测试（验证所有算法）
python test_all_algorithms.py

# 预期输出：
# ✓ PPO: PASSED
# ✓ DPO: PASSED  
# ✓ GRPO: PASSED
```

---

## 📚 三大算法对比

### PPO vs DPO vs GRPO

| 特性 | PPO | DPO | GRPO |
|------|-----|-----|------|
| **核心思想** | 剪裁替代目标 | 偏好学习 | 奖励指导 |
| **需要奖励函数** | 否 | 否 | 是 |
| **优化目标** | 最大化奖励 | 最大化偏好似然 | 多目标平衡 |
| **参考策略** | 否 | 是 | 是 |
| **数据需求** | 轨迹 | 成对偏好 | 轨迹 |
| **适用场景** | 通用RL | 语言模型对齐 | 复杂任务 |
| **计算复杂度** | 中 | 低 | 高 |
| **稳定性** | 高 | 中 | 高 |

---

## 🎯 选择哪个算法？

### 使用 PPO 如果你...
- 需要一个稳定可靠的算法
- 有明确的奖励函数
- 优先考虑通用性
- 需要处理连续控制

### 使用 DPO 如果你...
- 有成对的人类偏好数据
- 想要避免显式奖励函数
- 在优化语言模型
- 优先考虑简洁性

### 使用 GRPO 如果你...
- 需要显式的奖励函数
- 有多个优化目标
- 需要精细的控制
- 追求最高的性能

---

## 💻 代码片段

### 运行 PPO

```python
from common.utils import SimpleEnv, set_seed
from PPO.ppo import PPOAgent

set_seed(42)
env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)

agent = PPOAgent(
    state_dim=4,
    action_dim=2,
    learning_rate=3e-4,
    clip_ratio=0.2
)

# 训练 50 次迭代
stats = agent.train(env, num_iterations=50, max_steps=50)

# 查看结果
print(f"平均奖励: {stats['mean_reward'][-1]:.4f}")
```

### 运行 DPO

```python
from common.utils import SimpleEnv, set_seed
from DPO.dpo import DPOTrainer, generate_preference_data

set_seed(42)
env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)

# 生成偏好数据
preference_data = generate_preference_data(env, num_samples=100)

trainer = DPOTrainer(
    state_dim=4,
    action_dim=2,
    beta=0.5
)

# 训练 10 个 epoch
stats = trainer.train_from_preference_dataset(
    preference_data,
    num_epochs=10,
    batch_size=32
)

# 查看结果
print(f"最终准确率: {stats['accuracy'][-1]:.4f}")
```

### 运行 GRPO

```python
from common.utils import SimpleEnv, set_seed
from GRPO.grpo import GRPOAgent

set_seed(42)
env = SimpleEnv(state_dim=4, action_dim=2, max_steps=50)

agent = GRPOAgent(
    state_dim=4,
    action_dim=2,
    learning_rate=3e-4,
    reward_scale=1.0,
    kl_coef=0.1
)

# 训练 50 次迭代
stats = agent.train(env, num_iterations=50, max_steps=50)

# 查看结果
print(f"平均奖励: {stats['mean_reward'][-1]:.4f}")
print(f"KL散度: {stats['kl_divergence'][-1]:.4f}")
```

---

## 🔧 超参数调整指南

### PPO 超参数

```python
PPOAgent(
    learning_rate=3e-4,    # 学习率：更小→更稳定，更大→更快
    clip_ratio=0.2,        # 剪裁比率：0.1-0.3，越小越保守
    num_epochs=4,          # 每个轨迹的epoch数：更多→更新更深
    entropy_coef=0.01,     # 熵系数：越大越鼓励探索
    value_coef=0.5         # 价值损失系数：平衡策略和价值
)
```

### DPO 超参数

```python
DPOTrainer(
    learning_rate=5e-4,    # 学习率：语言模型通常5e-4
    beta=0.5               # 温度参数：越大越敏感偏好
)
```

### GRPO 超参数

```python
GRPOAgent(
    learning_rate=3e-4,    # 学习率
    reward_scale=1.0,      # 奖励缩放：平衡奖励和优势
    kl_coef=0.1,           # KL系数：越大越接近参考
    entropy_coef=0.01      # 熵系数：鼓励探索
)
```

---

## 📊 监控训练指标

### PPO 关键指标

```python
stats = agent.train(env, num_iterations=50)

# 监控的关键指标
print("PPO 训练统计:")
print(f"  平均奖励: {stats['mean_reward'][-10:].mean():.4f}")
print(f"  策略损失: {stats['policy_loss'][-20:].mean():.6f}")
print(f"  价值损失: {stats['value_loss'][-20:].mean():.6f}")
print(f"  策略熵: {stats['entropy'][-20:].mean():.4f}")
```

### DPO 关键指标

```python
stats = trainer.train_from_preference_dataset(preference_data, num_epochs=10)

# 监控的关键指标
print("DPO 训练统计:")
print(f"  DPO 损失: {stats['dpo_loss'][-10:].mean():.6f}")
print(f"  准确率: {stats['accuracy'][-10:].mean():.4f}")
```

### GRPO 关键指标

```python
stats = agent.train(env, num_iterations=50)

# 监控的关键指标
print("GRPO 训练统计:")
print(f"  平均奖励: {stats['mean_reward'][-10:].mean():.4f}")
print(f"  策略损失: {stats['policy_loss'][-20:].mean():.6f}")
print(f"  奖励损失: {stats['reward_loss'][-20:].mean():.6f}")
print(f"  KL 散度: {stats['kl_divergence'][-20:].mean():.4f}")
```

---

## 🐛 常见问题排查

### 问题：损失不下降

**原因：** 学习率太小，模型容量不足
```python
# 解决方案：增加学习率
agent = PPOAgent(learning_rate=1e-3)  # 增加到 1e-3

# 或增加模型容量
# 修改 SimplePolicy 中的 hidden_dim
```

### 问题：训练不稳定

**原因：** 步长过大，学习率太高
```python
# 解决方案：减小学习率或剪裁比率
agent = PPOAgent(
    learning_rate=1e-4,   # 降低
    clip_ratio=0.1        # 更保守
)
```

### 问题：内存不足

**原因：** 批量大小过大
```python
# 解决方案：减小批量大小
agent = PPOAgent(batch_size=16)  # 从 32 降到 16
```

### 问题：GPU 未被使用

**原因：** 设备设置问题
```python
# 解决方案：检查 PyTorch 安装
import torch
print(torch.cuda.is_available())  # 应该返回 True

# 如果返回 False，重新安装 torch with cuda
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 📈 性能基准

基于综合测试的基准性能：

| 算法 | 平均奖励 | 损失 | 准确率/KL | 训练时间 |
|-----|---------|------|----------|--------|
| PPO | 0.572 | -0.012 | 0.685 | ~10s |
| DPO | N/A | 0.657 | 0.719 | ~5s |
| GRPO | 0.580 | 0.336 | 0.020 | ~12s |

*注：基于 20-50 次迭代，MacBook Pro M1，使用 CPU*

---

## 📖 进阶主题

### 1. 自定义环境

```python
import gym
from gym import spaces

class MyEnv(gym.Env):
    def __init__(self):
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=-1, high=1, shape=(8,))
    
    def reset(self):
        return self.observation_space.sample()
    
    def step(self, action):
        state = self.observation_space.sample()
        reward = np.random.rand()
        done = False
        return state, reward, done, {}

# 使用自定义环境
env = MyEnv()
agent = PPOAgent(state_dim=8, action_dim=4)
agent.train(env, num_iterations=100)
```

### 2. 自定义神经网络

```python
import torch.nn as nn
from common.utils import SimplePolicy

class CustomPolicy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    
    def forward(self, state):
        return self.network(state)

# 使用自定义网络
agent = PPOAgent(state_dim=4, action_dim=2)
agent.policy = CustomPolicy(4, 2)
```

### 3. 保存和加载模型

```python
import torch

# 保存模型
torch.save(agent.policy.state_dict(), 'ppo_policy.pt')
torch.save(agent.value_net.state_dict(), 'ppo_value.pt')

# 加载模型
agent.policy.load_state_dict(torch.load('ppo_policy.pt'))
agent.value_net.load_state_dict(torch.load('ppo_value.pt'))

# 评估模式
agent.policy.eval()
with torch.no_grad():
    action = agent.policy(state_tensor)
```

---

## 🔗 相关资源

### 学术论文
- PPO: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- DPO: [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- GRPO: 多目标强化学习综合

### 实现参考
- OpenAI Baselines: https://github.com/openai/baselines
- CleanRL: https://github.com/vwxyzjn/cleanrl
- Hugging Face TRL: https://github.com/huggingface/trl

### 教学资源
- UC Berkeley RL Course
- Stanford CS234
- Deep RL Bootcamp

---

## 💡 最佳实践

### 1. 调试建议
- ✓ 从小规模问题开始
- ✓ 逐步增加复杂度
- ✓ 定期检查梯度
- ✓ 监控所有损失函数

### 2. 性能优化
- ✓ 使用批量归一化
- ✓ 调整学习率计划
- ✓ 实现经验回放
- ✓ 并行化数据收集

### 3. 稳定性
- ✓ 使用梯度裁剪
- ✓ 添加值函数裁剪
- ✓ 使用 layer normalization
- ✓ 检查数值稳定性

---

## ✅ 最终检查表

在部署前检查：

- [ ] 所有超参数已调整
- [ ] 训练曲线合理
- [ ] 损失函数正在下降
- [ ] 模型不过拟合
- [ ] 梯度正常
- [ ] 内存使用合理
- [ ] 训练时间可接受

---

**快速参考版本:** v1.0  
**最后更新:** 2025年12月6日
