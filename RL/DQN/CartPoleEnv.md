# [Cart Pole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)

![cart pole](./cart_pole.gif)

**CartPole（小车倒立摆）** 是 Gymnasium 中 [Classic Control](https://gymnasium.farama.org/environments/classic_control/) 系列最具代表性的连续状态控制环境。它的核心任务是：**通过向左或向右推动一辆小车，让铰接在小车上的杆子尽可能长时间保持直立不倒。**

如果说 Frozen Lake 是离散网格与表格型强化学习的“入门课”，那 CartPole 就是连续观测空间、密集奖励与函数逼近（如 DQN、PPO、A2C）的经典试金石。

---

## 1. 空间与状态设计

* **动作空间（Action Space）**：`Discrete(2)`，只有 2 个离散动作：
* `0`：向左施加恒定推力
* `1`：向右施加恒定推力

* **观测空间（Observation Space）**：`Box(4,)`，返回长度为 4 的连续浮点数向量（按顺序）：
1. **小车位置**（Cart Position）：默认失败阈值 `±2.4`
2. **小车速度**（Cart Velocity）：无硬性上下界
3. **杆子角度**（Pole Angle）：相对于竖直向上的弧度偏差，默认失败阈值 `±12°`（约 `±0.2095 rad`）
4. **杆子角速度**（Pole Angular Velocity）：无硬性上下界



> 与 Frozen Lake 最大的不同在于：**状态是连续的**，不能直接开一张 `状态 × 动作` 的 Q-table，必须借助神经网络、线性逼近或状态离散化（分桶）。

---

## 2. 动力学与初始状态

* 环境使用半隐式欧拉法（semi-implicit Euler）按固定时间步长（默认 `tau = 0.02` 秒，即 50 Hz）推进刚体物理仿真，模拟重力、小车质量、杆子质量与半长等参数。
* 每次 `reset()` 后，这 4 个状态量会在一个较小的对称区间内随机初始化（默认约 `[-0.05, 0.05]`），避免智能体死记硬背单一条轨迹。

---

## 3. 奖励与回合结束条件

* **奖励机制（Rewards）**：
* 每存活 1 步获得 **`+1`** 奖励（即使在终止的那一步也计入）。
* 属于典型的**密集生存奖励**，信号比 Frozen Lake 清晰得多，但因为没有“提前结束惩罚”，需要配合折扣因子 $\gamma$ 让智能体关心长期存活。

* **回合结束（Episode End）**：
* **终止（Termination）**：小车超出轨道边界（`|x| > 2.4`）或杆子倾角超限（`|\theta| > 12°`）。
* **截断（Truncation）**：达到最大步数限制。`CartPole-v1` 默认为 **500** 步（早期 `v0` 为 200 步），拿到 500 分通常视为已掌握稳定控制。


---

## 4. 快速上手与常见变体

```python
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset(seed=42)

for _ in range(500):
    action = env.action_space.sample()  # 随机策略示例
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()

```

* **常见坑点**：
* **动作抖动 / 震荡**：离散推力在接近平衡点时容易来回拉扯，训练后期常能看到小车在中心附近高频微调。
* **回报爆炸/过拟合初始区间**：若训练步数过长或目标网络更新不稳，DQN 有时会出现“学会了但突然崩盘”的退化现象。
* **部分可观测扩展**：如果把速度、角速度遮挡掉，就会从 MDP 变成 POMDP，对记忆结构提出更高要求。

---

## 5. 为什么它适合作为算法基准？

1. **反馈极快**：单回合最多 500 步，CPU 上通常几十秒到几分钟就能看到明显的曲线抬升。
2. **调参敏感度适中**：非常适合验证经验回放、目标网络、优势估计（GAE）、熵正则等组件是否写对。
3. **物理直觉强**：失败原因（出界还是倒杆）一眼就能看懂，方便做误差分析。
