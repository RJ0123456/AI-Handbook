# SARSA and Q-Learning

SARSA 和 Q-Learning 是强化学习中两个非常重要的 **Temporal Difference（TD，时序差分）控制算法**。它们是从传统强化学习过渡到深度强化学习（DQN）的关键。

如果已经理解了贝尔曼方程、MC 和 TD 算法，那么学习 SARSA 和 Q-Learning 会比较容易，因为它们本质上都是在利用采样数据，逐步逼近贝尔曼方程的解。

下面我们从数学原理、公式推导、具体计算、算法实现以及对比实验几个方面来理解。

## 一、SARSA 和 Q-Learning 在强化学习中的位置

首先回顾一下之前学习的算法之间的关系。

| 算法 | 更新对象 | 更新依据 | 是否需要环境模型 |
|---|---|---|---|
| 动态规划 DP | V(s)、Q(s,a) | 所有可能的状态转移 | 需要 |
| Monte Carlo | V(s)、Q(s,a) | 完整轨迹的实际回报 | 不需要 |
| TD(0) | V(s) | 即时奖励 + 下一状态价值 | 不需要 |
| SARSA | Q(s,a) | 即时奖励 + 下一实际动作价值 | 不需要 |
| Q-Learning | Q(s,a) | 即时奖励 + 下一最优动作价值 | 不需要 |
| DQN | Q(s,a) | Q-Learning + 神经网络 | 不需要 |

之前学习的 TD(0) 更新公式为：

\[
V(S_t)\leftarrow V(S_t)+
\alpha\left[
R_{t+1}+\gamma V(S_{t+1})-V(S_t)
\right]
\]

但是，知道一个状态的价值，并不意味着我们直接知道在该状态应该执行哪个动作。

如果不知道环境的状态转移概率，仅仅拥有 \(V(s)\)，通常不足以直接完成动作选择。

因此，我们需要学习动作价值函数：

\[
Q(s,a)
\]

它表示：

**在状态 \(s\) 下执行动作 \(a\)，之后按照某个策略继续行动，所能获得的期望累计折扣奖励。**

SARSA 和 Q-Learning 都是在解决如何学习这个 \(Q(s,a)\) 的问题。

---

## 二、SARSA 和 Q-Learning 的核心区别

先看两个算法的更新公式。

### SARSA

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha\left[
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
-Q(S_t,A_t)
\right]
}
\]

### Q-Learning

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha\left[
R_{t+1}+\gamma\max_a Q(S_{t+1},a)
-Q(S_t,A_t)
\right]
}
\]

两个公式几乎完全相同，唯一的区别在于：

| | SARSA | Q-Learning |
|---|---|---|
| 下一步价值 | \(Q(S_{t+1},A_{t+1})\) | \(\max_a Q(S_{t+1},a)\) |
| 考虑的动作 | 下一步实际选择的动作 | 下一步价值最大的动作 |
| 学习方式 | On-policy | Off-policy |
| 对探索行为的考虑 | 直接纳入更新目标 | 不直接纳入更新目标 |
| 理论学习目标 | 当前策略的价值，并逐步改进策略 | 最优动作价值函数 |

这个看似微小的区别，实际上代表了两种不同的学习思想。

---

## 三、SARSA 算法

### 3.1 为什么叫 SARSA？

SARSA 这个名字来自算法更新所需要的五个变量：

\[
\underbrace{S_t}_{S}
\quad
\underbrace{A_t}_{A}
\quad
\underbrace{R_{t+1}}_{R}
\quad
\underbrace{S_{t+1}}_{S}
\quad
\underbrace{A_{t+1}}_{A}
\]

即：

**State → Action → Reward → State → Action**

假设智能体正在一个环境中行动：

```text
当前状态 Sₜ
     │
     │ 执行动作 Aₜ
     ▼
获得奖励 Rₜ₊₁
     │
     ▼
下一状态 Sₜ₊₁
     │
     │ 根据当前策略选择动作
     ▼
下一动作 Aₜ₊₁
     │
     ▼
更新 Q(Sₜ, Aₜ)
```

注意，在更新当前的 Q 值之前，SARSA 就已经选择了下一步将要执行的动作。

### 3.2 从贝尔曼方程推导 SARSA

这是理解 SARSA 最重要的部分。

#### 第一步：动作价值函数的定义

给定策略 \(\pi\)：

\[
Q^\pi(s,a)=
\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
\]

其中累计折扣奖励为：

\[
G_t=R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\]

可以将它拆分成：

\[
G_t=R_{t+1}+\gamma G_{t+1}
\]

代入动作价值函数：

\[
Q^\pi(s,a)=
\mathbb E_\pi[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s,A_t=a
]
\]

#### 第二步：利用下一状态的动作价值

因为：

\[
Q^\pi(S_{t+1},A_{t+1})
=
\mathbb E_\pi[G_{t+1}\mid S_{t+1},A_{t+1}]
\]

所以：

\[
\boxed{
Q^\pi(s,a)=
\mathbb E_\pi[
R_{t+1}+
\gamma Q^\pi(S_{t+1},A_{t+1})
\mid S_t=s,A_t=a
]
}
\]

这就是动作价值函数的贝尔曼期望方程。

如果完整展开：

\[
Q^\pi(s,a)=
\sum_{s',r}p(s',r\mid s,a)
\left[
r+\gamma
\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')
\right]
\]

但是在实际强化学习中，我们通常不知道：

\[
p(s',r\mid s,a)
\]

也就是不知道环境的状态转移概率。
怎么办？

#### 第三步：使用实际采样代替数学期望

智能体执行一次动作，就可以获得一个样本：

\[
(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})
\]

于是，我们用：

\[
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
\]

作为贝尔曼方程右侧期望值的一次采样估计。

这个值被称为 **TD Target（TD目标）**：

\[
Y_t=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
\]

#### 第四步：计算预测误差

当前预测值：

\[
Q(S_t,A_t)
\]

新的目标值：

\[
Y_t
\]

两者之间的差：

\[
\delta_t=Y_t-Q(S_t,A_t)
\]

即：

\[
\delta_t=
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
-Q(S_t,A_t)
\]

这就是 **TD Error（时序差分误差）**。

#### 第五步：增量更新

不直接使用新的目标值替换旧值，而是按照学习率逐渐修正：

\[
Q_{\text{new}}=Q_{\text{old}}+\alpha\delta_t
\]

最终得到：

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha[
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
-Q(S_t,A_t)]
}
\]

这就是 SARSA 更新公式的完整推导。

可以看到，它本质上就是：

**贝尔曼期望方程 + 随机采样 + 增量更新。**

---

## 四、Q-Learning 算法

### 4.1 Q-Learning 的学习目标

SARSA 主要基于当前执行策略进行学习。

而 Q-Learning 希望直接学习最优动作价值函数：

\[
Q^*(s,a)=\max_\pi Q^\pi(s,a)
\]

也就是说，在当前状态执行动作 \(a\) 之后，假设未来都采用最优策略，能够获得多少期望累计奖励。

一旦获得了 \(Q^*\)，就可以直接得到最优策略：

\[
\boxed{
\pi^*(s)=\arg\max_a Q^*(s,a)
}
\]

这也是为什么 Q-Learning 不需要提前知道环境模型，就可以学习最优策略。

### 4.2 从贝尔曼最优方程推导 Q-Learning

最优动作价值函数满足贝尔曼最优方程：

\[
Q^*(s,a)=
\mathbb E\left[
R_{t+1}+
\gamma\max_{a'}Q^*(S_{t+1},a')
\mid S_t=s,A_t=a
\right]
\]

完整展开为：

\[
Q^*(s,a)=
\sum_{s',r}p(s',r\mid s,a)
\left[
r+\gamma\max_{a'}Q^*(s',a')
\right]
\]

同样，我们不知道环境的转移概率。

因此使用一次实际交互产生的样本来估计右侧的期望。

得到 TD Target：

\[
Y_t=R_{t+1}+
\gamma\max_{a'}Q(S_{t+1},a')
\]

TD Error：

\[
\delta_t=
R_{t+1}+
\gamma\max_{a'}Q(S_{t+1},a')
-Q(S_t,A_t)
\]

再进行增量更新：

\[
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha\delta_t
\]

最终得到：

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha[
R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')
-Q(S_t,A_t)]
}
\]

因此，Q-Learning 的本质是：

**贝尔曼最优方程 + 随机采样 + 增量更新。**

这也解释了 SARSA 和 Q-Learning 在数学上的根本区别。

---

## 五、通过具体数值理解两个算法

假设智能体正在学习一个游戏。

当前状态为 \(S_1\)，执行向右移动的动作，到达状态 \(S_2\)。

```text
S₁ ────向右，奖励 +1────> S₂
                          │
                          ├── 向上：Q = 10
                          ├── 向下：Q = 2
                          ├── 向左：Q = 4
                          └── 向右：Q = 6
```

当前参数：

| 参数 | 数值 |
|---|---:|
| 当前 \(Q(S_1,\text{右})\) | 5 |
| 即时奖励 \(R\) | 1 |
| 学习率 \(\alpha\) | 0.1 |
| 折扣因子 \(\gamma\) | 0.9 |
| 探索率 \(\varepsilon\) | 0.1 |

假设由于 ε-greedy 的随机探索，智能体在 \(S_2\) 选择了向下移动。

虽然向下不是最优动作，但它是实际选择的动作。

### 5.1 SARSA 的计算过程

SARSA 使用实际选择的动作：

\[
Q(S_2,\text{下})=2
\]

TD Target：

\[
Y=1+0.9\times2=2.8
\]

TD Error：

\[
\delta=2.8-5=-2.2
\]

更新：

\[
Q(S_1,\text{右})=5+0.1\times(-2.2)
\]

\[
\boxed{Q_{\text{new}}=4.78}
\]

### 5.2 Q-Learning 的计算过程

Q-Learning 不关心下一步实际选择了哪个动作，而是寻找价值最大的动作。

\[
\max_a Q(S_2,a)=10
\]

TD Target：

\[
Y=1+0.9\times10=10
\]

TD Error：

\[
\delta=10-5=5
\]

更新：

\[
Q(S_1,\text{右})=5+0.1\times5
\]

\[
\boxed{Q_{\text{new}}=5.5}
\]

### 5.3 计算结果对比

| | SARSA | Q-Learning |
|---|---:|---:|
| 原始 Q 值 | 5 | 5 |
| 下一步实际动作价值 | 2 | 2 |
| 下一步最大动作价值 | 10 | 10 |
| TD Target | 2.8 | 10 |
| TD Error | -2.2 | 5 |
| 更新后的 Q 值 | **4.78** | **5.5** |

同样的一次环境交互，SARSA 降低了当前动作的价值，而 Q-Learning 提高了当前动作的价值。

SARSA 考虑的是当前策略实际上会如何行动；Q-Learning 考虑的是未来按照贪婪策略行动时的价值。

---

## 六、深入理解 On-policy 和 Off-policy

这是强化学习中非常重要的两个概念，后面学习 DQN、PPO 等算法时还会遇到。

首先区分两种策略：

| 策略 | 含义 |
|---|---|
| Behavior Policy（行为策略） | 用于与环境交互、收集数据的策略 |
| Target Policy（目标策略） | 正在学习或评估的策略 |

### 6.1 SARSA：On-policy

SARSA 使用 ε-greedy 策略与环境交互：

\[
A_t\sim\pi_\varepsilon(\cdot\mid S_t)
\]

下一步动作同样来自这个策略：

\[
A_{t+1}\sim\pi_\varepsilon(\cdot\mid S_{t+1})
\]

更新时使用：

\[
Q(S_{t+1},A_{t+1})
\]

因此：

\[
\pi_{\text{behavior}}=\pi_{\text{target}}
\]

行为策略和目标策略相同。

```text
ε-greedy 策略
      │
      ├── 与环境交互
      │
      └── 为 Q 值更新提供下一动作
```

SARSA 在学习过程中，会把随机探索所带来的收益和损失考虑进去。

### 6.2 Q-Learning：Off-policy

Q-Learning 同样可以使用 ε-greedy 策略与环境交互：

\[
A_t\sim\pi_\varepsilon(\cdot\mid S_t)
\]

但是更新时使用：

\[
\max_{a'}Q(S_{t+1},a')
\]

相当于目标策略为：

\[
\pi_{\text{target}}(s)=\arg\max_a Q(s,a)
\]

所以：

\[
\pi_{\text{behavior}}\neq\pi_{\text{target}}
\]

```text
ε-greedy 策略 ──> 与环境交互、收集数据
                         │
                         ▼
                  Q-Learning 更新
                         ▲
                         │
Greedy 策略 ─────> 提供下一步价值目标
```

Q-Learning 可以通过包含随机探索行为的数据，学习一个不同于数据收集策略的最优策略。

**Off-policy 的重要意义在于，收集数据的策略和学习的目标策略可以分离。**

这也是后续理解 DQN Experience Replay（经验回放）的重要基础。

---

## 七、从贝尔曼迭代的角度理解两个算法

结合之前学习的贝尔曼迭代收敛原理，我们可以进一步理解这两个算法为什么能够学习。

### 7.1 SARSA 对应的贝尔曼算子

对于固定策略 \(\pi\)，定义：

\[
(T^\pi Q)(s,a)=
\mathbb E_\pi[
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
\mid s,a]
\]

贝尔曼迭代：

\[
Q_{k+1}=T^\pi Q_k
\]

对于 \(0\leq\gamma<1\)，它满足压缩映射性质：

\[
\|T^\pi Q_1-T^\pi Q_2\|_\infty
\leq
\gamma\|Q_1-Q_2\|_\infty
\]

因此不断迭代可以收敛到唯一不动点：

\[
Q^\pi=T^\pi Q^\pi
\]

SARSA 可以理解为这个过程的随机采样版本，并在控制过程中不断改进策略。

### 7.2 Q-Learning 对应的贝尔曼最优算子

定义：

\[
(T^*Q)(s,a)=
\mathbb E[
R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')
\mid s,a]
\]

贝尔曼最优迭代：

\[
Q_{k+1}=T^*Q_k
\]

同样满足：

\[
\|T^*Q_1-T^*Q_2\|_\infty
\leq
\gamma\|Q_1-Q_2\|_\infty
\]

最终收敛到：

\[
Q^*=T^*Q^*
\]

Q-Learning 可以理解为贝尔曼最优迭代的随机采样版本。

### 7.3 为什么不直接替换 Q 值？

因为每一次与环境交互获得的只是一个随机样本，而不是完整的数学期望。

因此使用：

\[
Q_{k+1}=(1-\alpha)Q_k+\alpha Y_k
\]

而不是：

\[
Q_{k+1}=Y_k
\]

这与之前 Multi-Armed Bandit 中学习的增量更新公式有着非常密切的联系：

\[
Q_{n+1}=Q_n+\frac{1}{n}(R_n-Q_n)
\]

区别在于，Bandit 的目标是实际奖励 \(R_n\)，而 TD 控制算法的目标是即时奖励加上未来价值估计。

### 7.4 收敛条件

在有限表格型 MDP、奖励有界等标准条件下，Q-Learning 收敛到 \(Q^*\) 通常要求每个状态动作对被无限次访问，并且学习率满足：

\[
\sum_{t=1}^{\infty}\alpha_t(s,a)=\infty
\]

\[
\sum_{t=1}^{\infty}\alpha_t^2(s,a)<\infty
\]

SARSA 要收敛到最优动作价值函数，还需要满足适当的策略改进条件，例如 GLIE（Greedy in the Limit with Infinite Exploration）：无限探索，同时策略在极限上趋于贪婪。

因此，固定 \(\alpha=0.1\)、固定 \(\varepsilon=0.1\) 的实验设置，并不能直接获得严格的最优收敛保证。

---

## 八、经典对比实验：Cliff Walking（悬崖行走）

这是 Sutton 和 Barto 的《Reinforcement Learning: An Introduction》中非常经典的实验，也是理解两个算法区别最好的实验之一。

### 8.1 环境定义

一个 4×12 的网格世界：

```text
 .  .  .  .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .  .  .  .
 S  X  X  X  X  X  X  X  X  X  X  G
```

| 符号 | 含义 |
|---|---|
| S | 起点 |
| G | 终点 |
| X | 悬崖 |
| . | 安全区域 |

智能体可以向上、下、左、右移动。

普通移动奖励为 -1，掉入悬崖奖励为 -100，并返回起点。到达终点后结束当前 Episode。

目标是以尽可能高的累计奖励到达终点。

### 8.2 Q-Learning 可能学习到的路径

```text
 .  .  .  .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .  .  .  .
 ↑  →  →  →  →  →  →  →  →  →  →  ↓
 S  X  X  X  X  X  X  X  X  X  X  G
```

这是一条最短路径。

但是，在 ε-greedy 探索过程中，如果随机选择向下移动，就可能掉入悬崖。

### 8.3 SARSA 可能学习到的路径

```text
 .  .  .  .  .  .  .  .  .  .  .  .
 ↑  →  →  →  →  →  →  →  →  →  →  ↓
 ↑  .  .  .  .  .  .  .  .  .  .  ↓
 S  X  X  X  X  X  X  X  X  X  X  G
```

这条路径更长，但是距离悬崖更远。

由于 SARSA 将探索行为纳入价值估计，所以它可能发现绕远一点反而能够获得更高的实际平均奖励。

需要注意，这不是说 SARSA 天生具有风险规避能力，而是它考虑了当前探索策略带来的实际风险。

---

## 九、完整 Python 实验

考虑到你的学习目标是掌握算法背后的数学原理，我建议先不使用 Gymnasium 或 PyTorch，而是直接用 NumPy 从零实现环境和算法。这样可以清楚地看到每一行代码与数学公式的对应关系，而且不需要 GPU。

安装依赖：

```bash
pip install numpy matplotlib
```

### 9.1 实现 Cliff Walking 环境

```python
import numpy as np
import matplotlib.pyplot as plt


class CliffWalking:

    def __init__(self):
        self.rows = 4
        self.cols = 12

        self.start = (3, 0)
        self.goal = (3, 11)

        self.actions = [
            (-1, 0),  # up
            (1, 0),   # down
            (0, -1),  # left
            (0, 1)    # right
        ]

        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):

        dr, dc = self.actions[action]
        r, c = self.state

        nr = np.clip(r + dr, 0, self.rows - 1)
        nc = np.clip(c + dc, 0, self.cols - 1)

        next_state = (int(nr), int(nc))

        # 掉入悬崖
        if nr == 3 and 1 <= nc <= 10:
            self.state = self.start
            return self.state, -100, False

        # 到达终点
        if next_state == self.goal:
            self.state = next_state
            return self.state, -1, True

        self.state = next_state

        return self.state, -1, False
```

### 9.2 实现 ε-greedy 策略

```python
def epsilon_greedy(Q, state, epsilon, rng):

    if rng.random() < epsilon:
        return int(rng.integers(4))

    values = Q[state]

    # 多个最大值时随机选择，避免固定方向偏差
    best_actions = np.flatnonzero(
        values == values.max()
    )

    return int(rng.choice(best_actions))
```

数学表达式为：

\[
\pi_\varepsilon(a\mid s)=
\begin{cases}
1-\varepsilon+\frac{\varepsilon}{|\mathcal A|},
& a=a^*\\
\frac{\varepsilon}{|\mathcal A|},
& a\neq a^*
\end{cases}
\]

这里假设只有一个贪婪动作；代码额外处理了多个最大值的情况。

### 9.3 实现 SARSA

```python
def train_sarsa(
    episodes=500,
    alpha=0.1,
    gamma=1.0,
    epsilon=0.1,
    seed=42
):

    rng = np.random.default_rng(seed)
    env = CliffWalking()

    Q = np.zeros((4, 12, 4))

    rewards = []

    for episode in range(episodes):

        state = env.reset()

        action = epsilon_greedy(
            Q, state, epsilon, rng
        )

        total_reward = 0

        while True:

            next_state, reward, done = env.step(action)

            total_reward += reward

            if done:
                target = reward
            else:
                next_action = epsilon_greedy(
                    Q, next_state, epsilon, rng
                )

                target = (
                    reward
                    + gamma * Q[next_state][next_action]
                )

            # SARSA 更新
            td_error = target - Q[state][action]

            Q[state][action] += alpha * td_error

            if done:
                break

            state = next_state
            action = next_action

        rewards.append(total_reward)

    return Q, np.array(rewards)
```

核心代码就是：

```python
target = reward + gamma * Q[next_state][next_action]

td_error = target - Q[state][action]

Q[state][action] += alpha * td_error
```

对应：

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma Q(s',a')-Q(s,a)]
\]

### 9.4 实现 Q-Learning

```python
def train_q_learning(
    episodes=500,
    alpha=0.1,
    gamma=1.0,
    epsilon=0.1,
    seed=42
):

    rng = np.random.default_rng(seed)
    env = CliffWalking()

    Q = np.zeros((4, 12, 4))

    rewards = []

    for episode in range(episodes):

        state = env.reset()
        total_reward = 0

        while True:

            action = epsilon_greedy(
                Q, state, epsilon, rng
            )

            next_state, reward, done = env.step(action)

            total_reward += reward

            if done:
                target = reward
            else:
                target = (
                    reward
                    + gamma * np.max(Q[next_state])
                )

            # Q-Learning 更新
            td_error = target - Q[state][action]

            Q[state][action] += alpha * td_error

            if done:
                break

            state = next_state

        rewards.append(total_reward)

    return Q, np.array(rewards)
```

核心代码：

```python
target = reward + gamma * np.max(Q[next_state])

td_error = target - Q[state][action]

Q[state][action] += alpha * td_error
```

可以看到，两个算法最核心的差别实际上只有一行代码。

```python
# SARSA
Q[next_state][next_action]

# Q-Learning
np.max(Q[next_state])
```

### 9.5 训练并绘制学习曲线

为了减少随机性带来的影响，我们分别训练 30 次，取平均奖励。

```python
episodes = 500
runs = 30

sarsa_results = []
q_learning_results = []

for seed in range(runs):

    _, rewards = train_sarsa(
        episodes=episodes,
        alpha=0.1,
        gamma=1.0,
        epsilon=0.1,
        seed=seed
    )

    sarsa_results.append(rewards)

    _, rewards = train_q_learning(
        episodes=episodes,
        alpha=0.1,
        gamma=1.0,
        epsilon=0.1,
        seed=seed
    )

    q_learning_results.append(rewards)


sarsa_mean = np.mean(sarsa_results, axis=0)
q_learning_mean = np.mean(q_learning_results, axis=0)


def moving_average(values, window=20):

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


plt.figure(figsize=(12, 6))

plt.plot(
    np.arange(19, episodes),
    moving_average(sarsa_mean),
    label="SARSA"
)

plt.plot(
    np.arange(19, episodes),
    moving_average(q_learning_mean),
    label="Q-Learning"
)

plt.xlabel("Episode")
plt.ylabel("Average Return")
plt.title("SARSA vs Q-Learning: Cliff Walking")
plt.legend()
plt.grid()
plt.show()
```

#### 预期实验结果

在保持 \(\varepsilon=0.1\) 探索的情况下，通常会观察到：

| 指标 | SARSA | Q-Learning |
|---|---|---|
| 学习到的贪婪路径 | 较安全 | 更接近最短路径 |
| 训练期间掉入悬崖次数 | 较少 | 较多 |
| 训练期间平均奖励 | 通常较高 | 通常较低 |
| 关闭探索后的路径长度 | 可能较长 | 通常较短 |

以上是经典实验的预期现象，并非本次实际运行测得的数据。这里采用 \(\gamma=1\) 是为了复现经典的回合制悬崖行走任务，与前面针对 \(\gamma<1\) 的压缩映射证明条件有所不同。

### 9.6 打印学习到的策略

```python
def print_policy(Q):

    arrows = ["↑", "↓", "←", "→"]

    for r in range(4):

        row = []

        for c in range(12):

            if (r, c) == (3, 0):
                row.append("S")

            elif (r, c) == (3, 11):
                row.append("G")

            elif r == 3 and 1 <= c <= 10:
                row.append("X")

            else:
                action = np.argmax(Q[r, c])
                row.append(arrows[action])

        print("  ".join(row))


sarsa_Q, _ = train_sarsa(episodes=5000)

q_learning_Q, _ = train_q_learning(episodes=5000)

print("SARSA Policy:")
print_policy(sarsa_Q)

print("\nQ-Learning Policy:")
print_policy(q_learning_Q)
```

通过这个实验，可以直接观察两个算法最终学习到的策略。

---

## 十、建议进行的参数对比实验

结合之前你对 Multi-Armed Bandit 中 ε 最优取值的研究，可以进一步观察 ε 在 SARSA 和 Q-Learning 中产生的不同影响。

### 实验一：探索率 ε

固定：

\[
\alpha=0.1,\quad\gamma=1
\]

改变：

\[
\varepsilon\in\{0,0.01,0.05,0.1,0.2,0.5\}
\]

| ε | 重点观察 |
|---:|---|
| 0 | 不进行主动探索，是否陷入次优策略 |
| 0.01 | 探索是否充分 |
| 0.05 | 路径与探索风险的平衡 |
| 0.1 | 经典实验基准 |
| 0.2 | SARSA 是否倾向于远离悬崖 |
| 0.5 | 大量随机探索对平均奖励的影响 |

需要重点思考：

为什么改变 ε，不仅影响 SARSA 的探索速度，还可能改变它最终学习到的贪婪路径？

而对于满足收敛条件的表格型 Q-Learning，ε 主要影响数据采集和学习过程，其理论目标仍然是 \(Q^*\)。

### 实验二：学习率 α

\[
\alpha\in\{0.01,0.05,0.1,0.3,0.5,1.0\}
\]

观察学习速度、奖励波动、Q 值稳定性以及最终策略。

当：

\[
\alpha=1
\]

意味着完全使用当前 TD Target 替换原来的估计。

当：

\[
\alpha=0.01
\]

意味着每次只修正预测误差的 1%。

### 实验三：折扣因子 γ

\[
\gamma\in\{0,0.5,0.9,0.99,1.0\}
\]

观察智能体是否能够考虑长期奖励，以及不同折扣因子下的路径变化。

特别是：

\[
\gamma=0
\]

此时两个算法的更新公式都退化为：

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r-Q(s,a)]
\]

未来状态价值完全不参与更新。

### 实验四：训练策略与测试策略分离

这是非常值得做的一个实验。

| 阶段 | ε |
|---|---:|
| 训练阶段 | 0.1 |
| 测试阶段 A | 0.1 |
| 测试阶段 B | 0 |

训练完成后，冻结 Q 表，不再更新，分别测试两个算法在有探索和无探索情况下的平均奖励、路径长度、掉入悬崖次数。

这个实验能够更加清晰地揭示 On-policy 和 Off-policy 的区别。

---

## 十一、进一步理解：Expected SARSA

在 SARSA 和 Q-Learning 之间，还有一个非常值得学习的算法：Expected SARSA。

普通 SARSA 使用下一步实际采样的动作：

\[
Y=r+\gamma Q(s',a')
\]

Expected SARSA 不使用单个采样动作，而是计算当前策略下所有动作价值的数学期望：

\[
\boxed{
Y=r+\gamma\sum_{a'}\pi(a'\mid s')Q(s',a')
}
\]

更新公式：

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha\left[
r+\gamma\sum_{a'}\pi(a'\mid s')Q(s',a')
-Q(s,a)
\right]
\]

三个算法的区别可以统一表示为：

| 算法 | 下一状态的价值估计 |
|---|---|
| SARSA | \(Q(s',a')\) |
| Expected SARSA | \(\sum_{a'}\pi(a'\mid s')Q(s',a')\) |
| Q-Learning | \(\max_{a'}Q(s',a')\) |

Expected SARSA 消除了下一动作采样所产生的那部分方差，但仍然存在奖励和状态转移产生的随机性。

更有意思的是，当 Expected SARSA 的目标策略为贪婪策略时：

\[
\sum_{a'}\pi_{\text{greedy}}(a'\mid s')Q(s',a')
=
\max_{a'}Q(s',a')
\]

此时它的更新公式就变成了 Q-Learning。

---

## 十二、Q-Learning 如何演变成 DQN？

Q-Learning 是理解 DQN 的直接基础。

传统 Q-Learning 使用一个表格：

\[
Q[s,a]
\]

如果状态空间非常大，例如游戏画面、机器人传感器数据，就无法为所有状态建立 Q 表。

于是我们使用神经网络近似 Q 函数：

\[
Q(s,a;\theta)
\]

其中 \(\theta\) 是神经网络参数。

传统 Q-Learning 的 TD Target：

\[
y=r+\gamma\max_{a'}Q(s',a')
\]

DQN 的 TD Target：

\[
y=r+\gamma\max_{a'}Q(s',a';\theta^-)
\]

其中 \(\theta^-\) 是目标网络的参数。对于终止状态，目标值直接为 \(r\)。

然后定义损失函数：

\[
\boxed{
L(\theta)=
\frac12
\left[
y-Q(s,a;\theta)
\right]^2
}
\]

通过梯度下降更新神经网络：

\[
\theta\leftarrow\theta-\alpha\nabla_\theta L(\theta)
\]

DQN 还引入经验回放和目标网络来改善训练稳定性。

因此，整个学习路线可以串联起来：

```text
Multi-Armed Bandit
        │
        │ 增量更新、探索与利用
        ▼
       MDP
        │
        ▼
    Bellman Equation
        │
        ▼
  Dynamic Programming
        │
        │ 从完整期望转向采样
        ▼
       MC / TD
        │
        │ 从状态价值转向动作价值
        ▼
 SARSA / Q-Learning
        │
        │ 使用神经网络近似 Q 函数
        ▼
       DQN
```

## 十三、推荐学习资料

| 资料 | 推荐学习内容 |
|---|---|
| Sutton & Barto — Reinforcement Learning: An Introduction | 第6章，特别是6.4、6.5、6.6节 |
| David Silver — Reinforcement Learning | Lecture 5：Model-Free Control |
| Stanford CS234 | Model-Free Control、Value Function Approximation |
| OpenAI Spinning Up | 为后续学习深度强化学习做准备 |

相关资源：

- [Sutton & Barto 强化学习教材官方网站](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)
- [David Silver 强化学习课程](https://www.davidsilver.uk/teaching/?utm_source=chatgpt.com)
- [Stanford CS234 强化学习课程](https://web.stanford.edu/class/cs234/?utm_source=chatgpt.com)
- [OpenAI Spinning Up](https://spinningup.openai.com/?utm_source=chatgpt.com)

## 十四、学习自测题

完成上述实验后，尝试不看资料回答以下问题。

1. 为什么 SARSA 对应贝尔曼期望方程，而 Q-Learning 对应贝尔曼最优方程？
2. 为什么 Q-Learning 使用 ε-greedy 收集数据，却属于 Off-policy 算法？
3. 如果 \(\varepsilon=0\)，SARSA 和 Q-Learning 的单步更新公式是否相同？是否一定能够找到最优策略？
4. 为什么 SARSA 在悬崖行走实验中可能选择更长的路径？
5. 为什么 Q-Learning 的训练期间平均奖励可能低于 SARSA，但关闭探索后的策略反而更优？
6. 如果 \(\gamma=0\)，两个算法有什么区别？
7. 为什么 Expected SARSA 可以降低部分 TD Target 的方差？
8. Q-Learning 的 TD Error 如何转化为 DQN 的损失函数？
9. 为什么固定学习率不一定能够保证 Q 值严格收敛？
10. 为什么贝尔曼算子的压缩映射性质不能单独保证使用神经网络的 DQN 收敛？

---

## 十五、核心总结

从数学角度，可以把之前学习的几个算法统一到一个增量更新框架中：

\[
\boxed{
\text{New Estimate}
=
\text{Old Estimate}
+
\alpha
(\text{Target}-\text{Old Estimate})
}
\]

| 算法 | Estimate | Target |
|---|---|---|
| Multi-Armed Bandit | \(Q(a)\) | \(R\) |
| Monte Carlo | \(V(s)\) | \(G_t\) |
| TD(0) | \(V(s)\) | \(r+\gamma V(s')\) |
| SARSA | \(Q(s,a)\) | \(r+\gamma Q(s',a')\) |
| Expected SARSA | \(Q(s,a)\) | \(r+\gamma\mathbb E_\pi[Q(s',a')]\) |
| Q-Learning | \(Q(s,a)\) | \(r+\gamma\max_{a'}Q(s',a')\) |
| DQN | \(Q(s,a;\theta)\) | \(r+\gamma\max_{a'}Q(s',a';\theta^-)\) |

你会发现，这些算法并不是彼此独立的，而是在同一个数学思想上不断演进。

**SARSA 是基于贝尔曼期望方程的随机采样控制算法；Q-Learning 是基于贝尔曼最优方程的随机采样控制算法。**

真正掌握了这句话背后的数学原理，再理解 DQN，就不再是学习一个完全陌生的算法，而是学习如何利用神经网络来近似和求解一个已经熟悉的数学问题。
