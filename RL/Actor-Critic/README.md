# Actor-Critic 算法详解：从数学原理到 PyTorch 实现

Actor-Critic（演员-评论家）是强化学习中非常重要的一类算法。它把 **Policy Gradient（策略梯度）** 和 **Value Function（价值函数）** 结合起来，既能学习如何采取动作，又能评估动作的好坏。

你前面已经学习了：

1. Multi-Armed Bandit
2. MDP 和贝尔曼方程
3. 动态规划
4. MC 和 TD
5. SARSA 和 Q-Learning
6. DQN
7. Policy Gradient（REINFORCE）

现在学习 Actor-Critic 非常合适，因为它实际上是把前面学过的几个知识点连接起来。

我会按照以下顺序讲解：

1. 为什么需要 Actor-Critic？
2. Actor 和 Critic 分别是什么？
3. Actor-Critic 的数学基础
4. Actor-Critic 的核心公式推导
5. Advantage（优势函数）的作用
6. TD Error 如何成为 Critic 的学习信号
7. Actor-Critic 完整算法流程
8. 一个具体数值例子
9. PyTorch 实现
10. Actor-Critic 与 REINFORCE、DQN 的区别

## 一、为什么需要 Actor-Critic？

先回顾一下 REINFORCE 算法。

REINFORCE 是一种基于策略梯度的算法，直接优化策略：

$$\pi_\theta(a|s)$$

其中：

- $s$：当前状态
- $a$：采取的动作
- $\theta$：策略网络参数
- $\pi_\theta(a|s)$：在状态 $s$ 下选择动作 $a$ 的概率

它的优化目标是最大化期望累计奖励：

$$J(\theta)= \mathbb{E}_{\tau\sim\pi_\theta} \left[R(\tau)\right]$$

根据 Policy Gradient Theorem：

\[ \nabla_\theta J(\theta) = \mathbb{E} \left[ \nabla_\theta\log\pi_\theta(a_t|s_t) G_t \right] \]

这里：

\[ G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1} \]

表示从时间 \(t\) 开始的累计折扣奖励。

### 1. REINFORCE 存在什么问题？

考虑一个简单的机器人导航问题。

机器人处于某个位置，有两个动作：

- 向左走
- 向右走

假设机器人执行了下面的动作：

**机器人导航示例**
<table style="border: 1px solid black; border-radius: 10px; border-spacing: 10px;">
<tr>
<td colspan=2 ><img src="./image.png" alt=""></td>
</tr>
<tr>
<td style="background: #EAF7EF"><span><strong>向左</strong><span><br> <span style="font-size: 40px;">+10</span><br> 最终到达目标</td>
<td style="background: #FCEBEB"><strong>向右</strong><br> <span style="font-size: 40px;">-10</span><br> 最终撞到障碍物</td>
</tr>
</table>

REINFORCE 的做法是：

1. 先让机器人执行一条完整轨迹。
2. 等轨迹结束。
3. 计算整条轨迹的累计奖励。
4. 根据累计奖励调整策略网络。

问题是：

**必须等待一个完整 Episode 结束，才能获得完整的训练信号。**

另外，REINFORCE 的梯度估计方差通常比较大。

例如：

第一次尝试：

\[ G_1=10 \]

第二次尝试：

\[ G_2=2 \]

第三次尝试：

\[ G_3=20 \]

即使三个尝试中采取了相同的动作，累计奖励也可能因为后续环境变化而差异很大。

这会导致策略网络的更新不够稳定。

### 2. Actor-Critic 如何解决？

Actor-Critic 引入了一个额外的神经网络：

**Critic（评论家），专门负责评价当前状态或动作的价值。**

它不再完全依赖完整 Episode 的累计奖励，而是通过 Critic 估计当前状态的价值。

这样就可以使用 TD（Temporal Difference）方法进行学习。

REINFORCE：

\[ \text{Policy} \longrightarrow \text{完整轨迹奖励} \longrightarrow \text{更新策略} \]

Actor-Critic：

\[ \begin{aligned} \text{Actor}&:\text{选择动作}\\\ \text{Critic}&:\text{评价动作结果}\\\ &\Downarrow\\\ &\text{TD Error}\\\ &\Downarrow\\\ &\text{更新 Actor 和 Critic} \end{aligned} \]

这就是 Actor-Critic 的核心思想。

## 二、Actor 和 Critic 分别是什么？

Actor-Critic 主要由两个部分组成。

![alt text](image-1.png)

这里有一个重要区别：

Actor 负责决策，Critic 负责评价。

### 1. Actor：策略网络

假设机器人有三个动作：

\[ A=\{\text{左},\text{右},\text{前进}\} \]

Actor 输入状态 \(s\)，输出三个动作的概率：

\[ \pi_\theta(a|s) = \begin{bmatrix} 0.6\\\ 0.3\\\ 0.1 \end{bmatrix} \]

这意味着：

| 动作 | 概率  |
| -- | --- |
| 左  | 60% |
| 右  | 30% |
| 前进 | 10% |

Actor 并不一定选择概率最大的动作，而是根据概率分布采样。

例如：

\[ a_t\sim\pi_\theta(a|s_t) \]

这样可以保留探索能力。

Actor 本质上就是我们之前学习的 Policy Gradient 中的策略网络。

### 2. Critic：价值网络

Critic 输入同样的状态 \(s\)，输出一个数值：

\[ V_w(s)=\mathbb{E}_{\pi} \left[ G_t|s_t=s \right] \]

这里：

- \(w\)：Critic 网络参数
- \(V_w(s)\)：当前状态的价值
- \(G_t\)：从当前状态开始的未来累计折扣奖励

例如：

\[ V_w(s_1)=8 \]

意味着在当前策略下，从状态 \(s_1\) 开始，预期未来累计折扣奖励为 8。

注意：

**Critic 并不是评价某个动作本身，而是评价当前状态。**

这是最基本的 State-Value Actor-Critic。

当然，也有另外一种形式，Critic 直接估计动作价值：

\[ Q_w(s,a) \]

这两种形式后面都会介绍。

## 三、Actor-Critic 的数学基础

理解 Actor-Critic，需要掌握三个数学概念：

1. 策略梯度定理
2. 状态价值函数
3. 优势函数

### 1. 策略梯度定理

我们的目标依然是最大化期望累计奖励：

\[ J(\theta)= \mathbb{E}_{\tau\sim\pi_\theta} [R(\tau)] \]

策略梯度定理告诉我们：

\[ \nabla_\theta J(\theta) = \mathbb{E}_{s,a\sim\pi_\theta} \left[ \nabla_\theta\log\pi_\theta(a|s) Q^\pi(s,a) \right] \]

其中：

\[ Q^\pi(s,a) = \mathbb{E}[G_t|s_t=s,a_t=a] \]

这个公式非常重要。

它说明：

策略网络的梯度应该与动作的价值 \(Q^\pi(s,a)\) 有关。

直观理解：

- 如果某个动作带来的未来收益很高，就提高它的概率。
- 如果某个动作带来的未来收益很低，就降低它的概率。

但这里有个问题：

如何计算 \(Q^\pi(s,a)\)？

REINFORCE 使用实际累计奖励 \(G_t\) 来估计。

Actor-Critic 则引入 Critic 来估计价值。

### 2. 状态价值函数 \(V(s)\)

定义：

\\[ V^\pi(s)= \mathbb{E}\_{\pi}[G_t|s_t=s] \\]

它代表在状态 \\(s\\) 下，按照当前策略继续执行，未来预期可以获得多少奖励。

例如：

机器人现在有三个位置：

| 状态               | 价值 |
| ---------------- | -- |
| \(s_1\)：距离目标较远 | 2  |
| \(s_2\)：接近目标   | 7  |
| \(s_3\)：目标附近   | 10 |

这些价值由 Critic 学习得到。

### 3. 动作价值函数 \(Q(s,a)\)

定义：

\[ Q^\pi(s,a)= \mathbb{E}\_{\pi}[G_t|s_t=s,a_t=a] \]

它表示：

在状态 \(s\) 下，先采取动作 \(a\)，之后继续按照当前策略行动，预期获得的累计奖励。

例如：

机器人当前状态 \(s_1\)：

| 动作 | Q 值 |
| -- | --- |
| 向左 | 9   |
| 向右 | 3   |
| 前进 | 5   |

那么：

- 向左是一个比较好的动作。
- 向右是一个比较差的动作。
- 前进处于中间水平。

### 4. 优势函数 Advantage

这是 Actor-Critic 最重要的概念之一。

定义：

\[ \boxed{ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) } \]

它的含义是：

**某个动作相对于当前状态的平均水平，好了多少或者差了多少。**

举个例子。

假设：

\[ V(s)=6 \]

也就是说，在当前状态下，按照当前策略行动，预期收益是 6。

三个动作的价值：

\[ Q(s,a_1)=10 \]

\[ Q(s,a_2)=6 \]

\[ Q(s,a_3)=2 \]

那么：

\[ A(s,a_1)=10-6=4 \]

\[ A(s,a_2)=6-6=0 \]

\[ A(s,a_3)=2-6=-4 \]

![alt text](image-2.png)

为什么不直接使用 Q，而要使用 Advantage？

因为 Q 只告诉我们动作的绝对价值，而 Advantage 告诉我们动作相对于当前状态的平均表现。

这对策略优化更有意义。

## 四、Actor-Critic 核心公式推导

现在进入算法的核心。

我们从 Policy Gradient 开始：

\[ \nabla_\theta J(\theta) = \mathbb{E} \left[ \nabla_\theta\log\pi_\theta(a|s) Q^\pi(s,a) \right] \]

根据前面的定义：

\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \]

因此：

\[ Q^\pi(s,a)=A^\pi(s,a)+V^\pi(s) \]

代入策略梯度：

\[ \begin{aligned} \nabla_\theta J(\theta) =&\mathbb{E}\left[ \nabla_\theta\log\pi_\theta(a|s) A^\pi(s,a) \right]\\\ &+ \mathbb{E}\left[ \nabla_\theta\log\pi_\theta(a|s) V^\pi(s) \right] \end{aligned} \]

第二项等于零。

原因是：

\[ \begin{aligned} &\mathbb{E}_{a\sim\pi_\theta} [ \nabla_\theta\log\pi_\theta(a|s)V^\pi(s) ]\\\ =&V^\pi(s) \sum_a\pi_\theta(a|s) \nabla_\theta\log\pi_\theta(a|s) \\\ =&V^\pi(s) \sum_a\nabla_\theta\pi_\theta(a|s) \\\ =&V^\pi(s)\nabla_\theta \sum_a\pi_\theta(a|s) \\\ =&V^\pi(s)\nabla_\theta 1\\\ =&0 \end{aligned} \]

所以最终得到：

\[ \boxed{ \nabla_\theta J(\theta) = \mathbb{E} \left[ \nabla_\theta\log\pi_\theta(a|s) A^\pi(s,a) \right] } \]

这就是 Actor-Critic 的 Actor 更新基础。

**注意：这里减去 **\(V(s)\)**&#x20;不会改变策略梯度的期望，但能够降低梯度估计的方差。**

这也是引入 Critic 的重要原因之一。

### Actor 的参数更新

使用梯度上升：

\[ \boxed{ \theta\leftarrow\theta+ \alpha_\theta \nabla_\theta\log\pi_\theta(a|s) A(s,a) } \]

其中：

- \(\theta\)：Actor 参数
- \(\alpha_\theta\)：Actor 学习率
- \(A(s,a)\)：优势函数

当 \(A(s,a)>0\)：

提高该动作的概率。

当 \(A(s,a)<0\)：

降低该动作的概率。

## 五、Critic 如何学习？TD Error 的作用

这是理解 Actor-Critic 的另一个关键。

Critic 负责估计：

\[ V_w(s) \]

那么如何让它越来越准确？

我们之前学习过 TD 算法。

TD 的核心思想是：

**利用下一时刻的价值估计，来更新当前时刻的价值估计。**

根据贝尔曼期望方程：

\[ V^\pi(s_t)= \mathbb{E} \left[ r_{t+1}+\gamma V^\pi(s_{t+1}) \right] \]

因此可以用下面的式子估计当前状态价值：

\[ V_{\text{target}}= r\_{t+1}+\gamma V_w(s\_{t+1}) \]

那么预测误差就是：

\[ \boxed{ \delta_t= r_{t+1} +\gamma V_w(s_{t+1}) -V_w(s_t) } \]

这就是 TD Error。

如果当前状态是终止状态的前一个状态，那么：

\[ V_w(s_{t+1})=0 \]

所以：

\[ \delta_t=r_{t+1}-V_w(s_t) \]

### 1. 为什么 TD Error 可以作为 Advantage 的估计？

回顾优势函数：

\[ A^\pi(s_t,a_t)= Q^\pi(s_t,a_t)-V^\pi(s_t) \]

根据 Q 函数的贝尔曼方程：

\[ Q^\pi(s_t,a_t)= \mathbb{E} \left[ r_{t+1}+\gamma V^\pi(s_{t+1}) \right] \]

因此：

\[ \begin{aligned} A^\pi(s_t,a_t) =&Q^\pi(s_t,a_t)-V^\pi(s_t)\\\ =&\mathbb{E} [ r_{t+1}+\gamma V^\pi(s_{t+1}) -V^\pi(s_t) ] \end{aligned} \]

所以：

\[ \boxed{ A^\pi(s_t,a_t)=\mathbb{E}[\delta_t|s_t,a_t] } \]

这说明：

**TD Error 是 Advantage 的一个单步估计。**

严格来说，TD Error 并不一定等于真实 Advantage，因为 Critic 的价值估计可能存在误差，而且 TD Error 包含环境转移和奖励的随机性。

但它是一个非常实用的估计量。

这就是 Actor-Critic 能够使用 TD 方法训练策略网络的数学基础。

### 2. Critic 的参数如何更新？

我们希望 Critic 预测的状态价值接近 TD Target：

\[ V_{\text{target}}= r_{t+1}+\gamma V_w(s_{t+1}) \]

构造损失函数：

\[ L_{\text{critic}}= \frac{1}{2} \left( V_{\text{target}}-V_w(s_t) \right)^2 \]

也就是：

\[ L\_{\text{critic}}=\frac{1}{2}\delta_t^2 \]

使用梯度下降：

\[ w\leftarrow w-\alpha_w\nabla_wL_{\text{critic}} \]

在半梯度 TD 更新中，Target 被视为常数，因此：

\[ \boxed{ w\leftarrow w+\alpha_w\delta_t\nabla_wV_w(s_t) } \]

这样 Critic 就会逐渐学习出更准确的价值函数。

## 六、一个完整的数值例子

现在我们把 Actor、Critic、TD Error 和 Advantage 联系起来。

假设机器人正在学习如何走迷宫。

当前有三个状态：

\[ s_1\rightarrow s_2\rightarrow s_3 \]

机器人执行：

| 时间       | 状态        | 动作   | 奖励 |
| --------- | --------- | ---- | -- |
| \(t=0\) | \(s_1\) | 向右   | 2  |
| \(t=1\) | \(s_2\) | 向前   | 3  |
| \(t=2\) | \(s_3\) | 到达终点 | 10 |

假设：

\[ \gamma=0.9 \]

Critic 当前预测：

\[ V(s_1)=5 \]

\[ V(s_2)=8 \]

\[ V(s_3)=10 \]

终点之后的价值：

\[ V(s_4)=0 \]

### 第一步：计算 TD Error

在 \(t=0\)：

\[ \delta_0= r_1+\gamma V(s_2)-V(s_1) \]

代入：

\[ =2+0.9\times8-5 \]

\[ \boxed{\delta_0=4.2} \]

说明这次从 \(s_1\) 采取的动作，结果比 Critic 原本预期的好。

在 \(t=1\)：

\[ \delta_1= 3+0.9\times10-8 \]

\[ \boxed{\delta_1=4} \]

在 \(t=2\)：

\[ \delta_2=10-10=0 \]

汇总：

| 时间        | TD Error | 评价    |
| --------- | -------- | ----- |
| \(t=0\) | +4.2     | 好于预期  |
| \(t=1\) | +4.0     | 好于预期  |
| \(t=2\) | 0        | 与预期一致 |

### 第二步：更新 Actor

Actor 的更新公式：

\[ \theta\leftarrow\theta+ \alpha_\theta \delta_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

例如在 \(t=0\)：

\[ \theta\leftarrow\theta+ \alpha_\theta 4.2 \nabla_\theta\log\pi_\theta(a_0|s_0) \]

因为 TD Error 是正数，所以提高这次所采取动作的概率。

在 \(t=1\)：

\[ \theta\leftarrow\theta+ \alpha_\theta 4 \nabla_\theta\log\pi_\theta(a_1|s_1) \]

同样提高向前这个动作的概率。

### 第三步：更新 Critic

Critic 使用：

\[ w\leftarrow w+\alpha_w\delta_t\nabla_wV_w(s_t) \]

例如：

\[ w\leftarrow w+\alpha_w4.2\nabla_w V_w(s_1) \]

这样 Critic 会提高对 \(s_1\) 的价值预测。

注意：这只是一次样本的更新，实际训练中还需要持续采样和更新。

## 七、Actor-Critic 完整算法流程

现在可以把整个算法串联起来。
![image](./image-3.png)

这里需要注意：

Actor 和 Critic 通常在每个时间步都更新，不需要等待完整 Episode 结束。

这就是典型的 One-Step Actor-Critic。

## 八、PyTorch 实现

下面我们使用一个经典的 CartPole 环境。

目标：控制一个小车，让杆子尽可能保持平衡。

![image](./image-4.jpg)

状态：

\[ s=[x,\dot{x},\theta,\dot{\theta}] \]

分别代表：

- 小车位置
- 小车速度
- 杆子角度
- 杆子角速度

动作：

\[ A=\{0,1\} \]

即向左或向右施加力。

### 1. 网络结构

这里使用两个独立网络：

- Actor：输入状态，输出两个动作的概率。
- Critic：输入状态，输出一个状态价值。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, state):
        logits = self.net(state)
        return Categorical(logits=logits)


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        return self.net(state)
```

这里有两个值得注意的地方。

第一，Actor 输出的是 logits，通过 Categorical 分布自动转换成动作概率。

第二，Critic 输出一个数值，即：

\[ V_w(s) \]

### 2. 初始化网络

```python
state_dim = 4
action_dim = 2

actor = Actor(state_dim, action_dim)
critic = Critic(state_dim)

actor_optimizer = torch.optim.Adam(
    actor.parameters(), lr=1e-3
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(), lr=1e-3
)

gamma = 0.99
```

### 3. 核心训练代码

```python
def train_step(state, action, reward,
               next_state, terminated):

    state = torch.as_tensor(
        state, dtype=torch.float32
    )

    next_state = torch.as_tensor(
        next_state, dtype=torch.float32
    )

    # 1. Critic 计算当前状态价值
    value = critic(state)

    # 2. 计算下一状态价值
    with torch.no_grad():
        next_value = critic(next_state)

        if terminated:
            next_value = torch.zeros_like(next_value)

    # 3. TD Target
    target = reward + gamma * next_value

    # 4. TD Error
    td_error = target - value

    # 5. 更新 Critic
    critic_loss = 0.5 * td_error.pow(2)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()

    # 6. 更新 Actor
    dist = actor(state)
    log_prob = dist.log_prob(
        torch.tensor(action)
    )

    actor_loss = -log_prob * td_error.detach()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()

    return (
        critic_loss.item(),
        td_error.item()
    )
```

这段代码就是 Actor-Critic 最核心的部分。

重点看：

```python
td_error = target - value
```

计算 TD Error。

然后：

```python
actor_loss = -log_prob * td_error.detach()
```

使用 TD Error 更新 Actor。

为什么这里有一个 `detach()`？

因为我们希望：

- TD Error 用来指导 Actor。
- 但是 Actor 更新时，不应该通过 TD Error 的计算图反向修改 Critic。

两个网络各自更新自己的参数。

## **4. 完整环境训练循环**

下面以 Gymnasium 为例：

```python
import gymnasium as gym

env = gym.make("CartPole-v1")

episodes = 1000

for episode in range(episodes):

    state, info = env.reset()

    total_reward = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):

        state_tensor = torch.tensor(
            state, dtype=torch.float32
        )

        # Actor 采样动作
        dist = actor(state_tensor)
        action = dist.sample().item()

        # 与环境交互
        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        # 更新网络
        critic_loss, td_error = train_step(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        state = next_state
        total_reward += reward

    if episode % 10 == 0:
        print(
            f"Episode: {episode}, "
            f"Reward: {total_reward}"
        )

env.close()
```

这是一个教学用的基础实现。实际使用时还可以增加：

- 对 truncated 的 Bootstrap 处理。
- 熵正则化，鼓励探索。
- 奖励归一化或优势归一化。
- 多环境并行采样。
- 更稳定的更新方式。

特别注意：`terminated` 和 `truncated` 不完全相同。自然终止时通常不 Bootstrap；单纯因为时间上限截断时，通常仍可以使用下一状态价值进行 Bootstrap。

## 九、Actor-Critic、REINFORCE、DQN 的区别

这三个算法有很强的联系，但它们的核心机制不同。

| 特征           | REINFORCE   | Actor-Critic   | DQN        |
| ------------ | ----------- | -------------- | ---------- |
| 策略网络         | 有           | 有              | 没有显式策略网络   |
| 价值网络         | 无           | 有              | Q 网络       |
| 更新方式         | Monte Carlo | 通常 TD          | TD         |
| 需要完整 Episode | 通常需要        | 不需要            | 不需要        |
| 动作空间         | 离散/连续       | 离散/连续          | 主要是离散      |
| 主要优化对象       | Policy      | Policy + Value | Q Function |

这里需要特别理解一个问题：

**DQN 和 Actor-Critic 都使用价值函数，为什么还要有 Actor？**

DQN 直接学习：

\[ Q(s,a) \]

然后选择：

\[ a=\arg\max_aQ(s,a) \]

也就是说，DQN 通过 Q 值直接决定动作。

Actor-Critic 则学习：

\[ \pi\_\theta(a|s) \]

通过策略网络直接产生动作概率分布。

Critic 主要负责为 Actor 提供评价信号。

因此两者的区别在于：

- DQN：学习动作价值，再间接决定策略。
- Actor-Critic：直接学习策略，同时学习价值函数辅助策略优化。

## 十、Actor-Critic 的进一步发展

Actor-Critic 并不是一个单独固定的算法，而是一个算法家族。

许多现代强化学习算法都建立在这个思想上。
<table>
<tr><td width=120><a href=https://images.openai.com/static-rsc-4/3FFjNitVEMj67NRX7zxmguHTpTAl6gvn-eqpvU0NbIX8UF9a89njxm9Oe_53n0-rNqimMjDjra6Xi8hye_dWm52pf6JsTXkNyw0OSsbpEWwcQyQzLvJee5XL_xAqBLhTYvmZX86Q9eRlggUaSyneGpgWoA2zpHg7oo-G5LxBXo8?purpose=inline><img src="./image-5.jfif" alt="Advantage Actor-Critic (A2C) Algorithm | AI Tutorial | Next Electronics"></a></td>
<td>
<p style="font-size: 22px; font-weight: bold;">A2C（Advantage Actor-Critic）</p>使用 Advantage 估计策略梯度，通常通过多个环境并行采样，再同步更新网络。</td></tr>
<tr><td width=120><a href="https://images.openai.com/static-rsc-4/D_SWfwM_pNhNqh4UVj-mMKtIkWxzmcJmSQHq7sId8yTyyo3oMjY9UHMCTPITRX1meF0HUpIuW29Fdey5TQepbDfTVunlp9yJW0zFAJ55R22MypMO1tnHz0N-zs7Ffcowj6Bshj1HBabGIc3vcqNmg5kpm1PQP7AEYK3gy2RwGfI?purpose=inline"><img src="./image-6.jpg" alt="Reinforcement Learning and Asynchronous Actor-Critic Agent (A3C) Algorithm, Explained | by Sciforce | Sciforce | Medium" /></a></td>
<td><p style="font-size: 22px; font-weight: bold;">A3C（Asynchronous Advantage Actor-Critic）</p>多个并行工作进程异步更新全局网络。
</td></tr>
<tr><td><a href="https://images.openai.com/static-rsc-4/Q3C1-efzSbhLqRS00AhLGw7OlWhvxKMwnKJdi1H8cakMwcezm8o5sYd9NI7ctIXXCUC6WEkh_xXeBrPu9EwfK2OGVJt2fP7vG5MovpJSsR2l76IpY-osLZx0Mp38VJTsMXzMCvjGPCjpoyV1yJpkQGaSZ8yW8ZObxqU-D1XjopE?purpose=inline"></a><img src="./image-7.jpg" alt-"Vision-Based Reinforcement Learning for Robotic Grasping of Moving Objects on a Conveyor"></td>
<td><p style="font-size: 22px; font-weight: bold;">PPO（Proximal Policy Optimization</p>
使用 Actor-Critic 架构，通过限制策略更新幅度，提高训练稳定性。</td></tr>
<tr><td><a href="https://images.openai.com/static-rsc-4/cn88RgeitW9MW_rhGe-sxED_wtYuF0toWaFqsGL9RkE5PNMD6eEyOnilkKuuWveCRThpUEw3OvrNXB8nk9VlkKGe_mOtZtus5Hnf2JN5s7NfuEBOt3P98Jh9YlPKJkMlq4DCLhS5SCiqM3ct-fjGcLM9dxAMFslWLEjiTaCHSfw?purpose=inline"><img src="./image-8.jpg" alt="Enhancing the landing guidance of a reusable launch vehicle by improving genetic algorithm-based deep reinforcement learning using Hybrid Deterministic-Stochastic algorithm | PLOS One"></a></td>
<td><p style="font-size: 22px; font-weight: bold;">DDPG（Deep Deterministic Policy Gradient</p>
使用确定性 Actor 和 Q-value Critic，主要面向连续动作空间。
</td>
<tr><td><a href="https://images.openai.com/static-rsc-4/xIS6ZBVhvgqIvcyyFqf-itp0c21qsNF9kiWPnc7H_foo1lk5P4GKJ_jgxQ62Z0-KBvrtj-GlIv_WRAK3nGyJZHNzxq06_lWGwAydzIkqrIvAnKF2W87YtJoPw4oXyB3Tw52ZKlPRpW01_oBNJ4H6H7nw1YqKLWkL9Lyf-AAUZhY?purpose=inline"><img src="./image-9.jpg" alt="Checking your browser - reCAPTCHA"></td>
<td><p style="font-size: 22px; font-weight: bold;">SAC（Soft Actor-Critic）</p>
在目标中加入策略熵，兼顾奖励最大化与探索能力，适用于连续控制
</td></tr>
</table>

其中 PPO、DDPG、SAC 都非常值得进一步学习。

## 十一、总结：真正需要掌握的五个公式

如果把整个 Actor-Critic 浓缩成五个公式，就是下面这些。

**1. 策略函数**

\[ \pi_\theta(a|s) \]

Actor 决定采取什么动作。

**2. 状态价值函数**

\[ V_w(s)=\mathbb{E}_\pi[G_t|s_t=s] \]

Critic 评价当前状态。

**3. 优势函数**

\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \]

评价动作相对于当前状态平均水平的表现。

**4. TD Error**

\[ \boxed{ \delta_t=r_{t+1}+\gamma V_w(s_{t+1})-V_w(s_t) } \]

用一步奖励和下一状态价值估计 Advantage。

**5. 两个网络的更新**

Actor：

\[ \boxed{ \theta\leftarrow\theta+ \alpha_\theta\delta_t \nabla_\theta\log\pi_\theta(a_t|s_t) } \]

Critic：

\[ \boxed{ w\leftarrow w+ \alpha_w\delta_t\nabla_wV_w(s_t) } \]

## 十二、建议进一步理解的三个问题

Actor-Critic 学习中，有三个问题尤其值得深入。

**选择一个问题继续深入**

**1. 为什么 TD Error 可以近似 Advantage？它与真实 Advantage 有什么区别？**

**2. 为什么 Actor-Critic 可以降低 REINFORCE 的梯度方差？**

**3. 为什么 PPO 也使用 Actor-Critic？**

深入理解 Q、V、A 三者之间的关系，以及单步 TD 和多步估计的区别。

深入讲解这个问题

**我的建议：下一步先深入第一个问题——TD Error 为什么能够估计 Advantage。**

因为它是连接 TD Learning、Policy Gradient 和 Actor-Critic 的数学桥梁。把这个问题真正弄明白，后面学习 A2C、PPO、SAC 就会容易很多。
