# 强化学习：Policy Gradient（策略梯度）与 REINFORCE 算法

Policy Gradient（策略梯度）是强化学习中非常重要的一类算法。REINFORCE 是其中最基础、最经典的算法，也是理解 Actor-Critic、A2C、A3C、PPO 等现代强化学习算法的重要基础。

在之前学习的 MC、TD、Q-Learning、DQN 算法中，我们主要研究如何学习价值函数。而 Policy Gradient 提供了一种不同的思路：**不再通过价值函数间接寻找最优策略，而是直接对策略本身进行优化。**

下面按照直观理解、数学原理、公式推导、数值计算、PyTorch 实现和对比实验的顺序展开。

## 一、从 Value-Based 到 Policy-Based

### 1.1 两种不同的强化学习思想

以 DQN 和 Policy Gradient 为例。

<table border="0">
    <tr>
        <td align="left" valign="top">
            <strong style="font-family: SimHei, sans-serif;">DQN：基于价值</strong><br>
            <img src="./image1.svg" alt="" width="400">
        </td>
        <td align="left" valign="top">
            <strong style="font-family: SimHei, sans-serif;">Policy Gradient：基于策略</strong><br>
            <img src="./image2.svg" alt="" width="400">
        </td>
    </tr>
</table>

DQN 学习的是：

\[ Q_\theta(s,a) \]

然后通过 Q 值决定执行哪个动作：

\[ a^*=\arg\max_a Q_\theta(s,a) \]

Policy Gradient 则直接学习：

\[ \pi_\theta(a|s)=P(A=a|S=s;\theta) \]

其中：

- \(s\)：当前状态。
- \(a\)：执行的动作。
- \(\theta\)：策略网络的参数。
- \(\pi_\theta(a|s)\)：在状态 \(s\) 下执行动作 \(a\) 的概率。

| 对比项    | DQN          | REINFORCE    |
| ------ | ------------ | ------------ |
| 算法类型   | Value-Based  | Policy-Based |
| 学习目标   | 动作价值         | 动作概率分布       |
| 网络输出   | Q 值          | 策略分布         |
| 动作选择   | 通常 ε-greedy  | 概率采样         |
| 学习方式   | TD           | Monte Carlo  |
| 参数更新   | 最小化 TD Error | 最大化期望回报      |
| 数据使用   | Off-Policy   | On-Policy    |
| 连续动作空间 | 不易直接处理       | 可以直接处理       |
| 经验回放   | 通常使用         | 标准算法不使用      |

### 1.2 Policy Gradient 的直观思想

假设一个机器人需要学习向左走还是向右走。

初始策略：

\[ \pi_\theta(\text{Left}|s)=0.5 \]

\[ \pi_\theta(\text{Right}|s)=0.5 \]

机器人通过随机采样选择向右走，最终获得了较大的奖励。

那么我们希望：

- 增大向右走的概率。
- 相对减小向左走的概率。
- 如果向右走获得负回报，则反过来调整。

经过大量尝试，策略逐渐得到优化。

![alt text](image3.png)

但这里存在一个关键的数学问题：

**我们如何根据获得的奖励，计算神经网络每个参数应该调整多少？**

这就是 Policy Gradient 要解决的问题。

## 二、Policy Gradient 的数学基础

### **2.1 参数化策略（Parameterized Policy）**

假设使用一个神经网络表示策略：

\[ z=f_\theta(s) \]

对于离散动作空间，使用 Softmax 将网络输出转换为概率：

\[ \pi_\theta(a_i|s)= \frac{e^{z_i}}{\sum_{j=1}^{n}e^{z_j}} \]

例如，网络输出：

\[ z=[1.0,\ 2.0,\ 0.5] \]

经过 Softmax：

\[ \pi_\theta(a|s) =[0.2312,\ 0.6285,\ 0.1402] \]

智能体根据这个概率分布进行采样，而不是始终选择最大概率的动作。

```python
logits = policy_network(state)

dist = torch.distributions.Categorical(
    logits=logits
)

action = dist.sample()
```

这里的策略网络本质上与普通分类神经网络非常相似。

不同之处在于，分类模型有明确的正确标签，而强化学习没有人告诉网络哪个动作是正确的，只能通过与环境交互获得奖励。

### 2.2 轨迹（Trajectory）

智能体从初始状态开始，与环境不断交互，直到一个 Episode 结束。

一条完整的轨迹表示为：

\[ \tau=(s_0,a_0,r_1,s_1,a_1,r_2,\ldots,s_T) \]

![image](./image10.svg)

整条轨迹的折扣回报为：

\[ R(\tau)=\sum_{t=0}^{T-1}\gamma^t r_{t+1} \]

其中 \(\gamma\) 是折扣因子。

例如：

\[ r_1=1,\quad r_2=2,\quad r_3=10 \]

当 \(\gamma=0.9\) 时：

\[ R(\tau)=1+0.9\times2+0.9^2\times10 \]
\[ =10.9 \]

### 2.3 优化目标（Objective Function）

我们的目标不是让某一条轨迹的奖励最大，而是让当前策略产生的所有可能轨迹的**期望回报最大**。

定义目标函数：

\[ \boxed{ J(\theta)= \mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)] } \]

展开期望：

\[ J(\theta)= \sum_\tau P_\theta(\tau)R(\tau) \]

其中 \(P_\theta(\tau)\) 表示在当前策略下产生轨迹 \(\tau\) 的概率。

因此，强化学习问题转化为一个数学优化问题：

\[ \theta^*=\arg\max_\theta J(\theta) \]

既然是优化问题，我们就可以使用梯度上升法：

\[ \boxed{ \theta_{k+1}= \theta_k+\alpha\nabla_\theta J(\theta_k) } \]

注意这里使用的是加号，因为我们要最大化期望回报，而不是最小化损失。

接下来最核心的问题是如何求：

\[ \nabla_\theta J(\theta) \]

## 三、Policy Gradient 核心数学推导

这是整个算法最重要的部分。

### 3.1 为什么不能直接使用普通反向传播？

在监督学习中：

\[ x\rightarrow f_\theta(x)\rightarrow L \]

损失函数通常可以直接对网络参数求导。

但强化学习的过程是：

\[ s_t\rightarrow\pi_\theta \rightarrow a_t \rightarrow Environment \rightarrow r_{t+1} \]

![image](./image9.svg)

环境可能是一个游戏、真实机器人、物理系统，甚至是人类反馈系统。

我们通常不知道环境的数学表达式，也不能对环境求导。离散动作的随机采样同样不能直接使用普通路径反向传播。

Policy Gradient 巧妙地绕过了这个问题。

### 3.2 第一步：对目标函数求导

从目标函数出发：

\[ J(\theta)=\sum_\tau P_\theta(\tau)R(\tau) \]

对 \(\theta\) 求导：

\[ \nabla_\theta J(\theta) = \nabla_\theta \sum_\tau P_\theta(\tau)R(\tau) \]

假设环境和奖励机制本身不直接依赖于策略参数 \(\theta\)，那么：

\[ = \sum_\tau R(\tau)\nabla_\theta P_\theta(\tau) \]

这里仍然存在一个问题：所有可能的轨迹数量非常庞大，我们无法逐一枚举。

因此需要将它重新转换成期望的形式。

### 3.3 第二步：Log-Derivative Trick

对任意正值、可微函数 \(f(x)\)，有：

\[ \frac{d}{dx}\log f(x) = \frac{1}{f(x)}\frac{df(x)}{dx} \]

移项得到：

\[ \boxed{ \nabla f(x)=f(x)\nabla\log f(x) } \]

将它应用于轨迹概率：

\[ \nabla_\theta P_\theta(\tau) = P_\theta(\tau) \nabla_\theta\log P_\theta(\tau) \]

代入之前的公式：

\[ \nabla_\theta J(\theta) = \sum_\tau R(\tau) P_\theta(\tau) \nabla_\theta\log P_\theta(\tau) \]

重新写成期望形式：

\[ \boxed{ \nabla_\theta J(\theta)= \mathbb{E}_{\tau\sim\pi_\theta} \left[ R(\tau)\nabla_\theta\log P_\theta(\tau) \right] } \]

这称为 Log-Derivative Trick，也称 Likelihood Ratio Trick 或 Score Function Estimator。

**这一步的意义非常重大：我们不再需要枚举所有可能的轨迹，只需要从当前策略中采样轨迹，就可以使用 Monte Carlo 方法估计梯度。**

### 3.4 第三步：展开轨迹概率

一条轨迹的概率由三个部分组成：

1. 初始状态出现的概率。
2. 策略选择动作的概率。
3. 环境发生状态转移的概率。

因此：

\[ P_\theta(\tau)= \rho_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t|s_t) P(s_{t+1}|s_t,a_t) \]

为了简化表达，这里省略了奖励分布项；即使加入奖励分布，只要它不直接依赖 \(\theta\)，下面的结论也不变。

两边取对数：

\[ \begin{aligned} \log P_\theta(\tau) ={}&\log\rho_0(s_0)\\\ &+\sum_{t=0}^{T-1}\log\pi_\theta(a_t|s_t)\\\ &+\sum_{t=0}^{T-1} \log P(s_{t+1}|s_t,a_t) \end{aligned} \]

对 \(\theta\) 求梯度。

由于初始状态分布与环境状态转移概率不直接依赖于策略网络参数：

\[ \nabla_\theta\log\rho_0(s_0)=0 \]

\[ \nabla_\theta\log P(s_{t+1}|s_t,a_t)=0 \]

因此：

\[ \boxed{ \nabla_\theta\log P_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta\log\pi_\theta(a_t|s_t) } \]

代回目标函数梯度：

\[ \boxed{ \nabla_\theta J(\theta)= \mathbb{E}_{\tau\sim\pi_\theta} \left[ R(\tau) \sum_{t=0}^{T-1} \nabla_\theta\log\pi_\theta(a_t|s_t) \right] } \]

这就是最基础的轨迹级 Policy Gradient 公式。

注意，环境的状态转移函数已经从求导公式中消失了。

**这也是为什么 Policy Gradient 可以在不知道环境内部数学模型的情况下进行训练。**

注意观察上面的式子, $log\pi_\theta(a_t|s_t)\ > 0$ 因此 $\nabla_\theta J(\theta)$正负号由 $R(\tau)$的符号决定，既$\theta$是上升或下降由$R(\tau)$这个系数决定。

### 3.5 第四步：使用 Monte Carlo 估计期望

假设我们使用当前策略采样 \(N\) 条轨迹：

\[ \tau_1,\tau_2,\ldots,\tau_N \]

则可以近似计算：

\[ \nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} R(\tau_i) \sum_{t=0}^{T_i-1} \nabla_\theta\log \pi_\theta(a_{i,t}|s_{i,t}) \]

如果只采样一条轨迹：

\[ \hat g= R(\tau) \sum_{t=0}^{T-1} \nabla_\theta\log\pi_\theta(a_t|s_t) \]

然后进行梯度上升：

\[ \theta\leftarrow\theta+\alpha\hat g \]

虽然单条轨迹的梯度估计可能有很大的随机性，但在适当条件下，它的期望等于真实的策略梯度。

## 四、从 Policy Gradient 到 REINFORCE

REINFORCE 由 Ronald J. Williams 在 1992 年提出，是经典的 Monte Carlo Policy Gradient 算法。

前面的轨迹级梯度公式存在一个问题：它使用整条轨迹的回报来评价每一个动作。

### 4.1 Credit Assignment Problem（信用分配问题）

假设机器人执行了三个动作，获得的奖励分别为：

\[ r_1=10,\quad r_2=0,\quad r_3=-5 \]

为了直观说明，暂时令 \(\gamma=1\)。

整条轨迹回报为：

\[ R(\tau)=10+0-5=5 \]

如果所有动作都使用回报 5 进行更新，那么最后一个导致负奖励的动作也会受到正向强化。

这是不合理的。

因为在时间 \(t\) 执行的动作不可能影响之前已经发生的奖励。

因此引入 Reward-to-Go（从当前时刻开始的未来回报）。

### 4.2 Reward-to-Go

定义：

\[ \boxed{ G_t=\sum_{k=t}^{T-1} \gamma^{k-t}r_{k+1} } \]

也可以写成递推形式：

\[ G_t=r_{t+1}+\gamma G_{t+1} \]

这个公式与之前学习 MC 算法时计算 Return 的方式完全一致。

![image4](./image4.png)
![image](./image7.png)

### 4.3 为什么可以去掉过去的奖励？

不仅仅是因为直觉上合理，数学上也可以证明。

对于当前状态 \(s_t\)：

\[ \begin{aligned} &\mathbb E_{a_t\sim\pi_\theta} [\nabla_\theta\log\pi_\theta(a_t|s_t)]\\\ &=\sum_a\pi_\theta(a|s_t) \nabla_\theta\log\pi_\theta(a|s_t)\\\ &=\sum_a\nabla_\theta\pi_\theta(a|s_t)\\\ &=\nabla_\theta\sum_a\pi_\theta(a|s_t)\\\ &=\nabla_\theta 1\\\ &=0 \end{aligned} \]

因此，对于动作 \(a_t\) 执行之前已经发生的奖励 \(r_k\)，其中 \(k\leq t\)：

\[ \mathbb E[ r_k\nabla_\theta\log\pi_\theta(a_t|s_t) ]=0 \]

这意味着去掉过去的奖励，不会改变梯度估计的期望，同时通常可以减少无关奖励带来的方差。

### 4.4 REINFORCE 最终公式

对于从初始状态出发的折扣回报目标，严格的梯度公式为：

\[ \boxed{ \nabla_\theta J(\theta)= \mathbb E_{\tau\sim\pi_\theta} \left[ \sum_{t=0}^{T-1} \gamma^t G_t \nabla_\theta\log\pi_\theta(a_t|s_t) \right] } \]

所以参数更新公式为：

\[ \boxed{ \theta\leftarrow\theta+ \alpha\gamma^tG_t \nabla_\theta\log\pi_\theta(a_t|s_t) } \]

在很多工程实现中，也会看到：

\[ \theta\leftarrow\theta+ \alpha G_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

需要注意，省略外部的 \(\gamma^t\) 是一种常见实现方式，但当 \(\gamma\neq1\) 时，它并不严格等价于前面定义的初始状态折扣回报目标的梯度。

后面的代码将保留这个系数，以便与数学推导保持一致。

## 五、用具体数值理解 Policy Gradient

为了真正理解这个算法，先不使用复杂的神经网络，也不使用复杂的环境。

我们使用一个只有两个动作的 Multi-Armed Bandit 问题。

假设：

| 动作      | 奖励 | 初始 Logit | 初始概率 |
| --------- | -- | -------- | ---- |
| \(a_1\) | 1  | 0        | 0.5  |
| \(a_2\) | 5  | 0        | 0.5  |

策略参数为：

\[ \theta=[\theta_1,\theta_2]=[0,0] \]

使用 Softmax：

\[ \pi_\theta(a_i)= \frac{e^{\theta_i}} {e^{\theta_1}+e^{\theta_2}} \]

### 5.1 直接计算真实目标函数

由于这个环境非常简单，我们可以直接写出期望奖励：

\[ J(\theta)= 1\cdot\pi_\theta(a_1) +5\cdot\pi_\theta(a_2) \]

初始期望奖励：

\[ J(\theta)=1\times0.5+5\times0.5=3 \]

我们希望不断提高这个期望奖励，使它接近 5。

### 5.2 Softmax 的对数梯度

假设采样到了动作 \\(a_2\\)，奖励为 5。

需要计算：

\[ \nabla_\theta\log\pi_\theta(a_2) \]

展开：

\[ \log\pi_\theta(a_2) = \theta_2-\log(e^{\theta_1}+e^{\theta_2}) \]

分别求偏导：

\[ \frac{\partial\log\pi_\theta(a_2)} {\partial\theta_1} = -\frac{e^{\theta_1}} {e^{\theta_1}+e^{\theta_2}} =-\pi_\theta(a_1) \]

同理：

\[ \frac{\partial\log\pi_\theta(a_2)} {\partial\theta_2} =1-\pi_\theta(a_2) \]

代入初始概率：

\[ \nabla_\theta\log\pi_\theta(a_2) = [-0.5,\ 0.5] \]

一般情况下，Softmax 的对数梯度为：

\[ \boxed{ \frac{\partial\log\pi_\theta(a_i)} {\partial\theta_j} = \mathbb{1}_{i=j}-\pi_\theta(a_j) } \]

### 5.3 计算策略梯度

由于获得的奖励为 5：

\[ \hat g= 5\times[-0.5,0.5] \]

\[ =[-2.5,2.5] \]

假设学习率为：

\[ \alpha=0.1 \]

更新参数：

\[ \theta_{\text{new}} = [0,0]+0.1[-2.5,2.5] \]
\[ =[-0.25,0.25] \]

重新计算 Softmax：

\[ \pi\_{\theta\_{\text{new}}}(a_1)=0.3775 \]
\[ \pi\_{\theta\_{\text{new}}}(a_2)=0.6225 \]

可以看到，仅仅经过一次参数更新，较优动作的概率就从 50% 提升到了 62.25%。

### 5.4 动手模拟一次 REINFORCE 更新

#### REINFORCE 双臂老虎机实验

![image](./image5.png)

建议你在这个实验中重点观察三个现象：

- 正奖励会提高本次采样动作的概率，即使它不是最优动作。
- 负奖励会降低本次采样动作的概率。
- 学习率过大时，策略可能过早集中在某个动作上。

第一个现象非常重要。REINFORCE 并不知道某个动作是否是最优动作，它只知道本次采样得到了多少回报。

这也引出了后面的 Baseline 方法。

### 5.5 单次梯度与真实梯度的关系

在上面的例子中，如果采样到 \(a_1\)：

\[ \hat g_1=1\times[0.5,-0.5] \]

\[ =[0.5,-0.5] \]

如果采样到 \(a_2\)：

\[ \hat g_2=5\times[-0.5,0.5] \]

\[ =[-2.5,2.5] \]

由于两个动作被采样到的概率都是 0.5：

\[ \begin{aligned} \mathbb E[\hat g] &=0.5\hat g_1+0.5\hat g_2\\\ &=[-1,1] \end{aligned} \]

而直接对真实目标函数求导：

\[ J(\theta)=\pi_\theta(a_1)+5\pi_\theta(a_2) \]

在 \(\theta=[0,0]\) 处得到：

\[ \nabla_\theta J(\theta)=[-1,1] \]

两者完全一致。

这就是为什么我们可以使用随机采样来估计策略梯度。

## 六、REINFORCE 的 Loss Function

前面推导的是梯度上升公式：

\[ \theta\leftarrow\theta+ \alpha\gamma^tG_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

但是 PyTorch 的 SGD、Adam 等优化器默认执行的是梯度下降：

\[ \theta\leftarrow\theta-\alpha\nabla_\theta L \]

所以我们构造一个用于反向传播的损失函数：

\[ \boxed{ L(\theta)=- \sum_{t=0}^{T-1} \gamma^tG_t\log\pi_\theta(a_t|s_t) } \]

对它求梯度：

\[ \nabla_\theta L(\theta)=- \sum_{t=0}^{T-1} \gamma^tG_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

因此最小化这个 Loss 就相当于沿估计的策略梯度方向更新参数。

这里的 Loss 是针对采样数据构造的代理损失（Surrogate Loss），不是期望回报目标函数本身。

### 6.1 为什么是负的 Log Probability？

### **Loss 与动作概率的关系**

\[ L=-G\log p,\quad G=5 \]

![image](./image3.svg)
<span style="color: green;"><strong>最小化 Loss → 增大动作概率</strong></span>

### 6.2 与 Cross-Entropy 的关系

你之前学习过 Softmax 与 Cross-Entropy 的反向传播。REINFORCE 与它们之间存在非常直接的数学联系。

普通分类模型的 Cross-Entropy：

\[ L_{CE}=-\sum_i y_i\log p_i \]

对于 One-Hot 标签：

\[ L_{CE}=-\log p_{\text{target}} \]

而 REINFORCE 单步的 Loss（暂时省略折扣权重）：

\[ L_{RL}=-G_t\log p_{\text{action}} \]

可以将 REINFORCE 理解为一种**使用回报作为权重的负对数似然优化**。

| 对比       | 监督学习      | REINFORCE    |
| -------- | --------- | ------------ |
| 目标动作     | 人工提供的正确标签 | 策略采样的动作      |
| 样本权重     | 通常为 1     | 回报 \(G_t\) |
| 权重是否可以为负 | 通常不可以     | 可以           |
| 训练数据     | 预先提供      | 与环境交互产生      |
| 优化目标     | 预测正确标签    | 最大化期望回报      |

对于 Logit \(z_j\)，普通 Cross-Entropy 的梯度为：

\[ \frac{\partial L_{CE}}{\partial z_j} =p_j-y_j \]

REINFORCE 的梯度为：

\[ \boxed{ \frac{\partial L_{RL}}{\partial z_j} =G_t(p_j-y_j) } \]

其中 \(y_j\) 是采样动作对应的 One-Hot 向量。

这也是为什么使用 PyTorch 实现 REINFORCE 并不复杂。其底层仍然是熟悉的 Softmax、Log Probability 和 Backpropagation。

## 七、REINFORCE 完整算法流程

![image](./image4.svg)
伪代码：

```python
initialize policy parameters theta

for episode in range(num_episodes):

    trajectory = collect_episode(policy)

    G = 0
    returns = []

    for reward in reversed(trajectory.rewards):
        G = reward + gamma * G
        returns.insert(0, G)

    loss = 0

    for t in range(len(trajectory)):
        loss -= gamma**t * returns[t] * log_prob[t]

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

注意，标准 REINFORCE 通常需要等到一个 Episode 完成之后才能进行更新。这是因为它使用的是 Monte Carlo Return，而不是 TD Target。

## 八、实验一：使用 NumPy 从零实现 REINFORCE

我建议先完成这个实验，再使用 PyTorch。这样可以清楚看到每一个参数的数学更新过程。

我们构造三个老虎机，它们的奖励分别服从均值不同的正态分布。

\[ R_1\sim\mathcal N(1,1) \]

\[ R_2\sim\mathcal N(2,1) \]

\[ R_3\sim\mathcal N(4,1) \]

智能体不知道奖励分布的真实均值，只能通过采样学习策略。

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

true_rewards = np.array([1.0, 2.0, 4.0])

theta = np.zeros(3)

alpha = 0.01
num_steps = 5000

prob_history = []
reward_history = []


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()


for step in range(num_steps):

    # 1. 计算策略概率
    probs = softmax(theta)

    # 2. 根据策略采样动作
    action = rng.choice(3, p=probs)

    # 3. 从环境获得奖励
    reward = rng.normal(
        true_rewards[action], 1.0
    )

    # 4. 计算 log probability 的梯度
    grad_log_prob = -probs.copy()
    grad_log_prob[action] += 1.0

    # 5. REINFORCE 梯度上升
    theta += alpha * reward * grad_log_prob

    prob_history.append(softmax(theta))
    reward_history.append(reward)


prob_history = np.array(prob_history)

print("Final logits:", theta)
print("Final policy:", softmax(theta))

for i in range(3):
    plt.plot(
        prob_history[:, i],
        label=f"Action {i}"
    )

plt.xlabel("Training Step")
plt.ylabel("Action Probability")
plt.legend()
plt.show()
```

核心代码实际上只有两行：

```python
grad_log_prob[action] += 1.0

theta += alpha * reward * grad_log_prob
```

对应数学公式：

\[ \nabla_\theta\log\pi_\theta(a) =\operatorname{onehot}(a)-\pi_\theta \]

\[ \theta\leftarrow \theta+\alpha R\nabla_\theta\log\pi_\theta(a) \]

预期训练趋势如下（示意曲线，并非实际运行结果）：

![image](./chart-line.png)
这里与传统 Multi-Armed Bandit 的最大区别是：我们没有维护任何 \(Q(a)\)，而是直接优化了策略概率。

## 九、实验二：使用 PyTorch 实现 REINFORCE（CartPole）

### 9.1 环境介绍

[Classic Control - Gymnasium Documentation](https://images.openai.com/static-rsc-4/21IrMNHWEyBNVUhuPdZB2r05x5QHacR6sLBkunzO7kvWRXUmI9bp5CqS1Ck41wjXeFPyCbLA2ISOv4YfczJhw81Nm8VrF79PJI_Y_AT7EfBnCWvABhFhWKUL-ajIX3_7yOvpHtlxFaBV3UKsSO9gjH27rKD_Bz-oikgE8TmsLIw?purpose=inline)

<table>
<tr>
<td width="300">
<img src="./image6.png", alt="" />
</td>
<td>
<p><strong>CartPole-v1</strong></p>
智能体通过向左或向右移动小车，使杆子保持平衡。
每保持一个时间步通常获得 +1 奖励，单个 Episode 最多 500 步。
</td>
</tr>
</table>

状态空间为四维：

\[ s=[x,\dot x,\phi,\dot\phi] \]

分别表示小车位置、小车速度、杆子角度、杆子角速度。

动作空间为：

\[ a\in\{0,1\} \]

### 9.2 策略网络结构

![image](./image5.svg)
隐藏层实际包含 128 个神经元，图中简化显示。

网络非常简单：

\[ 4\rightarrow128\rightarrow2 \]

### 9.3 安装依赖

```cmd
uv add torch gymnasium[classic-control] matplotlib numpy
```

或者：

```cmd
pip install torch "gymnasium[classic-control]" matplotlib numpy
```

### 9.4 完整训练代码

```python

import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.distributions import Categorical


# ==========================
# 1. Policy Network
# ==========================

class PolicyNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, state):
        # Return logits, not probabilities
        return self.net(state)


# ==========================
# 2. Monte Carlo Return
# ==========================

def compute_returns(rewards, gamma):

    returns = []
    G = 0.0

    for reward in reversed(rewards):

        G = reward + gamma * G
        returns.append(G)

    returns.reverse()

    return torch.tensor(
        returns,
        dtype=torch.float32
    )


# ==========================
# 3. Training
# ==========================

def train(
    num_episodes=1500,
    gamma=0.99,
    learning_rate=1e-3,
    seed=42
):

    torch.manual_seed(seed)
    np.random.seed(seed)

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(
        state_dim,
        action_dim
    )

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=learning_rate
    )

    reward_history = []

    for episode in range(num_episodes):

        state, _ = env.reset(
            seed=seed if episode == 0 else None
        )

        log_probs = []
        rewards = []

        done = False

        # ----------------------
        # Collect one trajectory
        # ----------------------

        while not done:

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32
            )

            logits = policy(state_tensor)

            dist = Categorical(logits=logits)

            action = dist.sample()

            log_prob = dist.log_prob(action)

            next_state, reward, terminated, \
                truncated, _ = env.step(
                    action.item()
                )

            log_probs.append(log_prob)
            rewards.append(reward)

            state = next_state

            done = terminated or truncated

        # ----------------------
        # Compute Monte Carlo Gt
        # ----------------------

        returns = compute_returns(
            rewards,
            gamma
        )

        log_probs = torch.stack(log_probs)

        discounts = gamma ** torch.arange(
            len(rewards),
            dtype=torch.float32
        )

        # ----------------------
        # REINFORCE Loss
        # ----------------------

        loss = -(
            discounts * returns * log_probs
        ).sum()

        # ----------------------
        # Update policy
        # ----------------------

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        episode_reward = sum(rewards)

        reward_history.append(
            episode_reward
        )

        if (episode + 1) % 50 == 0:

            avg_reward = np.mean(
                reward_history[-50:]
            )

            print(
                f"Episode {episode + 1:4d} | "
                f"Reward: {episode_reward:6.1f} | "
                f"Avg50: {avg_reward:6.1f}"
            )

    env.close()

    return policy, reward_history


# ==========================
# 4. Evaluation
# ==========================

@torch.no_grad()
def evaluate(policy, episodes=20):

    env = gym.make("CartPole-v1")
    scores = []

    for i in range(episodes):

        state, _ = env.reset(seed=10000 + i)

        done = False
        total_reward = 0

        while not done:

            state_tensor = torch.as_tensor(
                state,
                dtype=torch.float32
            )

            dist = Categorical(
                logits=policy(state_tensor)
            )

            action = dist.sample().item()

            state, reward, terminated, \
                truncated, _ = env.step(action)

            total_reward += reward

            done = terminated or truncated

        scores.append(total_reward)

    env.close()

    return np.mean(scores), np.std(scores)


if __name__ == "__main__":

    policy, history = train()

    mean, std = evaluate(policy)

    print(f"Evaluation: {mean:.2f} +/- {std:.2f}")

    torch.save(
        policy.state_dict(),
        "reinforce_cartpole.pt"
    )

    plt.plot(
        history,
        alpha=0.3,
        label="Episode Reward"
    )

    window = 50

    moving_avg = np.convolve(
        history,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        np.arange(window - 1, len(history)),
        moving_avg,
        label="Moving Average (50)"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.show()
```

### 9.5 关键代码与数学公式对应

| PyTorch 代码                   | 数学含义                               |
| ---------------------------- | ---------------------------------- |
| `policy(state_tensor)`       | \(f_\theta(s_t)\)               |
| `Categorical(logits=logits)` | \(\pi\_\theta(a\mid s_t)\)       |
| `dist.sample()`              | \(a_t\sim\pi\_\theta\)           |
| `dist.log_prob(action)`      | \(\log\pi\_\theta(a_t\mid s_t)\) |
| `compute_returns()`          | \(G_t\)                          |
| `discounts * returns`        | \(\gamma^tG_t\)                  |
| `loss.backward()`            | 计算负策略梯度                            |
| `optimizer.step()`           | 更新 \(\theta\)                    |

这里尤其需要注意：

```python
log_prob = dist.log_prob(action)
```

虽然 `action` 是随机采样产生的，不能直接对这个离散动作求导，但是 `log_prob` 仍然保留着与策略网络参数之间的计算图。

因此：

```python
loss.backward()
```

可以计算：

\[ -G_t\nabla_\theta\log\pi_\theta(a_t|s_t) \]

这正是之前数学推导所需要的结果。

不要在保存 `log_prob` 时使用 `.item()` 或 `.detach()`，否则会切断梯度计算图。

## 十、REINFORCE 的主要问题：High Variance

REINFORCE 的梯度估计在适当条件下是无偏的，但是它的方差可能很大。

假设相同状态下执行相同动作，由于环境的随机性和后续动作的不同，最终可能得到完全不同的回报。

<div style="border: 1px solid gray; border-radius: 8px; padding: 6px">
相同的状态和动作，不同的后续轨迹
<img src="./image6.svg" alt=""/>
</div>

因此，每次参数更新的方向和幅度可能有很大的差异。

这与之前 MC 和 TD 的区别是一致的：MC 使用完整的实际采样回报，通常具有较高的方差；TD 使用估计值进行 Bootstrapping，通常方差较低，但可能引入偏差。

为了解决 REINFORCE 的高方差问题，我们引入 Baseline。

## 十一、REINFORCE with Baseline

### 11.1 为什么需要 Baseline？

假设在某个状态下：

| 动作      | 回报  |
| --------- | --- |
| \(a_1\) | 100 |
| \(a_2\) | 80  |
| \(a_3\) | 60  |

所有动作的回报都是正数。

原始 REINFORCE 在采样到任何一个动作时，都会提高该动作的概率。

但如果当前策略的平均回报是 80，那么更合理的评价方式是：

| 动作       | 回报 \(G\) | Baseline | 相对表现 |
| --------- | ---------- | -------- | ---- |
| \(a_1\) | 100        | 80       | +20  |
| \(a_2\) | 80         | 80       | 0    |
| \(a_3\) | 60         | 80       | -20  |

这样就可以强化表现优于平均水平的动作，抑制表现低于平均水平的动作。

定义：

\[ A_t=G_t-b(s_t) \]

其中 \(b(s_t)\) 是 Baseline。

梯度公式变为：

\[ \boxed{ \nabla_\theta J(\theta)= \mathbb E \left[ \sum_t\gamma^t (G_t-b(s_t)) \nabla_\theta\log\pi_\theta(a_t|s_t) \right] } \]

### 11.2 为什么减去 Baseline 不会引入偏差？

只要 Baseline 不依赖于当前采样动作，且在策略梯度中将其视为固定权重，就有：

\[ \begin{aligned} &\mathbb E_{a\sim\pi_\theta} [b(s)\nabla_\theta\log\pi_\theta(a|s)]\\\ &=b(s)\sum_a\pi_\theta(a|s) \nabla_\theta\log\pi_\theta(a|s)\\\ &=b(s)\sum_a\nabla_\theta\pi_\theta(a|s)\\\ &=b(s)\nabla_\theta 1\\\ &=0 \end{aligned} \]

因此：

\[ \begin{aligned} &\mathbb E[(G_t-b(s_t)) \nabla_\theta\log\pi_\theta]\\\ &=\mathbb E[G_t\nabla_\theta\log\pi_\theta] \end{aligned} \]

所以 Baseline 不改变期望梯度，但选择合适的 Baseline 通常可以显著降低方差。

### 11.3 Baseline 降低方差的数值证明

仍然使用前面的双臂老虎机：

\[ R_1=1,\quad R_2=5 \]

初始概率均为 0.5。

不使用 Baseline：

\[ \hat g_1=[0.5,-0.5] \]

\[ \hat g_2=[-2.5,2.5] \]

使用 Baseline \(b=3\)：

\[ \hat g_1=(1-3)[0.5,-0.5] =[-1,1] \]

\[ \hat g_2=(5-3)[-0.5,0.5] =[-1,1] \]

无论采样哪个动作，得到的梯度都完全一致。

<table>
<tr><td colspan=2><p style="font-size: 30px"><strong>交互实验：Baseline 与梯度方差</strong></p></td></tr>
<tr>
<td>Baseline b</td><td><strong style="font-size: 30px">3.0</strong></td></tr>
<tr><td colspan=2><img src="./image7.svg" alt="" width="800" /></td>
</tr>
<tr>
<td>梯度期望 <p style="font-size: 30px"><strong>−1.00</strong></p></td>
<td>梯度方差 <p style="font-size: 30px"><strong>0.0000</strong></p> </td>
<tr>
<tr><td colspan=2>
蓝色：采样动作 a1。橙色：采样动作 a2。无论 Baseline 如何变化，梯度期望保持不变。在这个特殊例子中，b=3 时方差恰好为零。</td></tr>
</table>

蓝色：采样动作 a1。橙色：采样动作 a2。无论 Baseline 如何变化，梯度期望保持不变。在这个特殊例子中，b=3 时方差恰好为零。

在真实环境中，通常无法完全消除梯度方差，也不是任意 Baseline 都能降低方差。

### 11.4 如何选择 Baseline？

最常见的选择是状态价值函数：

\[ b(s_t)=V^\pi(s_t) \]

于是：

\[ A_t=G_t-V^\pi(s_t) \]

这是 Advantage（优势函数）的一种 Monte Carlo 估计。

真实的 Advantage Function 定义为：

\[ \boxed{ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) } \]

它表示某个动作比当前策略在该状态下的平均表现好多少。

此时，我们需要额外训练一个 Value Network：

\[ V_w(s)\approx V^\pi(s) \]

Value Network 的损失函数可以使用 MSE：

\[ L_V(w)= \frac{1}{2}\sum_t (G_t-V_w(s_t))^2 \]

Policy Network 的损失函数：

\[ L_\pi(\theta)=- \sum_t\gamma^t (G_t-V_w(s_t)) \log\pi_\theta(a_t|s_t) \]

PyTorch 核心实现：

```python
values = value_network(states).squeeze(-1)

advantages = returns - values.detach()

policy_loss = -(
    discounts * advantages * log_probs
).sum()

value_loss = (
    (returns - values) ** 2
).mean()
```

这里使用 `values.detach()`，因为在更新 Policy Network 时，Advantage 应当作为梯度权重，而不是对它继续求导。

这已经非常接近 Actor-Critic 的基本结构了。

## 十二、Policy Gradient Theorem（策略梯度定理）

前面是从轨迹概率出发推导的 REINFORCE 算法。

更加一般的策略梯度定理可以写为：

\[ \boxed{ \nabla_\theta J(\theta) = \sum_s d^\pi_\gamma(s) \sum_a Q^\pi(s,a) \nabla_\theta\pi_\theta(a|s) } \]

其中 \(d^\pi_\gamma(s)\) 表示未归一化的折扣状态访问频率：

\[ d^\pi_\gamma(s)= \sum_{t=0}^{\infty} \gamma^tP(S_t=s|\pi) \]

使用 Log-Derivative Trick：

\[ \begin{aligned} \nabla_\theta J(\theta) ={}&\sum_s d^\pi_\gamma(s) \sum_a\pi_\theta(a|s)\\\ &\cdot Q^\pi(s,a) \nabla_\theta\log\pi_\theta(a|s) \end{aligned} \]

如果使用归一化的折扣状态访问分布 \(\bar d^\pi_\gamma=(1-\gamma)d^\pi_\gamma\)，对于 \(\gamma<1\)：

\[ \boxed{ \nabla_\theta J(\theta) = \frac{1}{1-\gamma} \mathbb E_{\substack{s\sim\bar d^pi_\gamma\\a\sim\pi_\theta}} \left[ Q^\pi(s,a) \nabla\_\theta\log\pi_\theta(a|s) \right] } \]

策略梯度定理最重要的意义是：它告诉我们，虽然策略参数变化会影响整个状态访问分布，但最终的梯度公式不需要显式计算状态访问分布对参数的导数。

REINFORCE 实际上就是使用 Monte Carlo Return 来估计其中的 \(Q^\pi(s_t,a_t)\)：

\[ Q^\pi(s_t,a_t) \approx G_t \]

因为：

\[ Q^\pi(s_t,a_t)= \mathbb E_\pi[G_t|s_t,a_t] \]

由此也可以理解，为什么策略梯度可以使用不同的方法估计动作价值。

| 算法                      | 策略梯度的权重                                  |
| ----------------------- | ---------------------------------------- |
| REINFORCE               | \(G_t\)                                |
| REINFORCE with Baseline | \(G_t-V(s_t)\)                         |
| Actor-Critic            | \(r_{t+1}+\gamma V(s_{t+1})-V(s_t)\) |
| A2C                     | 通常使用多步 Advantage 估计                      |
| PPO                     | Advantage，结合概率比率与裁剪目标                    |

## 十三、从 REINFORCE 到 Actor-Critic 和 PPO

![image](./image8.svg)
这张图是概念上的学习路线，而不是严格的算法历史演化图。

### Actor-Critic

REINFORCE with Baseline 仍然需要完整的 Monte Carlo Return：

\[ A_t=G_t-V(s_t) \]

Actor-Critic 则可以使用 TD Error 来估计 Advantage：

\[ \boxed{ \delta_t= r_{t+1}+\gamma V(s_{t+1})-V(s_t) } \]

Actor 的更新：

\[ \theta\leftarrow \theta+\alpha\gamma^t\delta_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

Critic 的更新：

\[ w\leftarrow w+\beta\delta_t\nabla_w V_w(s_t) \]

这样就不必总是等到整个 Episode 结束才更新参数。

可以把它理解为：

**Actor-Critic = Policy Gradient + TD Learning。**

## **PPO**

PPO 进一步解决策略更新幅度过大的问题。

定义新旧策略的概率比率：

\[ r_t(\theta)= \frac{\pi_\theta(a_t|s_t)} {\pi_{\theta_{\text{old}}}(a_t|s_t)} \]

PPO 的 Clipped Objective：

\[ L^{CLIP}(\theta)= \mathbb E_t \left[ \min \left( r_t(\theta)A_t, \operatorname{clip} (r_t(\theta),1-\epsilon,1+\epsilon)A_t \right) \right] \]

虽然 PPO 的公式复杂了很多，但它的核心思想仍然与 REINFORCE 一致：提高表现较好动作的概率，降低表现较差动作的概率，同时避免策略更新过于激进。

## 十四、建议完成的对比实验

结合你的强化学习学习路线，建议花 3～5 天完成下面五组实验。CartPole 和 Bandit 都可以直接使用 CPU 训练，不需要 GPU。

| 实验  | 参数或方法                          | 重点观察       |
| --- | ------------------------------ | ---------- |
| 实验一 | Bandit，NumPy 手动梯度              | 参数如何影响概率   |
| 实验二 | 学习率 0.001、0.01、0.1             | 收敛速度与稳定性   |
| 实验三 | 整条轨迹回报 vs Reward-to-Go         | 信用分配与梯度方差  |
| 实验四 | \(\gamma=0.9,0.95,0.99,1.0\) | 长期奖励对策略的影响 |
| 实验五 | REINFORCE vs Baseline          | 梯度方差与样本效率  |

其中最值得深入研究的是实验五。

建议每种配置至少使用 5 个不同的随机种子，并记录：

- Episode Reward。
- 最近 50 个 Episode 的平均回报。
- Gradient Norm 和梯度方差。
- Policy Entropy。
- 达到平均回报 400 所需的环境交互步数。
- 不同随机种子之间的结果差异。

策略熵可以用来观察探索程度：

\[ H(\pi_\theta(\cdot|s)) = -\sum_a\pi_\theta(a|s) \log\pi_\theta(a|s) \]

PyTorch 中可以直接计算：

```python
entropy = dist.entropy()
```

需要说明的是，上面的代码采用了单 Episode 更新、128 维隐藏层、Adam 优化器和严格的折扣梯度形式，这些是为了教学而选择的配置，并不保证最优。我没有实际运行上述训练代码，因此具体收敛速度和实验结果需要通过运行验证。

## 十五、推荐学习资料

| 资料      | 推荐学习内容                            |
| -------------------------- | --------------------- |
| Sutton & Barto《Reinforcement Learning: An Introduction》第二版 | Chapter 13：Policy Gradient Methods                                                        |
| David Silver Reinforcement Learning Course                 | Lecture 7：Policy Gradient Methods                                                         |
| OpenAI Spinning Up                                         | Vanilla Policy Gradient                                                                   |
| Stanford CS234                                             | Policy Gradient、Actor-Critic                                                              |
| Williams 1992 原始论文                                         | Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning |

学习入口：

- [Sutton & Barto 强化学习教材](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)
- [David Silver 强化学习课程](https://www.davidsilver.uk/teaching/?utm_source=chatgpt.com)
- [OpenAI Spinning Up — Introduction to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html?utm_source=chatgpt.com)
- [OpenAI Spinning Up — Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html?utm_source=chatgpt.com)

## 十六、自测题

### **知识掌握测试**

**1. 为什么 REINFORCE 不需要对环境的状态转移函数求导？**

<input type="radio" id="id1">
<label for="1">因为环境一定是线性的</label><br>
<input type="radio" id="2">
<label for="2">因为环境转移概率不直接依赖策略参数 θ</label><br>
<input type="radio" id="3">
<label for="1">因为奖励恒定</label><br/><br/>

**2. 为什么使用 log πθ(a|s)，而不是直接使用 πθ(a|s)？**

<input type="radio" id="id4">
<label for="id4">为了利用 Log-Derivative Trick，将梯度写成可采样估计的期望</label><br>
<input type="radio" id="5">
<label for="5">为了让所有动作概率相等</label><br>
<input type="radio" id="6">
<label for="6">为了消除所有梯度方差</label><br><br>

**3. REINFORCE 中的 Gt 是什么？**

<input type="radio" id="7">
<label for="7">神经网络的预测值</label><br>
<input type="radio" value="8">
<label for="8">当前状态的即时奖励</label><br>
<input type="radio" value="9">
<label for="9">从当前时刻开始的实际折扣回报</label><br><br>

**4. 为什么减去与动作无关的 Baseline 不改变期望梯度？**

<input type="radio" id="10">
<label for="10">因为 Baseline 必须等于零</label><br>
<input type="radio" id="11">
<label for="11">因为 Score Function 的期望为零</label><br>
<input type="radio" id="12">
<label for="12">因为 Baseline 不参与前向计算</label><br><br>

**5. 标准 REINFORCE 与 Actor-Critic 的主要区别是什么？**

<input type="radio" value="13">
<label for="13">REINFORCE 不使用梯度</label><br>
<input type="radio" value="14">
<label for="14">Actor-Critic 可以使用 Critic 和 TD 估计进行更新</label><br>
<input type="radio" value="15">
<label for="15">Actor-Critic 不能处理随机策略</label><br>

## 十七、核心知识总结

整个 REINFORCE 算法可以浓缩为下面五个数学公式。

**1. 参数化策略**

\[ \pi_\theta(a|s)= \operatorname{softmax}(f_\theta(s))_a \]

**2. 优化目标**

\[ J(\theta)=\mathbb E_{\tau\sim\pi_\theta} [R(\tau)] \]

**3. Monte Carlo Return**

\[ G_t=r_{t+1}+\gamma G_{t+1} \]

**4. 策略梯度估计**

\[ \hat g= \sum_t\gamma^tG_t \nabla_\theta\log\pi_\theta(a_t|s_t) \]

**5. 用于神经网络反向传播的 Loss**

\[ \boxed{ L(\theta)=- \sum_t\gamma^tG_t \log\pi_\theta(a_t|s_t) } \]

REINFORCE 最核心的数学思想并不是神经网络，也不是 Monte Carlo，而是通过 **Log-Derivative Trick，将一个无法直接通过环境求导的期望奖励优化问题，转换成一个可以通过随机采样和神经网络反向传播解决的优化问题。**

掌握这一点，再学习 Actor-Critic、GAE、TRPO、PPO，以及大语言模型强化学习中的 GRPO，就会容易很多。
