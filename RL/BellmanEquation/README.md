# Bellman Equation

贝尔曼公式（Bellman Equation，也叫贝尔曼方程）是强化学习（Reinforcement Learning，RL）中最核心的数学公式之一。

强化学习中的很多经典算法，包括 Value Iteration、Policy Iteration、TD Learning、SARSA、Q-Learning、DQN，以及 Actor-Critic，都与贝尔曼方程有直接关系。

贝尔曼公式的核心思想其实并不复杂：

**一个状态的价值，等于当前行动带来的即时奖励，加上未来状态价值的折扣期望。**

下面按照直观理解、数学定义、公式推导、具体计算、工程实现的顺序来讲解。

## 一、直观理解贝尔曼公式

假设有一个机器人，需要从起点 A 移动到终点 D，到达终点时获得 100 的奖励，中间移动没有奖励。
![alt text](image0.png)

现在我们思考一个问题：机器人处于不同位置时，这些位置分别具有多大的价值？

假设机器人更希望尽快获得奖励，未来的奖励需要打折，折扣因子为：

\[ \gamma=0.9 \]

那么：

- D 是终止状态，之后没有奖励，所以 \(V(D)=0\)。
- C 距离获得奖励还有一步，所以 \(V(C)=100\)。
- B 距离获得奖励还有两步，所以 \(V(B)=0.9\times100=90\)。
- A 距离获得奖励还有三步，所以 \(V(A)=0.9\times90=81\)。

我们可以写出：

\[ V(C)=100+0.9V(D)=100 \]
\[ V(B)=0+0.9V(C)=90 \]
\[ V(A)=0+0.9V(B)=81 \]

观察这三个公式，它们都具有相同的结构：

\[ \boxed{V(s)=r+\gamma V(s')} \]

这就是贝尔曼方程在确定性环境下、给定行动的最简单形式。
其中，未来的价值通过递归关系，一步一步地向前传播。

## 二、理解贝尔曼公式之前的几个概念

### 2.1 强化学习的基本过程

![alt text](image1.png)
在时间步 \(t\)，智能体观察状态 \(S_t\)，选择动作 \(A_t\)，环境返回奖励 \(R\_{t+1}\)，并进入下一个状态 \(S\_{t+1}\)。

| 符号                |  含义                 |
| ------------------- | -------------------- |
| \(S_t\)           | 当前状态 State           |
| \(A_t\)           | 当前动作 Action          |
| \(R\_{t+1}\)      | 执行动作后获得的即时奖励 Reward |
| \(S\_{t+1}\)      | 下一个状态               |
| \(\gamma\)        | 折扣因子 Discount Factor |
| \(\pi(a\mid s)\)  | 在状态 s 下选择动作 a 的概率  |
| \(P(s'\mid s,a)\) | 状态转移概率               |

强化学习的目标不是让每一步的 Reward 最大，而是让长期累计奖励的期望最大。

### 2.2 Return（累计回报

假设智能体在时间 \(t\) 之后获得了一系列奖励：

\[ R\_{t+1},R\_{t+2},R\_{t+3},\ldots \]

我们定义累计折扣回报 Return：
\[ \boxed{ G_t=\sum\_{k=0}^{\infty}\gamma^kR\_{t+k+1} } \]

展开就是：

\[ G_t=R\_{t+1}+\gamma R\_{t+2} +\gamma^2R\_{t+3}+\cdots \]

注意 Reward 和 Return 的区别：

- **Reward**：某一步获得的即时奖励。
- **Return**：从当前时刻开始，未来所有奖励经过折扣后的总和。

### 2.3 为什么需要折扣因子 γ？

通常：

\[ 0\leq\gamma<1 \]

折扣因子主要有三个作用：控制智能体对未来奖励的重视程度，在有界奖励的无限时间任务中保证累计回报收敛，以及在一定条件下保证贝尔曼迭代收敛。

下面可以调整折扣因子，观察未来奖励的价值变化。

![alt text](image2.png)
假设未来某一步获得 100 奖励，其他步骤奖励为 0。

当 γ = 0 时，智能体只关心即时奖励。
当 γ 接近 1 时，智能体更关心长期奖励。
当 γ = 1 时，不对未来奖励进行折扣，通常可以用于满足适当终止条件的有限回合任务。

## 三、贝尔曼公式的数学推导

这是理解整个贝尔曼方程最关键的部分。

### 3.1 Return 的递归关系

根据 Return 的定义：

\[ G_t=R\_{t+1}+\gamma R\_{t+2} +\gamma^2R\_{t+3}+\cdots \]

我们将第一个奖励单独提取出来：

\[ G_t=R\_{t+1}+ \gamma\left( R\_{t+2}+\gamma R\_{t+3} +\gamma^2R\_{t+4}+\cdots \right) \]

而括号里面的内容正好是：

\[ G\_{t+1}=R\_{t+2}+\gamma R\_{t+3} +\gamma^2R\_{t+4}+\cdots \]

所以：

\[ \boxed{G_t=R\_{t+1}+\gamma G\_{t+1}} \]

![alt text](image3.png)
这个公式还不是完整的贝尔曼方程，但它是贝尔曼方程的数学基础。
它将一个无限时间序列的求和问题，转换成了一个递归问题。

如果你熟悉编程，可以把它理解为：

```python
def G(t):
    if t == T:
        return 0

    return rewards[t] + gamma * G(t + 1)
```

这里假设 `rewards[t]` 表示时间 t 执行动作后获得的奖励。

### 3.2 从 Return 到 Value Function

在真实的强化学习环境中，同一个状态可能有不同的未来。

例如机器人在状态 A，可以向左走，也可以向右走；即使选择了同一个动作，环境也可能产生不同的结果。

因此 \(G_t\) 是一个随机变量。

我们不能简单地用某一次经历的 Return 来衡量一个状态的价值，而是需要计算数学期望。

定义状态价值函数（State Value Function）：

\[ \boxed{ V^\pi(s)=\mathbb E\_\pi[G_t\mid S_t=s] } \]

它的含义是：

从状态 s 出发，之后始终按照策略 π 行动，所能获得的累计折扣回报的期望。

将之前推导的 Return 递归公式代入：

\[ V^\pi(s)= \mathbb E\_\pi[ R\_{t+1}+\gamma G\_{t+1} \mid S_t=s ] \]

利用期望的线性性质，以及马尔可夫性质：

\[ \begin{aligned} V^\pi(s) &=\mathbb E\_\pi[ R\_{t+1}+\gamma \mathbb E\_\pi[G\_{t+1}\mid S\_{t+1}] \mid S_t=s ] \end{aligned} \]

因为：

\[ V^\pi(S\_{t+1})= \mathbb E\_\pi[G\_{t+1}\mid S\_{t+1}] \]

所以最终得到：

\[ \boxed{ V^\pi(s)= \mathbb E\_\pi[ R\_{t+1}+\gamma V^\pi(S\_{t+1}) \mid S_t=s ] } \]

**这就是状态价值函数的贝尔曼期望方程（Bellman Expectation Equation）。**

推导过程可以总结为：

\[ \begin{aligned} G_t&=R\_{t+1}+\gamma G\_{t+1}\\\\[8pt] V^\pi(s)&=\mathbb E\_\pi[G_t\mid S_t=s]\\\\[8pt] &\Downarrow\\\\[8pt] V^\pi(s)&=\mathbb E\_\pi[ R\_{t+1}+\gamma V^\pi(S\_{t+1}) \mid S_t=s] \end{aligned} \]

## 四、贝尔曼期望方程的完整形式

前面的公式使用了数学期望符号。为了真正理解如何进行计算，我们需要将数学期望展开。

\[ \boxed{ V^\pi(s)= \sum_a\pi(a\mid s) \sum\_{s',r}p(s',r\mid s,a) [r+\gamma V^\pi(s')] } \]

这是状态价值函数贝尔曼期望方程的完整形式。

看起来比较复杂，但实际上只有两层概率加权。
![alt text](image4.png)

第一层：

\[ \sum_a\pi(a\mid s) \]

表示智能体可能选择不同的动作，每个动作有不同的选择概率。

第二层：

\[ \sum\_{s',r}p(s',r\mid s,a) \]

表示执行一个动作之后，环境可能产生不同的下一个状态和奖励。

最里面：

\[ r+\gamma V^\pi(s') \]

表示某一种结果所对应的即时奖励和未来价值之和。

### 4.1 具体数值计算

假设机器人处于状态 S，有两个动作：

- 向左走：概率为 0.4。
- 向右走：概率为 0.6。

环境本身也存在随机性。
![alt text](image5.png)
假设折扣因子 γ = 0.9。

首先计算向左走的价值：

\[ \begin{aligned} Q^\pi(S,\text{left}) &=0.8(2+0.9\times10)\\\ &\quad+0.2(-1+0.9\times4)\\\ &=0.8\times11+0.2\times2.6\\\ &=9.32 \end{aligned} \]

然后计算向右走的价值：

\[ \begin{aligned} Q^\pi(S,\text{right}) &=0.7(5+0.9\times8)\\\ &\quad+0.3(0+0.9\times3)\\\ &=0.7\times12.2+0.3\times2.7\\\ &=9.35 \end{aligned} \]

最后按照策略的动作选择概率进行加权：

\[ \begin{aligned} V^\pi(S) &=0.4\times9.32+0.6\times9.35\\\ &=\boxed{9.338} \end{aligned} \]

整个计算过程，就是贝尔曼期望方程的实际执行过程。

## 五、V 函数与 Q 函数的区别

强化学习中有两个非常重要的价值函数。

### 5.1 State Value Function（V 函数）

\[ V^\pi(s)=\mathbb E\_\pi[G_t\mid S_t=s] \]

衡量的是：**处于某个状态有多好。**

### 5.2 Action Value Function（Q 函数）

\[ Q^\pi(s,a)= \mathbb E\_\pi[G_t\mid S_t=s,A_t=a] \]

衡量的是：**在某个状态下，先执行指定动作，之后按照策略 π 行动，有多好。**
![alt text](image6.png)

两者之间存在一个非常重要的关系：

\[ \boxed{ V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a) } \]

也就是说，V 函数是 Q 函数在策略 π 下的加权平均值。

### 5.3 Q 函数的贝尔曼期望方程

从 Q 函数的定义出发：

\[ Q^\pi(s,a)= \mathbb E\_\pi[ R\_{t+1}+\gamma G\_{t+1} \mid S_t=s,A_t=a ] \]

得到：

\[ \boxed{ Q^\pi(s,a)= \mathbb E\_\pi[ R\_{t+1}+\gamma Q^\pi(S\_{t+1},A\_{t+1}) \mid S_t=s,A_t=a ] } \]

将期望展开：

\[ \boxed{ \begin{aligned} Q^\pi(s,a) =&\sum\_{s',r}p(s',r\mid s,a)\\\ &\left[ r+\gamma\sum\_{a'}\pi(a'\mid s') Q^\pi(s',a') \right] \end{aligned} } \]

也可以写成：

\[ Q^\pi(s,a)= \sum\_{s',r}p(s',r\mid s,a) [r+\gamma V^\pi(s')] \]

因此 V 函数和 Q 函数实际上是相互关联的。

## 六、贝尔曼最优方程（Bellman Optimality Equation）

前面讲解的贝尔曼期望方程有一个前提：**策略 π 已经确定。**

例如向左走的概率是 0.4，向右走的概率是 0.6。

它解决的是 Policy Evaluation（策略评估）问题，即评估一个策略究竟有多好。

但强化学习真正的目标，是找到最优策略。

因此我们定义最优状态价值函数：

$$[ V^*(s)=\max_\pi V^\pi(s) ]$$

以及最优动作价值函数：

$$[ Q^*(s,a)=\max_\pi Q^\pi(s,a) ]$$

### 6.1 V 函数的贝尔曼最优方程

如果智能体总是选择价值最大的动作，那么：

$$[ V^*(s)=\max_a Q^*(s,a) ]$$

进一步展开：

$$ \boxed{ V^*(s)= \max_a \sum_{s',r}p(s',r\mid s,a) [r+\gamma V^*(s')] }$$

注意这里不再对动作进行策略概率加权，而是直接选择最优动作。

### 6.2 Q 函数的贝尔曼最优方程

这是 Q-Learning 和 DQN 的理论基础。

$$\boxed{ Q^*(s,a)= \mathbb E[ R\_{t+1}+\gamma \max_{a'}Q^*(S\_{t+1},a') \mid S_t=s,A_t=a ] }$$

完整形式：

$$\boxed{ Q^*(s,a)= \sum_{s',r}p(s',r\mid s,a) \left[ r+\gamma\max\_{a'}Q^*(s',a') \right] }$$

理解这个公式时，需要特别注意：

当前动作 a 已经确定，max 操作发生在下一个状态 \\(s'\\) 的动作选择上。

### 6.3 期望方程与最优方程的区别

![alt text](image7.png)

| 对比       | 贝尔曼期望方程 | 贝尔曼最优方程     |
| ---------- | -------------- | ---------- |
| 目标        | 评估已有策略 | 求最优价值 |
| 动作选择    | 概率加权     | max       |
| 是否依赖指定策略 π | 是 | 否 |
| 计算结果    | \(V^\pi,Q^\pi\)  | $$V^*,Q^*$$ |
| 相关算法    | Policy Evaluation、SARSA | Value Iteration、Q-Learning、DQN |

## 七、如何利用贝尔曼公式求解价值函数？

这里有一个非常关键的问题。

贝尔曼方程是：

\[ V(s)=r+\gamma V(s') \]

但是我们既不知道 \(V(s)\)，也不知道 \(V(s')\)，怎么计算呢？

答案是：**迭代求解（Iterative Solution）。**

一开始可以将所有状态的价值初始化为 0，然后不断利用贝尔曼公式更新。

仍然使用之前的例子：

\[ A\rightarrow B\rightarrow C\rightarrow D \]

进入 D 时获得 100 奖励，γ = 0.9。

初始化：

\[ V_0(A)=V_0(B)=V_0(C)=V_0(D)=0 \]

第一次迭代：

\[ \begin{aligned} V_1(A)&=0+0.9V_0(B)=0\\\ V_1(B)&=0+0.9V_0(C)=0\\\ V_1(C)&=100+0.9V_0(D)=100 \end{aligned} \]

第二次迭代：

\[ \begin{aligned} V_2(A)&=0+0.9V_1(B)=0\\\ V_2(B)&=0+0.9V_1(C)=90\\\ V_2(C)&=100 \end{aligned} \]

第三次迭代：

\[ \begin{aligned} V_3(A)&=0+0.9V_2(B)=81\\\ V_3(B)&=90\\\ V_3(C)&=100 \end{aligned} \]

### 7.1 交互实验：价值如何向前传播

点击下面的“下一次迭代”，观察终点奖励是如何逐步传播到前面的状态的。

![image](./image8.png)

这个过程非常重要，因为它展示了强化学习中的一个核心机制：

**智能体不需要一开始就知道所有状态的真实价值，可以通过不断更新估计值，使奖励信息逐渐传播到之前的状态。**

### 7.2 Python 实现

下面是一个不依赖任何机器学习框架的简单实现。

```python
import numpy as np

gamma = 0.9

# A=0, B=1, C=2, D=3
V = np.zeros(4)

transitions = {
    0: (1, 0),
    1: (2, 0),
    2: (3, 100)
}

for k in range(5):

    new_V = V.copy()

    for s, (next_s, reward) in transitions.items():

        # Bellman Equation
        new_V[s] = reward + gamma * V[next_s]

    V = new_V

    print(f"Iteration {k + 1}: {V}")
```

输出：

```Plain Text
Iteration 1: [ 0.  0. 100.  0.]
Iteration 2: [ 0. 90. 100.  0.]
Iteration 3: [81. 90. 100.  0.]
Iteration 4: [81. 90. 100.  0.]
Iteration 5: [81. 90. 100.  0.]
```

这里使用 `new_V`，是为了保证同一轮迭代中的所有计算都基于上一轮的价值，即同步更新。

## 八、为什么贝尔曼迭代能够收敛？

这一部分涉及贝尔曼方程更深层次的数学原理。

我们可以定义一个贝尔曼算子（Bellman Operator）：

\[ (T^\pi V)(s)= \mathbb E\_\pi[r+\gamma V(s')\mid s] \]

那么价值更新可以写成：

\[ V\_{k+1}=T^\pi V_k \]

真实的价值函数满足：

\[ V^\pi=T^\pi V^\pi \]

这在数学上叫作不动点（Fixed Point）。

### 8.1 压缩映射（Contraction Mapping）

对于两个不同的价值函数 V 和 U：

\[ \begin{aligned} &|(T^\pi V)(s)-(T^\pi U)(s)|\\\ &=\gamma\left| \mathbb E\_\pi[V(s')-U(s')\mid s] \right|\\\ &\leq\gamma\\|V-U\\|\_\infty \end{aligned} \]

因此：

\[ \boxed{ \\|T^\pi V-T^\pi U\\|\_\infty \leq\gamma\\|V-U\\|_\infty } \]

当 γ 小于 1 时，每次应用贝尔曼算子，两个价值函数之间的最大距离至少按 γ 的比例缩小。

因此：

\[ \\||V_k-V^\pi||\infty \leq\gamma^k||V_0-V^\pi||\\_\infty \]

![alt text](image9.png)

假设初始最大误差为 100，展示理论误差上界，而不是某个具体环境的实际误差。

这说明在有限状态、奖励有界、γ 小于 1 等标准条件下：

1. 贝尔曼算子具有唯一的不动点。
2. 从任意有限初始价值开始迭代，最终都会收敛到真实价值函数。
3. γ 越接近 1，理论上的最坏情况收敛速度越慢。

贝尔曼最优算子也具有类似的压缩映射性质。

不过，这个收敛结论不能直接推广到所有使用神经网络的强化学习算法。

## 九、贝尔曼公式如何演化为 Q-Learning？

前面讲解的贝尔曼方程有一个实际问题：完整计算需要知道环境的状态转移概率。

\[ p(s',r\mid s,a) \]

但是在真实环境中，我们往往不知道这个概率。

例如一个机器人并不知道执行某个动作之后，各种结果发生的概率分别是多少。

它只能通过与环境交互，获得一条经验：

\[ (s,a,r,s') \]

那么如何学习？

### 9.1 从数学期望变成采样估计

贝尔曼最优方程：

\[ Q^*(s,a)= \mathbb E[r+\gamma\max\_{a'}Q^*(s',a')] \]

既然无法直接计算期望，我们就使用一次实际交互的结果，构造一个目标值（Target）：

\[ \boxed{ y=r+\gamma\max\_{a'}Q(s',a') } \]

然后计算当前预测值与目标值的差：

\[ \delta=y-Q(s,a) \]

展开：

\[ \boxed{ \delta=r+\gamma\max\_{a'}Q(s',a')-Q(s,a) } \]

这个 δ 就是 TD Error（Temporal Difference Error，时序差分误差）。

我们利用这个误差更新 Q 函数：

\[ Q(s,a)\leftarrow Q(s,a)+\alpha\delta \]

最终得到：

\[ \boxed{ \begin{aligned} Q(s,a)\leftarrow Q(s,a)+\alpha \big[ &r+\gamma\max\_{a'}Q(s',a')\\\ &-Q(s,a) \big] \end{aligned} } \]

**这就是 Q-Learning 的核心更新公式。**

其中 α 是学习率。

### 9.2 交互实验：一次 Q-Learning 更新

假设机器人当前执行某个动作，Q 值为 4，获得即时奖励 2，下一个状态的最大 Q 值为 10。

![image](./image10.png)
这个过程与监督学习有一定的相似性。

我们有一个 Prediction 和一个 Target，然后根据误差不断更新。

但是强化学习有一个非常特殊的地方：**Target 本身也是由当前价值估计计算出来的，并不是一个固定的真实标签。**

这种利用已有估计值来更新另一个估计值的方法，称为 Bootstrapping（自举）。

## 十、贝尔曼公式与 DQN 神经网络的关系

进一步从神经网络训练的角度理解贝尔曼公式。
在传统 Q-Learning 中，我们使用一个 Q-Table 存储所有状态和动作的价值。
但是如果状态空间非常大，例如图像、机器人传感器数据等，就无法使用一个简单的表格存储。

于是我们使用神经网络：

\[ Q\_\theta(s,a) \]

其中 θ 是神经网络的参数。
![alt text](image11.png)

### 10.1 DQN 的 Prediction

\[ \hat y=Q\_\theta(s,a) \]

这是神经网络对当前状态和动作的价值预测。

### 10.2 DQN 的 Target

根据贝尔曼最优方程：

\[ \boxed{ y=r+\gamma(1-d) \max\_{a'}Q\_{\theta^-}(s',a') } \]

其中：

- θ 是正在训练的 Q-Network 参数。
- θ⁻ 是 Target Network 参数。
- d 表示是否真正到达终止状态，终止时为 1，否则为 0。

### 10.3 DQN 的 Loss Function

可以使用均方误差：

\[ \boxed{ L(\theta)= \mathbb E\left[ \left( r+\gamma(1-d)\max\_{a'}Q\_{\theta^-}(s',a') -Q\_\theta(s,a) \right)^2 \right] } \]

实际工程中也常用 Huber Loss。

然后通过 Backpropagation 更新神经网络参数：

\[ \theta\leftarrow \theta-\eta\nabla\_\theta L(\theta) \]

### 10.4 PyTorch 核心实现

```python
import torch
import torch.nn.functional as F

gamma = 0.99

# 从 Replay Buffer 中采样一个 batch
# states:      [batch_size, state_dim]
# actions:     [batch_size]
# rewards:     [batch_size]
# next_states: [batch_size]
# terminated:  [batch_size]

# 1. Prediction
q_values = q_network(states)

q_pred = q_values.gather(
    dim=1,
    index=actions.long().unsqueeze(1)
).squeeze(1)

# 2. Bellman Target
with torch.no_grad():

    next_q_values = target_network(next_states)

    max_next_q = next_q_values.max(dim=1).values

    q_target = (
        rewards
        + gamma * (1 - terminated.float()) * max_next_q
    )

# 3. Loss
loss = F.mse_loss(q_pred, q_target)

# 4. Backpropagation
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

这段代码中最核心的就是：

```python
q_target = (
    rewards
    + gamma * (1 - terminated.float()) * max_next_q
)
```

它实际上就是贝尔曼最优方程的采样形式。

这里展示的是 DQN 的单次训练更新核心代码，不是完整的可运行 DQN 程序；完整程序还需要环境交互、Replay Buffer、探索策略以及 Target Network 的定期更新。

## **10.5 与普通监督学习的对比**

| 对比项       | 普通监督学习      | DQN 强化学习  |
| ----------- | ------------------- | ---------------- |
| 输入            | 样本 x                | 状态 s        |
| 模型输出        | 分类或预测结果       | 动作价值 Q     |
| Target 来源     | 数据集中的真实标签     | 贝尔曼公式构造 |
| Target 是否固定 | 通常固定            | 随目标网络更新而变化 |
| Loss            | Cross Entropy、MSE 等 | MSE、Huber Loss 等 |
| 参数更新        | Backpropagation    | Backpropagation  |
| 数据来源        | 已有数据集          | 智能体与环境交互 |

从神经网络训练的角度来看，DQN 可以理解为利用环境经验和贝尔曼方程不断构造训练标签，然后进行回归学习。

## 十一、贝尔曼方程在不同强化学习算法中的作用

![alt text](image12.png)

| 算法 | 核心价值更新目标 |
| --------------------- | ---------------------------- |
| TD(0)                 | \(r+\gamma V(s')\)           |
| SARSA                 | \(r+\gamma Q(s',a')\)      |
| Q-Learning            | \(r+\gamma\max\_{a'}Q(s',a')\)  |
| DQN                   | \(r+\gamma\max\_{a'}Q\_{\theta^-}(s',a')\) |
| Actor-Critic（常见一步 TD） | \(r+\gamma V\_\phi(s')\) |

以上公式在终止状态需要将未来价值项置零。

你以后学习这些算法时会发现，它们的很多差异实际上在于：

- 如何估计未来状态的价值。
- 如何选择未来的动作。
- 如何构造 Target。
- 如何更新价值函数或者策略函数。

## 十二、推荐动手实验：Grid World

你之前希望通过自己编写代码、做实验的方式学习强化学习。我建议学习完贝尔曼公式之后，先不要急于学习 DQN、PPO 或 GRPO，而是自己实现一个 Grid World 环境。

例如一个 5×5 的网格世界。

![image](./image13.png)

这个实验采用的是贝尔曼最优方程：

\[ V\_{k+1}(s)= \max_a[r(s,a)+\gamma V_k(s')] \]

建议按照下面的顺序完成几个工程实验：

| 阶段 | 实验项目                      | 学习目标            |
| -- | ------------------------------ | ------------------- |
| 1  | Python 实现线性状态链           | 理解贝尔曼递归       |
| 2  | Grid World + Policy Evaluation | 理解期望方程            |
| 3  | Grid World + Value Iteration   | 理解最优方程             |
| 4  | Grid World + TD Learning       | 理解采样与 Bootstrapping |
| 5  | Grid World + Q-Learning        | 理解 TD Error 和动作价值  |
| 6  | PyTorch + DQN + CartPole       | 理解神经网络价值逼近    |

前五个实验完全可以使用 CPU 和 NumPy 完成，不需要 GPU，也不需要大量训练数据。

## 十三、总结：最需要掌握的四个贝尔曼方程

**1. 状态价值贝尔曼期望方程**

\[ V^\pi(s)= \mathbb E\_\pi[r+\gamma V^\pi(s')\mid s] \]

**2. 动作价值贝尔曼期望方程**

\[ Q^\pi(s,a)= \mathbb E\_\pi[r+\gamma Q^\pi(s',a')\mid s,a] \]

**3. 状态价值贝尔曼最优方程**

\[ V^*(s)= \max_a\mathbb E[r+\gamma V^*(s')\mid s,a] \]

**4. 动作价值贝尔曼最优方程**

\[ Q^*(s,a)= \mathbb E[r+\gamma\max\_{a'}Q^*(s',a')\mid s,a] \]

这四个公式背后其实是同一个思想：

\[ \boxed{ \text{当前价值} = \text{即时奖励} + \text{折扣后的未来价值期望} } \]

贝尔曼方程最伟大的地方，是它把一个长期、复杂的序列决策问题，分解成了一个个局部的、可以递归计算的子问题。

它建立了一条从数学定义到强化学习工程实现的完整路径：
![alt text](image16.png)