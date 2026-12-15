# MC and TD

强化学习中的 **MC（Monte Carlo，蒙特卡洛方法）** 和 **TD（Temporal Difference，时序差分方法）** 是两种非常重要的价值函数学习方法。

之前我们学习过贝尔曼公式、贝尔曼迭代算法。MC 和 TD 正是在不知道环境完整数学模型的情况下，通过与环境交互、获取实际经验来估计价值函数的方法。

理解 MC 和 TD，是后续学习 SARSA、Q-Learning、DQN、Actor-Critic、PPO 等强化学习算法的重要基础。

下面从直观理解、数学原理、公式推导、具体计算过程以及 Python 实验几个方面来讲解。

## 一、MC 和 TD 在强化学习中的位置

强化学习中，经典的价值函数学习方法主要有三类：

| 特征 | DP 动态规划 | MC 蒙特卡洛 | TD 时序差分 |
| --- | --- | --- | --- |
| 英文名称 | Dynamic Programming | Monte Carlo | Temporal Difference |
| 是否需要知道环境模型 | 是 | 否 | 否 |
| 是否通过实际采样学习 | 否（经典DP） | 是 | 是 |
| 是否需要等待一轮结束 | 否 | 通常需要 | 不需要 |
| 是否使用其他状态的价值估计 | 是 | 否 | 是 |
| 是否使用 Bootstrapping | 是 | 否 | 是 |
| 典型算法 | Value Iteration | MC Control | SARSA、Q-Learning |

可以用下面的关系来理解：

```text
         DP（动态规划）
         使用价值估计更新价值估计
                │
                │ Bootstrapping
                │
                ▼
         TD（时序差分）
                ▲
                │ Sampling
                │
         MC（蒙特卡洛）
         使用实际采样经验
```

**TD 可以理解为结合了 MC 的采样思想和 DP 的自举（Bootstrapping）思想。**

## 二、MC 和 TD 要解决什么问题？

### 2.1 状态价值函数

假设智能体按照策略 \(\pi\) 在环境中行动。

我们想知道，处于状态 \(s\) 时，未来能够获得多少奖励。

状态价值函数定义为：

\[
V_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
\]

其中：

\[
G_t=R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\]

这里：

| 符号 | 含义 |
| --- | --- |
| \(S_t\) | 时刻 \(t\) 的状态 |
| \(R_{t+1}\) | 执行动作后获得的奖励 |
| \(G_t\) | 从时刻 \(t\) 开始的累计折扣奖励 |
| \(\gamma\) | 折扣因子，通常在 0 到 1 之间 |
| \(\pi\) | 智能体采用的策略 |
| \(V_\pi(s)\) | 状态 \(s\) 的真实期望价值 |
| \(V(s)\) | 算法当前对真实价值的估计 |

问题在于，我们通常不知道：

- 环境的状态转移概率；
- 未来会获得什么奖励；
- 不同状态的真实价值是多少。

因此，我们只能让智能体不断与环境交互，通过获得的经验来估计 \(V_\pi(s)\)。

MC 和 TD 的区别，主要在于**如何利用这些经验来更新价值函数**。

## 三、MC 和 TD 的直观理解

假设有一个非常简单的游戏，智能体需要从 A 走到终点。

```text
       +0          +0          +10
  A ────────► B ────────► C ────────► 终点
```

假设：

\[
\gamma=1
\]

那么真实状态价值为：

\[
V_\pi(A)=10
\]

\[
V_\pi(B)=10
\]

\[
V_\pi(C)=10
\]

但是智能体刚开始并不知道这些信息。

初始化：

\[
V(A)=V(B)=V(C)=0
\]

### 3.1 MC 的学习思想

MC 的思想是：

**先把整个游戏玩完，然后根据实际获得的累计奖励，回过头来评价之前经历的每一个状态。**

第一次游戏结束：

```text
A → B → C → 终点
    0   0    10
```

回头计算：

\[
G(A)=0+0+10=10
\]

\[
G(B)=0+10=10
\]

\[
G(C)=10
\]

于是 MC 知道，这次经历中：

- A 带来了累计奖励 10；
- B 带来了累计奖励 10；
- C 带来了累计奖励 10。

如果使用样本平均法，第一次游戏结束后就可以得到：

\[
V(A)=10,\quad V(B)=10,\quad V(C)=10
\]

当然，在随机环境中，一次游戏的结果并不一定代表真实价值，需要反复采样取平均。

### 3.2 TD 的学习思想

TD 不需要等待游戏结束。

它的思想是：

**每走一步，就利用当前获得的奖励和下一个状态的价值估计，更新当前状态的价值。**

例如从 A 到 B：

\[
V(A)\leftarrow R+\gamma V(B)
\]

从 B 到 C：

\[
V(B)\leftarrow R+\gamma V(C)
\]

从 C 到终点：

\[
V(C)\leftarrow R+\gamma V(\text{终点})
\]

为了直观演示，暂时假设学习率为 1。

第一次游戏：

```text
A → B：V(A) = 0 + 0 = 0
B → C：V(B) = 0 + 0 = 0
C → 终点：V(C) = 10 + 0 = 10
```

第二次游戏：

```text
A → B：V(A) = 0 + 0 = 0
B → C：V(B) = 0 + 10 = 10
C → 终点：V(C) = 10 + 0 = 10
```

第三次游戏：

```text
A → B：V(A) = 0 + 10 = 10
B → C：V(B) = 0 + 10 = 10
C → 终点：V(C) = 10 + 0 = 10
```

价值变化如下：

| 游戏轮数 | MC：V(A) | MC：V(B) | MC：V(C) | TD：V(A) | TD：V(B) | TD：V(C) |
|---|---:|---:|---:|---:|---:|---:|
| 初始化 | 0 | 0 | 0 | 0 | 0 | 0 |
| 第1轮 | 10 | 10 | 10 | 0 | 0 | 10 |
| 第2轮 | 10 | 10 | 10 | 0 | 10 | 10 |
| 第3轮 | 10 | 10 | 10 | 10 | 10 | 10 |

你会发现，TD 的价值是从终点向前逐渐传播的。

```text
第1轮： A(0)    B(0)    C(10)

第2轮： A(0)    B(10)   C(10)

第3轮： A(10)   B(10)   C(10)
```

这个过程叫作 **Value Propagation（价值传播）**。

注意，这只是为了展示两种算法的区别而设计的确定性环境，并不意味着 MC 在一般环境中一定比 TD 学习得快。

## 四、MC 算法的数学原理

### 4.1 MC 的本质：使用样本平均值估计数学期望

根据价值函数的定义：

\[
V_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
\]

假设我们多次访问状态 \(s\)，并且分别获得了以下累计奖励：

\[
G^{(1)},G^{(2)},G^{(3)},\ldots,G^{(N)}
\]

那么我们可以使用样本平均值来估计真实的数学期望：

\[
\boxed{
V_N(s)=\frac{1}{N}\sum_{i=1}^{N}G^{(i)}
}
\]

例如，某个状态经历了五次游戏：

| 游戏轮次 | 从该状态开始的累计奖励 |
|---|---:|
| 第1次 | 10 |
| 第2次 | 20 |
| 第3次 | -5 |
| 第4次 | 15 |
| 第5次 | 10 |

那么：

\[
V_5(s)=\frac{10+20-5+15+10}{5}=10
\]

根据大数定律，在固定策略、适当的采样条件以及回报期望存在的情况下，随着样本数量增加：

\[
\frac{1}{N}\sum_{i=1}^{N}G^{(i)}
\longrightarrow
\mathbb{E}_\pi[G_t\mid S_t=s]
\]

也就是：

\[
V_N(s)\longrightarrow V_\pi(s)
\]

这就是 MC 算法背后的基本数学原理。

### 4.2 MC 增量更新公式推导

如果每次都保存所有历史累计奖励，然后重新计算平均值，会浪费存储空间和计算资源。

我们希望使用增量更新方法。

假设已经有 \(n\) 个样本：

\[
V_n(s)=\frac{1}{n}\sum_{i=1}^{n}G^{(i)}
\]

现在获得第 \(n+1\) 个样本：

\[
V_{n+1}(s)=\frac{1}{n+1}
\sum_{i=1}^{n+1}G^{(i)}
\]

将最后一项单独拿出来：

\[
=\frac{1}{n+1}
\left(
\sum_{i=1}^{n}G^{(i)}+G^{(n+1)}
\right)
\]

由于：

\[
\sum_{i=1}^{n}G^{(i)}=nV_n(s)
\]

代入：

\[
V_{n+1}(s)=
\frac{nV_n(s)+G^{(n+1)}}{n+1}
\]

整理：

\[
=\frac{(n+1)V_n(s)-V_n(s)+G^{(n+1)}}{n+1}
\]

最终得到：

\[
\boxed{
V_{n+1}(s)=V_n(s)+
\frac{1}{n+1}
\left[G^{(n+1)}-V_n(s)\right]
}
\]

这个公式与之前学习 Multi-Armed Bandit 时的增量更新公式几乎完全一样。

在 Multi-Armed Bandit 中，学习目标是实际奖励 \(R\)；在 MC 中，学习目标是累计奖励 \(G\)。

更一般地，我们可以把更新步长写成学习率 \(\alpha\)：

\[
\boxed{
V(S_t)\leftarrow V(S_t)+
\alpha[G_t-V(S_t)]
}
\]

这就是 MC 的核心更新公式。

当 \(\alpha=1/N(s)\) 时，它对应样本平均法；当 \(\alpha\) 是固定常数时，它相当于对近期经验赋予更大的权重。

### 4.3 如何理解 MC 更新公式？

\[
V(S_t)\leftarrow
V(S_t)+\alpha
\underbrace{[G_t-V(S_t)]}_{\text{预测误差}}
\]

假设：

\[
V(S_t)=6
\]

实际游戏结束后获得：

\[
G_t=10
\]

学习率：

\[
\alpha=0.1
\]

那么：

\[
V(S_t)\leftarrow6+0.1(10-6)
\]

\[
=6.4
\]

这意味着原来的价值预测是 6，而实际获得的回报是 10，因此将预测值向实际结果移动一点。

整个强化学习中，很多价值学习算法都遵循这样的基本形式：

\[
\boxed{
新估计=旧估计+学习率\times(目标值-旧估计)
}
\]

不同算法的核心区别，往往就是**目标值是如何计算出来的**。

### 4.4 First-Visit MC 和 Every-Visit MC

一轮游戏中可能多次经过同一个状态。

例如：

```text
A → B → A → C → 终点
```

状态 A 出现了两次。

MC 有两种处理方式：

| 方法 | 更新方式 |
|---|---|
| First-Visit MC | 每轮只使用第一次访问该状态所对应的回报 |
| Every-Visit MC | 每次访问该状态都使用对应的回报进行更新 |

在标准的有限回合任务和适当条件下，两种方法都可以收敛到真实价值函数。

## 五、TD 算法的数学原理

TD 的数学基础主要来自贝尔曼公式。

### 5.1 从累计奖励公式开始推导

累计奖励：

\[
G_t=R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\]

提取 \(\gamma\)：

\[
G_t=R_{t+1}+
\gamma(R_{t+2}+\gamma R_{t+3}+\cdots)
\]

括号中的部分就是 \(G_{t+1}\)。

所以：

\[
\boxed{
G_t=R_{t+1}+\gamma G_{t+1}
}
\]

代入状态价值函数：

\[
V_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]
\]

得到：

\[
V_\pi(s)=
\mathbb{E}_\pi[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s]
\]

根据条件期望的性质，以及马尔可夫性质：

\[
\boxed{
V_\pi(s)=
\mathbb{E}_\pi[
R_{t+1}+\gamma V_\pi(S_{t+1})
\mid S_t=s]
}
\]

这就是贝尔曼期望方程。

它告诉我们：

**当前状态的价值等于即时奖励加上下一个状态的折扣价值的数学期望。**

### 5.2 从贝尔曼公式到 TD 算法

贝尔曼期望方程的完整形式为：

\[
V_\pi(s)=
\sum_a\pi(a\mid s)
\sum_{s',r}p(s',r\mid s,a)
[r+\gamma V_\pi(s')]
\]

如果我们知道环境的状态转移概率 \(p(s',r\mid s,a)\)，就可以直接使用动态规划进行计算。

但是在强化学习中，通常不知道这些概率。

TD 的做法是：

既然不知道所有可能的状态转移及其概率，那么就实际执行一次动作，从环境中采样一个结果。

获得：

\[
(S_t,A_t,R_{t+1},S_{t+1})
\]

使用实际采样的：

\[
R_{t+1}+\gamma V(S_{t+1})
\]

作为当前状态价值的学习目标。

这个目标称为 **TD Target（TD 目标值）**。

\[
\boxed{
y_t^{TD}=R_{t+1}+\gamma V(S_{t+1})
}
\]

然后采用增量更新方法：

\[
V(S_t)\leftarrow V(S_t)+
\alpha[y_t^{TD}-V(S_t)]
\]

代入 TD Target：

\[
\boxed{
V(S_t)\leftarrow V(S_t)+
\alpha[
R_{t+1}+\gamma V(S_{t+1})-V(S_t)
]
}
\]

这就是最基础的 **TD(0) 算法**。

### 5.3 TD Error（时序差分误差）

定义：

\[
\boxed{
\delta_t=
R_{t+1}+\gamma V(S_{t+1})-V(S_t)
}
\]

这个 \(\delta_t\) 被称为 TD Error。

因此 TD 更新公式可以简化为：

\[
\boxed{
V(S_t)\leftarrow V(S_t)+\alpha\delta_t
}
\]

TD Error 在现代强化学习中非常重要，后面的 Q-Learning、DQN、Actor-Critic 等算法都会使用类似的思想。

假设：

\[
V(A)=5
\]

\[
V(B)=8
\]

智能体从 A 到 B，获得奖励：

\[
R=2
\]

折扣因子：

\[
\gamma=0.9
\]

学习率：

\[
\alpha=0.1
\]

首先计算 TD Target：

\[
y^{TD}=2+0.9\times8=9.2
\]

计算 TD Error：

\[
\delta=9.2-5=4.2
\]

更新：

\[
V(A)\leftarrow5+0.1\times4.2
\]

\[
\boxed{V(A)=5.42}
\]

整个过程不需要知道最终游戏结果，也不需要知道环境的状态转移概率。

## 六、如何深入理解 TD 的 Bootstrapping？

Bootstrapping 通常翻译为**自举**。

TD 中最有意思的地方是：

\[
V(S_t)\leftarrow V(S_t)+
\alpha[R_{t+1}+\gamma
\underbrace{V(S_{t+1})}_{\text{另一个尚不准确的估计值}}
-V(S_t)]
\]

我们正在使用一个可能不准确的估计值，去更新另一个可能不准确的估计值。

那么问题来了：

**为什么使用不准确的估计值，反复更新之后，反而能够得到正确的价值函数？**

### 6.1 从贝尔曼算子理解

定义贝尔曼算子：

\[
(T_\pi V)(s)=
\mathbb{E}_\pi[
R_{t+1}+\gamma V(S_{t+1})
\mid S_t=s]
\]

真实价值函数满足：

\[
\boxed{V_\pi=T_\pi V_\pi}
\]

也就是说，真实价值函数是贝尔曼算子的一个不动点（Fixed Point）。

在折扣因子满足：

\[
0\leq\gamma<1
\]

时，贝尔曼算子具有压缩映射性质：

\[
\boxed{
\|T_\pi V-T_\pi U\|_\infty
\leq\gamma\|V-U\|_\infty
}
\]

令 \(U=V_\pi\)，则：

\[
\|T_\pi V-V_\pi\|_\infty
\leq\gamma\|V-V_\pi\|_\infty
\]

如果反复进行贝尔曼迭代：

\[
V_{k+1}=T_\pi V_k
\]

那么：

\[
\|V_k-V_\pi\|_\infty
\leq\gamma^k\|V_0-V_\pi\|_\infty
\]

因为：

\[
\lim_{k\to\infty}\gamma^k=0
\]

所以：

\[
\lim_{k\to\infty}V_k=V_\pi
\]

这就是贝尔曼迭代能够收敛的数学基础。

### 6.2 TD 与贝尔曼迭代的关系

TD 的更新公式为：

\[
V(S_t)\leftarrow V(S_t)+\alpha\delta_t
\]

对 TD Error 取条件期望，在固定策略下：

\[
\mathbb{E}_\pi[\delta_t\mid S_t=s,V]
\]

\[
=\mathbb{E}_\pi[
R_{t+1}+\gamma V(S_{t+1})-V(s)
\mid S_t=s,V]
\]

\[
=(T_\pi V)(s)-V(s)
\]

因此：

\[
\boxed{
\mathbb{E}_\pi[\Delta V(s)\mid S_t=s,V]
=\alpha[(T_\pi V)(s)-V(s)]
}
\]

这意味着 TD 的单次更新虽然存在随机性，但是从数学期望来看，它是在向贝尔曼算子所给出的目标移动。

可以把 TD 理解为：

> TD 是通过随机采样实现的、增量式的贝尔曼价值迭代。

这也是为什么之前学习的贝尔曼公式、贝尔曼迭代算法非常重要。

在表格型、固定策略、状态充分访问、奖励有界等标准条件下，如果学习率满足 Robbins-Monro 条件：

\[
\sum_{t=1}^{\infty}\alpha_t=\infty
\]

\[
\sum_{t=1}^{\infty}\alpha_t^2<\infty
\]

TD(0) 可以以概率 1 收敛到真实价值函数。

这里的学习率序列应按相应状态的访问次数考虑。

不过，这个结论不能直接推广到任意神经网络价值函数、任意离策略学习算法中。

## 七、MC 与 TD 的核心区别

把两个公式放在一起比较。

### MC 更新公式

\[
\boxed{
V(S_t)\leftarrow V(S_t)+
\alpha[
\underbrace{G_t}_{\text{实际完整回报}}
-V(S_t)]
}
\]

### TD 更新公式

\[
\boxed{
V(S_t)\leftarrow V(S_t)+
\alpha[
\underbrace{R_{t+1}+\gamma V(S_{t+1})}_{\text{即时奖励+未来价值估计}}
-V(S_t)]
}
\]

可以发现，两个公式的结构完全一样，唯一的核心差异就是 Target。

| 对比 | MC | TD(0) |
|---|---|---|
| Target | \(G_t\) | \(R_{t+1}+\gamma V(S_{t+1})\) |
| 使用真实未来奖励 | 整条轨迹 | 下一步 |
| 使用未来价值估计 | 否 | 是 |
| 更新时机 | 回合结束后 | 每一步 |
| Bootstrapping | 否 | 是 |
| Bias 偏差 | 回报目标无偏 | 价值估计不准确时通常有偏 |
| Variance 方差 | 通常较高 | 通常较低 |
| 长回合任务 | 更新延迟较大 | 可以及时更新 |
| 持续性任务 | 标准回合式MC难以直接使用 | 可以使用 |
| 对初始价值的依赖 | 相对较小 | 相对较大 |

## 八、为什么 MC 方差大，而 TD 方差通常比较小？

这是理解 MC 和 TD 的另一个关键知识点。

### 8.1 MC 的高方差

假设一个游戏需要执行 100 步。

MC 的学习目标为：

\[
G_t=R_{t+1}+\gamma R_{t+2}
+\cdots+\gamma^{99}R_{t+100}
\]

未来每一步都可能存在随机性。

例如：

| 游戏轮次 | 从状态 A 开始的最终回报 |
|---|---:|
| 第1轮 | 100 |
| 第2轮 | -50 |
| 第3轮 | 30 |
| 第4轮 | 200 |
| 第5轮 | -100 |

虽然每次都是从 A 出发，但最终结果差别很大。

如果用每次的实际累计奖励作为学习目标，更新值就容易产生较大的波动。

这就是 MC 的高方差问题。

但是：

\[
\mathbb{E}_\pi[G_t\mid S_t=s]=V_\pi(s)
\]

因此 MC 的回报目标是无偏的。

### 8.2 TD 的偏差

TD 的目标：

\[
y_t=R_{t+1}+\gamma V(S_{t+1})
\]

由于 \(V(S_{t+1})\) 本身可能不准确，所以 TD Target 可能存在系统性的偏差。

我们可以推导出 TD Target 的偏差：

\[
\operatorname{Bias}(y_t\mid s,V)
=\mathbb{E}_\pi[y_t\mid s,V]-V_\pi(s)
\]

根据贝尔曼公式：

\[
=\gamma\mathbb{E}_\pi[
V(S_{t+1})-V_\pi(S_{t+1})
\mid S_t=s,V]
\]

所以：

\[
\boxed{
\operatorname{Bias}(y_t\mid s,V)=
\gamma\mathbb{E}_\pi[
V(S_{t+1})-V_\pi(S_{t+1})
\mid S_t=s,V]
}
\]

TD 的偏差来自下一个状态价值的估计误差。

如果价值函数已经完全准确，那么这个偏差就消失了。

另一方面，TD 使用价值估计代替了未来完整的随机轨迹，通常能够降低方差。

这就涉及机器学习中非常重要的 **Bias-Variance Tradeoff（偏差与方差的权衡）**。

```text
MC                           TD(0)

低偏差                        可能存在较高偏差
高方差                        通常具有较低方差

使用更多真实经验               使用更多价值估计
```

## 九、MC 与 TD 的中间形态：n-step TD

既然 MC 和 TD(0) 各有优缺点，那么有没有一种算法可以结合它们的优势？

有，这就是 **n-step TD**。

### 9.1 一步 TD

\[
G_t^{(1)}=
R_{t+1}+\gamma V(S_{t+1})
\]

只使用一步实际奖励。

### 9.2 两步 TD

\[
G_t^{(2)}=
R_{t+1}+\gamma R_{t+2}
+\gamma^2V(S_{t+2})
\]

使用两步实际奖励，再加上未来状态的价值估计。

### 9.3 三步 TD

\[
G_t^{(3)}=
R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}
+\gamma^3V(S_{t+3})
\]

### 9.4 n 步 TD

一般形式为：

\[
\boxed{
G_t^{(n)}=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+\gamma^nV(S_{t+n})
}
\]

如果提前到达终止状态，就在终止位置截断，并且不再加入未来价值。

更新公式：

\[
V(S_t)\leftarrow V(S_t)+
\alpha[G_t^{(n)}-V(S_t)]
\]

可以用下面的方式理解：

```text
TD(0)：
S0 ── R1 ──► S1
             V(S1)

2-step TD：
S0 ── R1 ──► S1 ── R2 ──► S2
                           V(S2)

3-step TD：
S0 ── R1 ──► S1 ── R2 ──► S2 ── R3 ──► S3
                                         V(S3)

MC：
S0 ── R1 ──► S1 ── R2 ──► ... ── RT ──► 终点
```

当 \(n=1\) 时，就是 TD(0)。

当 \(n\) 足够大，一直采样到回合结束时，就变成 MC。

因此，MC 和 TD 并不是完全独立的两种思想，它们实际上处于同一个算法体系的两个端点。

## 十、TD(λ) 算法简介

n-step TD 有一个问题：如何选择 \(n\)？

选择 1、3、5 还是 10？

TD(\(\lambda\)) 的思想是，不只使用某一个 n-step Return，而是将不同步数的 Return 进行加权组合。

对于无限时域的前向视角，其 \(\lambda\)-Return 定义为：

\[
\boxed{
G_t^\lambda=
(1-\lambda)
\sum_{n=1}^{\infty}
\lambda^{n-1}G_t^{(n)}
}
\]

其中：

\[
0\leq\lambda<1
\]

展开：

\[
G_t^\lambda=
(1-\lambda)G_t^{(1)}
+(1-\lambda)\lambda G_t^{(2)}
+(1-\lambda)\lambda^2G_t^{(3)}
+\cdots
\]

例如，取：

\[
\lambda=0.5
\]

那么：

\[
G_t^\lambda=
0.5G_t^{(1)}
+0.25G_t^{(2)}
+0.125G_t^{(3)}
+\cdots
\]

对于有限回合任务，最后的完整回报会吸收剩余权重。

| \(\lambda\) | 算法特征 |
|---|---|
| 0 | TD(0) |
| 0.3 | 更偏向短期 TD |
| 0.5 | 综合多步回报 |
| 0.9 | 更偏向长期实际回报 |
| 1 | 有限回合的前向目标为 MC Return |

```text
TD(0)                                         MC
  │                                            │
  ▼                                            ▼
λ=0 ───── λ=0.25 ───── λ=0.5 ───── λ=0.75 ───── λ=1

更多 Bootstrapping                    更多实际采样

通常低方差                            通常高方差
```

这个思想后来也被应用到现代强化学习中的 GAE（Generalized Advantage Estimation），例如 PPO 算法中。

## 十一、从损失函数角度理解 MC 和 TD

由于你之前已经自己实现过 Transformer 模型，也学习过神经网络的训练和反向传播，可以尝试从监督学习的角度理解 MC 和 TD。

### 11.1 MC 的损失函数

假设我们使用神经网络 \(V_\theta(s)\) 估计状态价值。

MC 可以构造损失函数：

\[
L(\theta)=
\frac{1}{2}
[G_t-V_\theta(S_t)]^2
\]

这里：

\[
Target=G_t
\]

对参数 \(\theta\) 求梯度：

\[
\nabla_\theta L=
-[G_t-V_\theta(S_t)]
\nabla_\theta V_\theta(S_t)
\]

使用梯度下降：

\[
\theta\leftarrow\theta-\alpha\nabla_\theta L
\]

得到：

\[
\boxed{
\theta\leftarrow\theta+
\alpha[G_t-V_\theta(S_t)]
\nabla_\theta V_\theta(S_t)
}
\]

如果每个状态的价值都是一个独立参数，也就是 Tabular 方法，那么：

\[
\frac{\partial V_\theta(s)}{\partial\theta_s}=1
\]

于是就得到之前的 MC 更新公式。

### 11.2 TD 的损失函数

TD 同样可以构造一个平方误差：

\[
L(\theta)=
\frac{1}{2}
[y_t-V_\theta(S_t)]^2
\]

其中：

\[
y_t=R_{t+1}+\gamma V_\theta(S_{t+1})
\]

但是这里存在一个非常关键的问题：

Target 本身也包含神经网络参数 \(\theta\)。

标准的 Semi-gradient TD（半梯度 TD）在更新时，将 Target 当成常数，不对 Target 部分进行反向传播。

因此：

\[
\boxed{
\theta\leftarrow\theta+
\alpha\delta_t
\nabla_\theta V_\theta(S_t)
}
\]

在 PyTorch 中通常写成：

```python
value = model(state)

with torch.no_grad():
    next_value = model(next_state)

    target = reward + gamma * next_value * (1 - done)

loss = 0.5 * (target - value).pow(2).mean()

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

注意这里的：

```python
with torch.no_grad():
```

它阻止梯度通过 TD Target 传播。

这是 TD 学习与普通监督学习之间一个非常值得关注的差异：**TD 的训练标签不是事先准备好的固定标签，而是由模型自身的价值估计动态构造出来的。**

这也为后续理解 DQN 中的 Target Network 打下了基础。

## 十二、动手实验：使用 Python 实现 MC 和 TD

推荐使用 Sutton 强化学习教材第 6 章中的经典实验：**Random Walk（随机游走）**。

这个实验不需要 GPU，也不需要神经网络，普通 CPU 就可以完成，非常适合深入理解算法原理。

### 12.1 实验环境

设计如下环境：

```text
终点L ◄──► A ◄──► B ◄──► C ◄──► D ◄──► E ◄──► 终点R
  0                                              +1
```

环境规则：

- 每次游戏从 C 开始。
- 每一步有 50% 的概率向左走。
- 每一步有 50% 的概率向右走。
- 到达左边终点，奖励为 0。
- 到达右边终点，奖励为 1。
- 中间移动的奖励均为 0。
- 折扣因子 \(\gamma=1\)。

这个环境的真实价值函数是可以通过数学计算得到的。

### 12.2 真实价值函数推导

对于任意非终止状态：

\[
V_\pi(s)=\frac12V_\pi(s-1)
+\frac12V_\pi(s+1)
\]

这里为了方便计算，把两个边界的值设为：

\[
u(0)=0,\quad u(6)=1
\]

其中 \(u(s)\) 表示从状态 \(s\) 出发最终到达右侧终点的概率。

根据递推关系：

\[
u(s)=\frac12u(s-1)+\frac12u(s+1)
\]

整理：

\[
u(s+1)-u(s)=u(s)-u(s-1)
\]

说明相邻状态的价值差相等。

所以：

\[
u(s)=\frac{s}{6}
\]

因此非终止状态的真实价值为：

| 状态 | 真实价值 |
|---|---:|
| A | 1/6 = 0.1667 |
| B | 2/6 = 0.3333 |
| C | 3/6 = 0.5000 |
| D | 4/6 = 0.6667 |
| E | 5/6 = 0.8333 |

需要注意，在实际代码中，奖励 1 是进入右侧终点时获得的，因此两个终止状态的未来价值都设为 0，避免重复计算奖励。

### 12.3 完整实验代码

下面使用 NumPy 和 Matplotlib 实现，不依赖 PyTorch。

```python
import numpy as np
import matplotlib.pyplot as plt


TRUE_VALUES = np.arange(1, 6) / 6.0


class RandomWalk:

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.state = 3

    def reset(self):
        self.state = 3
        return self.state

    def step(self):

        action = self.rng.choice([-1, 1])

        next_state = self.state + action

        reward = 1.0 if next_state == 6 else 0.0

        done = next_state in (0, 6)

        self.state = next_state

        return next_state, reward, done


def init_values():

    values = np.full(7, 0.5)

    values[0] = 0.0
    values[6] = 0.0

    return values


def calculate_rmse(values):

    return np.sqrt(
        np.mean((values[1:6] - TRUE_VALUES) ** 2)
    )
```

#### MC 算法实现

```python
def train_mc(episodes=100, alpha=0.02, gamma=1.0,
             seed=None):

    env = RandomWalk(seed)
    values = init_values()

    errors = [calculate_rmse(values)]

    for episode in range(episodes):

        state = env.reset()
        trajectory = []

        # 1. 完整地执行一个 episode
        while True:

            next_state, reward, done = env.step()

            trajectory.append((state, reward))

            state = next_state

            if done:
                break

        # 2. 从后向前计算每个时间步的 Return
        G = 0.0
        returns = []

        for state, reward in reversed(trajectory):

            G = reward + gamma * G

            returns.append((state, G))

        # 3. First-Visit MC
        visited = set()

        for state, G in reversed(returns):

            if state in visited:
                continue

            visited.add(state)

            # MC Target
            target = G

            # MC Error
            error = target - values[state]

            # 更新价值
            values[state] += alpha * error

        errors.append(calculate_rmse(values))

    return values, np.array(errors)
```

#### TD 算法实现

```python
def train_td(episodes=100, alpha=0.1, gamma=1.0,
             seed=None):

    env = RandomWalk(seed)
    values = init_values()

    errors = [calculate_rmse(values)]

    for episode in range(episodes):

        state = env.reset()

        while True:

            next_state, reward, done = env.step()

            # TD Target
            target = (
                reward
                + gamma * values[next_state]
            )

            # TD Error
            td_error = target - values[state]

            # 每一步立即更新
            values[state] += alpha * td_error

            state = next_state

            if done:
                break

        errors.append(calculate_rmse(values))

    return values, np.array(errors)
```

对比两个算法最核心的代码：

```python
# MC
target = G
error = target - values[state]
values[state] += alpha * error
```

```python
# TD
target = reward + gamma * values[next_state]
error = target - values[state]
values[state] += alpha * error
```

除了 Target 不同，更新过程完全一样。

#### 运行实验并绘制学习曲线

由于环境存在随机性，为了更科学地比较两个算法，重复运行 100 次实验，然后计算平均 RMSE。

```python
episodes = 100
runs = 100

mc_errors = []
td_errors = []

for seed in range(runs):

    mc_values, mc_rmse = train_mc(
        episodes=episodes,
        alpha=0.02,
        seed=seed
    )

    td_values, td_rmse = train_td(
        episodes=episodes,
        alpha=0.1,
        seed=seed
    )

    mc_errors.append(mc_rmse)
    td_errors.append(td_rmse)


mc_mean = np.mean(mc_errors, axis=0)
td_mean = np.mean(td_errors, axis=0)


plt.figure(figsize=(10, 5))

plt.plot(mc_mean, label="Monte Carlo")
plt.plot(td_mean, label="TD(0)")

plt.xlabel("Episodes")
plt.ylabel("RMS Error")

plt.title("Monte Carlo vs TD(0)")
plt.legend()
plt.grid()
plt.show()
```

其中 RMSE 的数学公式为：

\[
RMSE=
\sqrt{
\frac{1}{5}\sum_{s=1}^{5}
[V(s)-V_\pi(s)]^2
}
\]

RMSE 越小，说明算法估计的价值函数越接近真实价值函数。

以上代码是供你本地运行的教学实现，我没有在本次回答中实际执行。学习率 0.02 和 0.1 是实验起点，并不是经过搜索得到的最优学习率。

## 十三、建议进一步完成的五个实验

考虑到你希望通过自己编写代码、做实验来深入理解强化学习，建议不要只运行上面的代码，而是进一步修改参数，观察算法的行为。

| 实验 | 修改内容 | 学习目的 |
|---|---|---|
| 实验1 | 将初始价值全部设为 0、0.5、1 | 理解初始价值对 Bootstrapping 的影响 |
| 实验2 | 比较 \(\alpha=0.01,0.05,0.1,0.2\) | 理解学习率与收敛速度、稳定性的关系 |
| 实验3 | 将状态数量从 5 增加到 19 或 99 | 理解长轨迹下 MC 和 TD 的区别 |
| 实验4 | 自己实现 2-step、4-step、8-step TD | 理解多步回报和偏差方差权衡 |
| 实验5 | 使用小型神经网络替换价值数组 | 理解 Deep Reinforcement Learning 的基础 |

尤其推荐实验 4。它能够将 MC、TD(0)、n-step TD 三种算法的数学原理真正串联起来。

## 十四、MC 和 TD 如何发展成现代强化学习算法？

目前我们讨论的都是状态价值函数：

\[
V_\pi(s)
\]

这属于 **Prediction（策略评估）**，也就是在策略固定的情况下，学习该策略的价值函数。

但强化学习最终的目标是找到最优策略，也就是 **Control（控制）**。

因此，需要进一步学习动作价值函数：

\[
Q_\pi(s,a)=
\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
\]

MC 可以扩展为：

\[
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha[G_t-Q(S_t,A_t)]
\]

TD 可以扩展为 SARSA：

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha[
R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
-Q(S_t,A_t)]
}
\]

也可以扩展为 Q-Learning：

\[
\boxed{
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha[
R_{t+1}+\gamma\max_aQ(S_{t+1},a)
-Q(S_t,A_t)]
}
\]

进一步使用神经网络替换 Q Table，就可以发展为 DQN 等深度强化学习算法。

整个学习路线可以整理为：

```text
数学期望、大数定律
        │
        ▼
Multi-Armed Bandit
        │
        ▼
MDP（马尔可夫决策过程）
        │
        ▼
贝尔曼公式
        │
        ▼
动态规划 DP
        │
        ▼
MC ────────── TD(0)
 │              │
 │          n-step TD
 │              │
 │            TD(λ)
 │              │
MC Control   SARSA / Q-Learning
                │
                ▼
               DQN

策略梯度 + TD 价值估计
        │
        ▼
   Actor-Critic
        │
        ▼
     GAE / PPO
```

## 十五、推荐学习资料

最推荐的是 Sutton 和 Barto 的经典教材：

**Reinforcement Learning: An Introduction（第二版）**

免费英文教材：[Sutton & Barto 官方教材网站](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)

| 章节 | 内容 | 重要程度 |
|---|---|---|
| Chapter 2 | Multi-Armed Bandits | 基础 |
| Chapter 3 | Finite Markov Decision Processes | 非常重要 |
| Chapter 4 | Dynamic Programming | 非常重要 |
| Chapter 5 | Monte Carlo Methods | 本次重点 |
| Chapter 6 | Temporal-Difference Learning | 本次重点 |
| Chapter 7 | n-step Bootstrapping | 非常重要 |
| Chapter 9 | On-policy Prediction with Approximation | 深度强化学习基础 |
| Chapter 12 | Eligibility Traces | 进阶 |
| Chapter 13 | Policy Gradient Methods | 进阶 |

视频推荐 David Silver 的强化学习课程：

[David Silver Reinforcement Learning Course](https://www.davidsilver.uk/teaching/?utm_source=chatgpt.com)

重点观看 Lecture 4（Model-Free Prediction）和 Lecture 5（Model-Free Control）。

---

## 十六、总结

MC 和 TD 最值得记住的是下面三个公式。

**统一的学习框架：**

\[
\boxed{
V(s)\leftarrow V(s)+\alpha[Target-V(s)]
}
\]

**MC 的 Target：**

\[
\boxed{
Target_{MC}=
R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots
}
\]

**TD 的 Target：**

\[
\boxed{
Target_{TD}=R_{t+1}+\gamma V(S_{t+1})
}
\]

从数学原理上看：

MC 是通过**大数定律和样本平均值**来估计真实价值。

TD 是通过**贝尔曼不动点、随机采样和增量更新**来估计真实价值。

MC 是从完整的实际经验中学习，TD 则是从实际经验与已有知识的组合中学习。

而 **Bootstrapping（使用估计值更新估计值）**，是 TD 区别于 MC 最本质的特征，也是理解现代深度强化学习算法的关键之一。
