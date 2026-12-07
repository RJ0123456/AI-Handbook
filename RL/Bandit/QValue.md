# Incremental Update Rule

## 增量式更新公式（Incremental Update Rule）

它本质上是对算术平均值计算公式的一种等价变换。后续的 TD Learning、Q-Learning、SARSA 等算法，都使用了类似的更新思想。

我们从最简单的平均值计算开始，一步一步推导。

### 一、问题背景

假设有一台老虎机，每次拉动它都会得到一个随机奖励。

我们不知道这台机器的真实期望奖励是多少，只能通过不断尝试来估计。

假设连续获得以下奖励：

| 尝试次数 | 获得的奖励 | 当前平均奖励 |
| ------- | --------- | ----------- |
| 1 | 4 | 4 |
| 2 | 6 | 5 |
| 3 | 8 | 6 |
| 4 | 10 | 7 |
| 5 | 12 | 8 |

我们用 \(Q_n(a)\) 表示第 \(n\) 次选择动作 \(a\) 之前，对该动作期望奖励的估计值。

因此：

- \(a\)：动作，例如选择某台老虎机。
- \(R_n\)：第 \(n\) 次选择该动作获得的奖励。
- \(Q_n(a)\)：获得第 \(n\) 次奖励之前的估计值。
- \(Q_{n+1}(a)\)：获得第 \(n\) 次奖励之后的新估计值。
- \(N(a)\)：包含本次在内，该动作被选择的累计次数，此处等于 \(n\)。
为了方便推导，下面暂时省略动作 \(a\)，直接使用 \(Q_n\)。

### 二、数学推导过程

#### 第一步：写出平均值公式

在第 \(n\) 次获得奖励之前，我们已经获得了 \(n-1\) 个奖励。

所以：
\[
Q_n=\frac{R_1+R_2+\cdots+R_{n-1}}{n-1}
\]

使用求和符号表示：
\[
Q_n=\frac{1}{n-1}\sum_{i=1}^{n-1}R_i
\]

当我们获得一个新的奖励 \(R_n\) 后，新的平均值为：
\[
Q_{n+1}=\frac{1}{n}\sum_{i=1}^{n}R_i
\]

第二步：将新的奖励从求和公式中分离出来
\[
Q_{n+1}
=\frac{1}{n}
\left(
R_n+\sum_{i=1}^{n-1}R_i
\right)
\]

根据第一步的公式：
\[
Q_n=\frac{1}{n-1}\sum_{i=1}^{n-1}R_i
\]

等式两边同时乘以 \(n-1\)：
\[
\boxed{\sum_{i=1}^{n-1}R_i=(n-1)Q_n}
\]

这意味着，我们不需要保存之前的所有奖励，只需要知道之前的平均值和奖励数量，就可以计算之前的奖励总和。
第三步：将旧的奖励总和代入
\[
Q_{n+1}
=\frac{1}{n}\left(R_n+(n-1)Q_n\right)
\]

展开括号：
\[
Q_{n+1}
=\frac{1}{n}\left(R_n+nQ_n-Q_n\right)
\]

重新排列：
\[
Q_{n+1}
=\frac{1}{n}\left(nQ_n+R_n-Q_n\right)
\]

第四步：拆分等式
\[
Q_{n+1}
=\frac{nQ_n}{n}+\frac{R_n-Q_n}{n}
\]

化简得到：
\[
\boxed{
Q_{n+1}=Q_n+\frac{1}{n}(R_n-Q_n)
}
\]

恢复动作 \(a\)，并使用 \(N(a)\) 表示动作被选择的次数：
\[
\boxed{
Q_{n+1}(a)=Q_n(a)+\frac{1}{N(a)}
(R_n-Q_n(a))
}
\]

这就是完整的推导过程。上述推导针对 \(n\geq 2\)，当 \(n=1\) 时，更新公式也成立，因为第一次更新会直接令估计值等于第一次奖励。

### 三、如何直观理解这个公式？

我们可以将公式拆分成三个部分：
\[
\underbrace{Q_{n+1}}_{\text{New Estimate}}=\underbrace{Q_n}_{\text{Old Estimate}}+\underbrace{\frac{1}{n}}_{\text{Step Size}}\underbrace{(R_n-Q_n)}_{\text{Error}}
\]

- ___旧估计值（Old Estimate）___
当前已经掌握的知识。

- ___更新步长（Step Size）___
决定这次获得的新信息能够在多大程度上改变已有知识。

- ___误差（Error）___
实际获得的奖励与之前预测的奖励之间的差距。

### 四、进一步推广：为什么使用固定学习率 α？

我们将公式中的 \(\frac{1}{n}\) 替换为一个固定的参数 \(\alpha\)：
\[
\boxed{Q_{n+1}=Q_n+\alpha(R_n-Q_n)}
\]

这样就不再是普通的算术平均值了。

展开公式：
\[
Q_{n+1}=Q_n+\alpha R_n-\alpha Q_n
\]

得到：
\[
\boxed{Q_{n+1}=(1-\alpha)Q_n+\alpha R_n}
\]

这个公式实际上是旧估计值和新奖励之间的加权平均。

假设 \(\alpha=0.1\)，那么：
\[
Q_{n+1}=0.9Q_n+0.1R_n
\]

即保留 90% 的旧估计值，同时吸收 10% 的新奖励。
继续展开这个公式
因为：
\[
Q_n=(1-\alpha)Q_{n-1}+\alpha R_{n-1}
\]

代入得到：
\[
\begin{aligned}
Q_{n+1}
={}&(1-\alpha)^2Q_{n-1}\\
&+\alpha(1-\alpha)R_{n-1}\\
&+\alpha R_n
\end{aligned}
\]

___继续递归展开，最终得到：___
\[
\boxed{
Q_{n+1}=(1-\alpha)^nQ_1+
\sum_{i=1}^{n}\alpha(1-\alpha)^{n-i}R_i
}
\]

这个公式说明：___越早获得的奖励，其权重越小；越近获得的奖励，其权重越大。___

这就是指数加权移动平均（Exponential Moving Average）的思想。

### 五、这个公式与后续强化学习算法的关系（非常重要）

Sutton & Barto 在强化学习教材中，将这种更新方法概括为一个通用形式：
\[
\boxed{
\text{NewEstimate}
=\text{OldEstimate}
+\alpha[\text{Target}-\text{OldEstimate}]
}
\]

即：

___新估计值 = 旧估计值 + 学习率 × 预测误差___

后续学习强化学习时，你会发现很多算法都具有这个结构，区别主要在于 Target（学习目标）是什么。

___1. Multi-Armed Bandit___
\[
Q(a)\leftarrow Q(a)+
\alpha[\underbrace{R}_{Target}-Q(a)]
\]

学习目标是实际获得的奖励。
___2. Monte Carlo___
\[
V(s)\leftarrow V(s)+
\alpha[\underbrace{G_t}_{Target}-V(s)]
\]

学习目标是实际获得的累计折扣奖励：
\[
G_t=R_{t+1}+\gamma R_{t+2}+\cdots
\]

___3. TD Learning___
\[
V(s)\leftarrow V(s)+
\alpha[\underbrace{r+\gamma V(s')}_{Target}-V(s)]
\]

学习目标是即时奖励加上下一状态的折扣估计价值。
___4. Q-Learning___
\[
Q(s,a)\leftarrow Q(s,a)+
\alpha\left[
\underbrace{r+\gamma\max_{a'}Q(s',a')}_{Target}
-Q(s,a)
\right]
\]

学习目标是即时奖励加上下一状态中最优动作的折扣估计价值。

___5. SARSA___
\[
Q(s,a)\leftarrow Q(s,a)+
\alpha\left[
\underbrace{r+\gamma Q(s',a')}_{Target}
-Q(s,a)
\right]
\]

学习目标是即时奖励加上下一状态中实际选择动作的折扣估计价值。

将它们放在一起比较：

| 算法 | Target（学习目标） |
| ---- | ---------------- |
| Bandit | \(R\) |
| Monte Carlo | \(G_t\) |
| TD(0) | \(r+\gamma V(s')\) |
| Q-Learning | \(r+\gamma\max_{a'}Q(s',a')\) |
| SARSA | \(r+\gamma Q(s',a')\) |

### 五、与神经网络梯度下降的关系

你已经学习过 PyTorch 和反向传播，这里还有一个非常有意思的数学联系。

假设我们定义一个平方误差损失函数：
\[
L(Q)=\frac{1}{2}(R-Q)^2
\]

对 \(Q\) 求导：
\[
\frac{\partial L}{\partial Q}
=\frac{1}{2}\times2(R-Q)\times(-1)
\]

所以：
\[
\frac{\partial L}{\partial Q}=Q-R
\]

根据梯度下降公式：
\[
Q_{new}=Q-\alpha\frac{\partial L}{\partial Q}
\]

代入：
\[
Q_{new}=Q-\alpha(Q-R)
\]

整理得到：
\[
\boxed{Q_{new}=Q+\alpha(R-Q)}
\]

与我们前面推导的更新公式完全一致。

这意味着，同一个更新公式可以从两个角度理解：

- ___统计学角度：___ 对平均值进行增量式估计。
- ___机器学习角度：___ 对平方预测误差进行随机梯度下降。
