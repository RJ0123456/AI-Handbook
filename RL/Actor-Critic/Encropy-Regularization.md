# Entropy Regularization

在 Actor-Critic 算法中，**Entropy Regularization（熵正则化）是一个非常重要的机制，它主要解决的问题是：Actor 在训练过程中过早地变得确定，导致探索不足，最终陷入局部最优策略。**

结合你之前做的 Actor-Critic 实验，以及你观察到的 Reward 长期上下震荡、迟迟无法收敛到最优值的问题，我认为 Entropy Regularization 是非常值得加入和研究的机制。

不过，我们不仅要知道怎么添加，还需要理解它为什么有效、数学上如何影响梯度，以及它究竟能不能帮助算法更快收敛。

下面从数学原理、数值例子、梯度推导、代码实现和参数调整几个方面展开。

## 一、首先理解：Actor-Critic 为什么需要 Entropy？

先回顾 Actor-Critic 的基本结构。

![alt text](image-5.png)

Actor 的工作是学习一个策略：

\[ \pi_\theta(a|s) \]

例如，某个 State 下有三个可选 Action：

| Action | 概率   |
| ------ | ---- |
| A      | 0.33 |
| B      | 0.33 |
| C      | 0.34 |

刚开始训练时，Actor 通常没有足够的经验判断哪个 Action 更好。

因此，三个 Action 的概率可能比较接近。

随着训练进行，假设某一次执行 Action A 获得了较高 Reward。

Actor 根据 Policy Gradient 更新：

\[ \theta\leftarrow\theta+ \alpha A(s,a)\nabla_\theta\log\pi_\theta(a|s) \]

如果 Advantage 为正，Action A 的概率会增加。

经过多次更新，概率可能变成：

| Action | 初始概率 | 训练后  |
| ------ | ---- | ---- |
| A      | 0.33 | 0.95 |
| B      | 0.33 | 0.03 |
| C      | 0.34 | 0.02 |

这时发生了一个重要问题：

**Actor 已经非常相信 Action A 是最好的选择。**

但是，A 真的就是最优的吗？

有可能：

- A 只是偶然获得了较高 Reward。
- Critic 的 Value 估计存在误差。
- B 或 C 实际上有更高的长期收益。
- 当前探索得到的样本不足以判断最优策略。

然而，Actor 已经很少尝试 B 和 C 了。

这就是一种 Policy Collapse（策略坍缩）现象。

如果 Action A 是次优策略，算法就可能长期停留在次优解附近。

这正是 Entropy Regularization 要解决的问题。

## 二、Entropy 的数学原理

### 1. 什么是 Entropy？

信息论中，Entropy 衡量一个概率分布的不确定性。

对于离散随机变量：

\[ H(X)=-\sum_{i=1}^{n}p_i\log p_i \]

在强化学习中，我们关注的是 Policy 的 Entropy：

\[ \boxed{ H(\pi(\cdot|s))= -\sum_{a\in A}\pi(a|s)\log\pi(a|s) } \]

它衡量的是：

**在当前 State 下，Actor 对不同 Action 的选择有多大的不确定性。**

举一个三个 Action 的例子。

![image](./image-6.png)

我们计算一下这两种情况的 Entropy。

情况 A：

\[ H_A=-3\times\frac13\log\frac13 \]

\[ H_A=\log3\approx1.099 \]

情况 B：

\[ H_B=-(0.95\log0.95+ 0.03\log0.03+ 0.02\log0.02) \]

\[ H_B\approx0.233 \]

显然：

\[ H_A>H_B \]

所以：

- Entropy 越高，策略越随机。
- Entropy 越低，策略越确定。

需要注意：Entropy 高不代表策略好，只代表策略分布更分散。

### 2. Entropy 的最大值和最小值

假设 Action 数量为 \(N\)。

Entropy 最大值出现在所有 Action 概率相等时：

\[ p_i=\frac1N \]

因此：

\[ \boxed{H_{\max}=\log N} \]

Entropy 最小值出现在某个 Action 的概率为 1 时：

\[ p_i=1 \]

因此：

\[ \boxed{H_{\min}=0} \]

这给了我们一个非常有用的衡量指标：

\[ H_{\text{normalized}}= \frac{H}{\log N} \]

它将 Entropy 归一化到 0～1 之间（当 \(N>1\)）。

例如：

- 1：完全均匀随机。
- 0.5：具有一定的确定性。
- 接近 0：几乎确定性策略。

## 三、Entropy Regularization 的核心思想

这是最重要的部分。

普通 Actor-Critic 的优化目标是：

\[ \boxed{ J(\theta)= \mathbb E_{\pi_\theta} \left[\sum_{t=0}^{T}\gamma^t r_t\right] } \]

也就是最大化累计 Reward。

现在，我们加入 Entropy：

\[ \boxed{ J(\theta)= \mathbb E_{\pi_\theta} \left[ \sum_{t=0}^{T}\gamma^t \left( r_t+\beta H(\pi_\theta(\cdot|s_t)) \right) \right] } \]

其中：

\[ \beta>0 \]

是 Entropy Coefficient，也叫 Entropy Regularization Coefficient。

这个公式代表：

Actor 不仅要最大化 Reward，还要最大化 Policy Entropy。

也就是说：

\[ \boxed{ \text{Optimization Target} = \text{Reward} + \beta\times\text{Entropy} } \]

这意味着算法在优化时同时考虑两个目标：

1. 选择能够获得更高 Reward 的 Action。
2. 保持一定的探索能力，不要过早确定唯一 Action。

这里有一个非常重要的认识：

**Entropy Regularization 不是简单地在训练时增加随机 Action，而是直接改变了 Actor 的优化目标。**

它让 Actor 即使发现某个 Action 当前表现较好，也需要权衡是否值得完全放弃其他 Action。

这一思想也是 Soft Actor-Critic（SAC）的核心基础。可以参考 [OpenAI Spinning Up](https://spinningup.openai.com/en/latest/algorithms/sac.html?utm_source=chatgpt.com) 的相关推导。

## 四、Entropy 如何影响 Actor 的梯度更新？

我们从数学上推导一下。

普通 Policy Gradient：

\[ \nabla_\theta J= \mathbb E \left[ \nabla_\theta\log\pi_\theta(a|s) A(s,a) \right] \]

其中：

\[ A(s,a)=Q(s,a)-V(s) \]

现在增加 Entropy：

\[ J(\theta)= \mathbb E[ R+\beta H(\pi_\theta) ] \]

利用求导的线性性质：

\[ \nabla_\theta J= \nabla_\theta J_{\text{reward}} + \beta\nabla_\theta J_{\text{entropy}} \]

因此：

\[ \boxed{ \nabla_\theta J= \mathbb E[ \nabla_\theta\log\pi_\theta(a|s)A(s,a) ] + \beta\nabla_\theta H(\pi_\theta) } \]

这个式子非常重要。

它说明 Actor 的参数更新由两部分组成：
![image](./image-8.png)

### 1. 进一步推导 Entropy Gradient

我们知道：

\[ H(\pi)=-\sum_a\pi(a)\log\pi(a) \]

对参数 \(\theta\) 求导：

\[ \nabla_\theta H = -\sum_a\nabla_\theta\pi(a) (\log\pi(a)+1) \]

因为：

\[ \sum_a\pi(a)=1 \]

所以：

\[ \sum_a\nabla_\theta\pi(a)=0 \]

因此：

\[ \boxed{ \nabla_\theta H= -\sum_a\nabla_\theta\pi(a)\log\pi(a) } \]

再利用：

\[ \nabla_\theta\pi(a)= \pi(a)\nabla_\theta\log\pi(a) \]

得到：

\[ \boxed{ \nabla_\theta H= -\sum_a\pi(a) \nabla_\theta\log\pi(a) \log\pi(a) } \]

这就是离散 Action Policy 的 Entropy Gradient。

注意：这个梯度会作用于所有 Action，而不是仅仅作用于当前采样到的 Action。

这也是 Entropy Regularization 和普通 Policy Gradient 的一个重要区别。

### 2. 一个数值例子

假设三个 Action 的概率为：

\[ \pi=[0.8,0.1,0.1] \]

对应的 Advantage：

\[ A=[1,0.2,-0.1] \]

这里：

- A 的表现较好。
- B 的表现一般。
- C 的表现较差。

普通 Policy Gradient 会倾向于提高 A 的概率，降低 C 的概率。

但是 Entropy Gradient 会倾向于让概率分布更加均匀。

因此，两者存在一定的竞争关系。

假设：

\[ \beta=0.1 \]

那么最终更新方向是：

\[ \nabla J= \nabla J_{\text{reward}} +0.1\nabla H \]

最终的效果是：

- A 的概率仍然倾向于提高。
- 但是不会那么快提高到接近 1。
- B 和 C 仍然保留一定的探索概率。

这就是 Entropy Regularization 的数学意义。

## 五、Entropy 如何帮助避免局部最优？

这里结合一个简单的强化学习环境。

假设一个 State 下有三个 Action：

| Action | 实际长期价值 |
| ------ | ------ |
| A      | 5      |
| B      | 10     |
| C      | 2      |

真正的最优策略应该选择 B。

但是在训练早期，由于随机性，Actor 可能得到下面的估计：

| Action | 当前估计价值 |
| ------ | ------ |
| A      | 8      |
| B      | 6      |
| C      | 2      |

没有 Entropy Regularization 时，Actor 会越来越偏向 A。

例如：

策略概率变化示意
![alt text](image-7.png)

如果 A 的概率已经达到 95%，后续 B 就很难得到足够的探索机会。

加入 Entropy Regularization 后，Actor 会受到额外约束：

即使 A 的估计价值较高，也不会轻易将其他 Action 的概率压到接近 0。

这样，随着更多数据被采集，B 就有机会获得更好的价值估计。

最终 Actor 有可能发现 B 才是真正的最优策略。

这里需要强调：Entropy 并不能保证找到全局最优解。它只是提高探索能力，降低过早陷入次优策略的风险。

## 六、如何在 Actor-Critic 代码中实现？

这是实际应用中最简单的部分。

假设你使用 PyTorch，Actor 输出的是每个 Action 的 logits。

### 1. 原来的 Actor Loss

一般是：

```python
actor_loss = -(log_probs * advantages.detach()).mean()
```

这里：

- `log_probs`：当前 Action 的 Log Probability。
- `advantages`：Critic 计算的 Advantage。
- `detach()`：不让 Actor 的梯度反向传播到 Critic。

### 2. 计算 Entropy

如果 Actor 使用 Categorical Distribution：

```python
dist = torch.distributions.Categorical(
    logits=logits
)

actions = dist.sample()

log_probs = dist.log_prob(actions)

entropy = dist.entropy().mean()
```

这里：

```python
dist.entropy()
```

PyTorch 已经帮我们计算了：

\[ H=-\sum_a p(a)\log p(a) \]

不需要自己手动计算。

### 3. 修改 Actor Loss

直接加入 Entropy：

```python
entropy_coef = 0.01

actor_loss = -(
    log_probs * advantages.detach()
).mean() - entropy_coef * entropy
```

完整一点：

```python
dist = torch.distributions.Categorical(
    logits=logits
)

actions = dist.sample()

log_probs = dist.log_prob(actions)

entropy = dist.entropy().mean()

actor_loss = -(
    log_probs * advantages.detach()
).mean() - entropy_coef * entropy

actor_optimizer.zero_grad()

actor_loss.backward()

torch.nn.utils.clip_grad_norm_(
    actor.parameters(), 0.5
)

actor_optimizer.step()
```

注意这里的符号：

\[ \boxed{ L_{\text{actor}} = -\mathbb E[\log\pi(a|s)A(s,a)] -\beta H(\pi) } \]

因为 PyTorch 通常使用 Gradient Descent 最小化 Loss。

所以：

- 第一项：最小化负的 Policy Gradient。
- 第二项：最小化负的 Entropy，相当于最大化 Entropy。

千万不要把第二项写成：

```python
+ entropy_coef * entropy
```

否则就会变成降低 Entropy。

## 七、Entropy Coefficient 应该设置多少？

这是实际训练中非常重要的超参数。

\[ \beta \]

控制 Reward 和 Entropy 之间的权衡。

- \(\beta=0\)：没有 Entropy Regularization。
- \(\beta\) 较小：轻微鼓励探索。
- \(\beta\) 较大：强烈鼓励探索。
- \(\beta\) 过大：可能长期保持随机策略，无法有效利用已经学到的知识。

下面是一个参数实验建议。

| Entropy Coefficient | 作用       |
| ------------------- | -------- |
| 0                   | Baseline |
| 0.001               | 非常弱的探索约束 |
| 0.005               | 弱约束      |
| 0.01                | 中等强度的起点  |
| 0.05                | 较强约束     |
| 0.1                 | 强约束      |

这些只是实验起始值，并不是通用最优参数。

特别注意：不同环境的 Reward Scale、Action 数量、网络输出分布都可能不同，所以不能直接认为 0.01 一定合适。

### 1. 我更推荐：Entropy Coefficient 动态衰减

这可能比始终使用固定的 Entropy Coefficient 更适合你目前的实验。

因为强化学习在不同阶段需要的探索程度不同。

![alt text](image-9.png)

可以使用指数衰减：

\[ \boxed{ \beta_t= \beta_{\min} + (\beta_{\max}-\beta_{\min})e^{-kt} } \]

这样：

**训练前期：**

- Entropy 权重较大。
- Actor 尝试更多 Action。
- 尽量避免过早陷入局部最优。

**训练中期：**

- Actor 开始形成有效策略。
- 逐渐减少探索强度。
- 更加重视 Reward。

**训练后期：**

- Entropy 权重较小。
- Actor 更加专注于利用已学到的策略。

代码：

```python
import math

def get_entropy_coef(
    step,
    max_steps,
    beta_start=0.05,
    beta_end=0.001
):
    progress = step / max_steps

    return beta_end + (
        beta_start - beta_end
    ) * math.exp(-5 * progress)
```

这是一种简单的工程调度方法，不是理论上保证最优的调度方式。

## 八、进一步理解：Entropy Regularization 与 SAC 的关系

这里值得进一步了解。

普通 Actor-Critic 加入 Entropy 后，已经具备了 Entropy-Regularized RL 的基本思想。

而 Soft Actor-Critic（SAC）进一步将这个思想发展为一套完整的强化学习算法。

两者的区别：

| 对比            | 普通 Actor-Critic + Entropy | SAC               |
| ------------------- | ------------------------- | ----------------- |
| Actor               | Stochastic Policy         | Stochastic Policy |
| Critic              | 通常一个 Value Network        | 通常两个 Q Networks   |
| Entropy             | 加入 Actor Loss             | 融入策略目标和价值计算       |
| Replay Buffer       | 通常不使用                     | 使用                |
| 更新方式                | 通常 On-policy              | Off-policy        |
| Entropy Coefficient | 常用固定或衰减                   | 可以自动调整            |
| 训练数据利用率             | 相对较低                      | 通常较高              |

SAC 的核心优化目标：

\[ \boxed{ J(\pi)= \mathbb E\left[ \sum_t \gamma^t \left( r_t+\alpha H(\pi(\cdot|s_t)) \right) \right] } \]

其中 SAC 通常还会自动调整 \\(\alpha\\)，使策略的 Entropy 接近目标 Entropy。

这比简单固定一个 Entropy Coefficient 更灵活。

可以参考：

- [OpenAI Spinning Up：Soft Actor-Critic](https://spinningup.openai.com/en/latest/algorithms/sac.html?utm_source=chatgpt.com)
- [CleanRL：SAC 实现与自动调整 Alpha](https://docs.cleanrl.dev/rl-algorithms/sac/?utm_source=chatgpt.com)

## 九、结合你的 Actor-Critic 实验，我建议重点监控三个指标

你之前提到，训练过程中 Reward 经常上下震荡，长期无法收敛到较优结果。

我建议不要只观察 Reward，还要同时记录以下三个指标。
![alt image](./image-10.png)

例如，可以绘制三张曲线：
![alt text](image-11.png)
![alt text](image-12.png)
![alt text](image-13.png)

以上曲线仅用于说明监控方式，不是实际实验结果。

你可以根据这三个指标判断：

| 现象                      | 可能的问题                   |
| ----------------------- | ----------------------- |
| Reward 低，Entropy 很低     | 过早确定策略，探索不足             |
| Reward 低，Entropy 很高     | 策略尚未学会有效利用              |
| Reward 上升，Entropy 逐渐下降  | 通常是比较健康的学习过程            |
| Reward 震荡，Entropy 也大幅震荡 | 策略更新可能不稳定               |
| Reward 很高，Entropy 接近 0  | 可能已经学到较好的确定性策略，也可能是局部最优 |

最后一种情况尤其重要：Entropy 低本身并不是坏事。对于某些任务，最优策略本来就应该是确定性的。

## 十、我的进一步建议：不要只考虑 Entropy，还要考虑减少无意义的 Action

你之前提出过一个很有价值的问题：

> 经过早期学习后，其实可以避免后面的一些无意义的 Action 尝试。

这个想法实际上涉及强化学习中的一个重要研究方向：

**如何让 Agent 根据已经掌握的知识，减少不必要的探索，同时保留发现更好策略的能力。**

Entropy Regularization 只是其中一种方法。

我建议你后续逐步研究以下几个方向：

| 方法                      | 核心思想                 | 解决的问题     |
| ----------------------- | -------------------- | --------- |
| Entropy Regularization  | 保持策略分布有一定熵           | 防止过早确定    |
| Entropy Annealing       | 逐渐降低探索强度             | 前期探索、后期利用 |
| Action Masking          | 排除不合法的 Action        | 减少无效动作    |
| PPO                     | 限制单次策略更新幅度           | 减少策略更新震荡  |
| SAC                     | 最大化 Reward + Entropy | 稳定探索和利用   |
| UCB / Thompson Sampling | 根据不确定性分配探索           | 减少无效尝试    |

特别是 Action Masking：如果某些 Action 根据当前 State 已经可以确定不合法，那么直接从概率分布中排除它们，比让 Agent 反复尝试再学习更有效。

## 十一、建议你进行一个对照实验

我建议暂时不要直接更换成 SAC，而是在当前 Actor-Critic 代码上做三个版本。
![alt text](image-14.png)

实验时一定要做到：

1. 三个版本使用相同环境。
2. 使用相同随机种子进行配对实验，并额外使用多个随机种子验证结果。
3. 保持 Actor、Critic 结构和其他超参数不变。
4. 比较最终平均 Reward、收敛速度和 Reward 方差。
5. 记录 Entropy 随训练变化的曲线。

**我最希望通过这个实验验证的是：Entropy Regularization 是否真的改善了你的 Actor-Critic 的收敛质量，而不只是增加了探索次数。**

从学习顺序上，我建议你先彻底理解 Entropy Regularization，再进一步研究 PPO 和 SAC。它们分别从策略更新稳定性、最大熵策略优化两个角度，解决 Actor-Critic 训练中的重要问题。
