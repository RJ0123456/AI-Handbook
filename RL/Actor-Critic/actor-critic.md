# Actor-Critic Code

## Code 分析

### 1. TD Target

```python
target = reward + self.gamma * next_state_value
```

对应：
\[
y_t=r_{t+1}+\gamma V_w(s_{t+1})
\]

这个公式正确。

当 episode 结束时：
\[
y_t=r_{t+1}
\]

这里有一个值得注意的细节：
Gymnasium 中两个标志并不完全相同：

- terminated：任务真正终止，例如 CartPole 杆倒下。
- truncated：由于时间限制而截断。
对于 terminated，确实应该停止 bootstrap。

但对于 truncated，如果只是达到时间上限，通常应该继续使用下一状态的价值估计。

更合理的写法是：

```python
target = reward + self.gamma * (
    1.0 - float(terminated)
) * next_state_value
```

不过需要确保环境截断时的 next_state 是有效的真实最终状态。

### 2. TD Error

```python
td_error = target - state_value
```

数学公式：
\[
\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)
\]

完全正确。

这里有一个重要的数学关系：

\[
E[\delta_t|s_t,a_t]
=
A^\pi(s_t,a_t)
\]

也就是说，TD Error 是 Advantage 的一个单步估计。

这也是为什么你的 Actor 可以直接使用 TD Error 更新。

### 3. Critic Loss

```python
critc_loss = 0.5 * td_error.pow(2)
```

数学表达式：
\[
L_V(w)=\frac{1}{2}\delta_t^2
\]

这也是正确的。

但是我建议增加梯度裁剪：

```python
torch.nn.utils.clip_grad_norm_(
    self.critc.parameters(), 0.5
)
```

因为 Critic 的目标值可能随着训练过程发生较大变化，特别是在训练初期。
梯度裁剪可以减少偶发的大梯度更新。

### 4. Actor Loss

```python
action_loss = -1 * log_prob * td_error.detach()
```

数学公式：

\[L_\pi(\theta)=-\log\pi_\theta(a_t|s_t)\delta_t\]

这是标准的 Advantage Actor-Critic 更新方式。

这里：

- TD Error 大于零：提高当前动作的概率。
- TD Error 小于零：降低当前动作的概率。
- TD Error 接近零：策略更新较小。
detach() 使用得正确。

因为 Actor 更新时，我们不希望通过 TD Error 对 Critic 反向传播。

## 二、真正影响收敛的几个问题

### 问题 1：状态归一化

对于 CartPole，状态包含：

| 状态 | 含义 | 典型范围 |
| -- | -- | --- |
| x | 小车位置 | 约 -2.4 到 2.4 |
| x_dot | 小车速度 | 随环境变化 |
| theta | 杆角度 | 约 -0.21 到 0.21 |
| theta_dot | 杆角速度 | 随环境变化 |

这些变量的数值尺度并不相同。

这会导致：

1. 网络不同输入维度的梯度尺度不同。
2. Actor 和 Critic 的优化难度不同。
3. Critic 的价值预测可能出现较大波动。
4. Actor 接收到不稳定的 Advantage 信号。
建议使用 Running Mean and Standard Deviation：
\[
\hat{s}_i=\frac{s_i-\mu_i}{\sigma_i+\epsilon}
\]

这里的均值和标准差应该通过训练数据持续更新。

### 问题 2：Actor 和 Critic 的学习率相同

旧代码

```python
self.actor_optimizer = torch.optim.Adam(
    self.actor.parameters(), lr=1e-3
)

self.critc_optimizer = torch.optim.Adam(
    self.critc.parameters(), lr=1e-3
)
```

这是一个值得重点实验的地方。

Actor-Critic 存在一个特殊问题：
Actor 依赖 Critic 提供的 Advantage，而 Critic 又需要跟踪 Actor 不断变化的策略。

两者是相互依赖的。

如果 Actor 更新太快：

- 当前策略变化很快。
- Critic 还没有充分学习当前策略的价值。
- Advantage 估计误差增大。
- Actor 可能根据错误的 Advantage 更新。

形成一个循环：

![alt text](image-4.png)

建议先尝试：

```python
self.actor_optimizer = torch.optim.Adam(
    self.actor.parameters(),
    lr=3e-4
)

self.critc_optimizer = torch.optim.Adam(
    self.critc.parameters(),
    lr=1e-3
)
```

也就是：
\[
\alpha_{actor}=3\times10^{-4}
\]

\[
\alpha_{critic}=10^{-3}
\]

让 Critic 相对更快地跟踪策略变化。

这不是数学上保证最优的比例，而是值得测试的初始配置

### 问题 3：每一步都更新，训练噪声较大

旧的训练方式：

```python
while not (terminated or trancated):

    dist = self.actor(state_tensor)
    action = dist.sample().item()

    next_state, reward, terminated, trancated, info = env.step(action)

    self.train_step(
        state, action, reward, next_state, done
    )
```

也就是说：

每与环境交互一次，就立即更新 Actor 和 Critic。
这是 One-Step Actor-Critic 的经典做法。
所以不能说它是错误的。
但是存在一个问题：
每一次 Actor 更新都依赖一个单独的 TD Error。

例如：

| Step | TD Error | Actor 更新 |
| -- | -- | -- |
| 1 | +0.8 | 提高动作概率 |
| 2 | -0.5 | 降低动作概率 |
| 3 | +1.2 | 提高动作概率 |
| 4 | -0.9 | 降低动作概率 |

如果这些误差本身有较大噪声，策略更新方向就可能反复变化。
建议
后续可以升级成 n-step Actor-Critic。

例如 n=5：

\[G_t^{(5)}=r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^4r_{t+5}+\gamma^5V(s_{t+5})\]

然后：
\[A_t^{(5)}=G_t^{(5)}-V(s_t)\]

这样可以在单步 TD 和 Monte Carlo 之间取得平衡。

不过，建议先保留 One-Step 版本，把其他问题修复后再比较 n-step。

### 问题 4：缺少 Entropy Regularization

当前代码中另一个比较重要的缺陷。

你的 Actor 只优化：
\[
L_\pi=-\log\pi(a|s)A(s,a)
\]

没有考虑策略的熵。

假设某个状态下：
\[
\pi(a|s)=[0.99,0.01]
\]

Actor 已经非常倾向于选择第一个动作。

如果此时策略还没有找到最优动作，就可能过早陷入局部策略。

Entropy 可以鼓励 Actor 保留一定的探索能力。

定义：
\[H(\pi)=-\sum_a\pi(a|s)\log\pi(a|s)\]

加入熵正则化：
\[\boxed{L_\pi=-\log\pi(a|s)A_t-\beta H(\pi)}\]

其中 \(\beta\) 是熵系数。

修改代码：

```python
dist = self.actor(state_tensor)

log_prob = dist.log_prob(
    torch.tensor(action, device=self.device)
)

entropy = dist.entropy()
entropy_coef = max(0.0005, 0.01 * (1 - episode / episodes))
action_loss = (
    -log_prob * td_error.detach()
    - entropy_coef * entropy
)
```

建议初始实验：

```python
entropy_coef = 0.01
```

然后比较：

- 0
- 0.001
- 0.01
- 0.02
不建议一开始就使用很大的熵系数，因为过强的探索可能影响收敛。
