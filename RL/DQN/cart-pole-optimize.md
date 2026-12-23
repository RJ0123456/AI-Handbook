# [DQN](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) optimize_model

`optimize_model` 的作用是：从经验回放池随机取一批旧经验，用 DQN 的 Bellman 目标计算预测误差，再通过反向传播更新策略网络。函数位于 `cart-pole.py`。

## 先看它处理的数据

每条经验是一个 `Transition`，包含：

```python
(state, action, next_state, reward)
```

`next_state` 可能是 `None`，表示这一状态之后回合结束。`optimize_model` 把多条经验拼成一个 batch，再一起计算。

## 逐段说明

### 1. 样本不足时先不训练

```python
if len(self.memory) < self.BATCH_SIZE:
    return
```

- `len(self.memory)` 调用经验池的 `__len__` 方法，得到当前经验数量。
- `if 条件:` 是条件语句；条件成立时执行缩进代码。
- `<` 表示“小于”。
- `return` 直接结束当前函数。

也就是说，经验数量还不到 `BATCH_SIZE` 时，暂时无法抽取完整的一批数据。

### 2. 随机抽取并整理 batch

```python
transitions = self.memory.sample(self.BATCH_SIZE)
```

调用经验池的 `sample` 方法，随机抽取 `BATCH_SIZE` 条经验，结果是一个列表。

```python
batch = Transition(*zip(*transitions))
```

这一行用了几种 Python 语法：

- `*transitions` 是**解包**：把列表中的元素逐个作为参数传入函数。
- `zip(*transitions)` 把多条经验按字段重新组合。例如，把所有经验中的 `state` 放一起，所有 `action` 放一起。
- 外层的 `*` 再把 `zip` 生成的各组数据解包，传给 `Transition` 构造函数。

所以结果中，`batch.state` 是一批状态，`batch.action` 是对应的一批动作，以此类推。

### 3. 建立“下一状态是否存在”的布尔掩码

```python
non_final_mask = torch.tensor(
    tuple(map(lambda s: s is not None, batch.next_state)),
    device=self.device,
    dtype=torch.bool
)
```

- `lambda s: ...` 是匿名函数；这里判断 `s` 是否不是 `None`。
- `map(函数, 序列)` 把函数应用到序列的每个元素上。
- `tuple(...)` 把结果转成元组。
- `torch.tensor(...)` 将它转成 PyTorch 张量。
- `device=self.device` 指定张量放在 CPU 或 GPU 等设备上。
- `dtype=torch.bool` 指定元素类型为布尔值。

例如，如果 `batch.next_state` 是 `[状态, None, 状态]`，掩码就是 `[True, False, True]`。后面会用它跳过终止状态。

### 4. 合并状态、动作、奖励数据

```python
non_final_next_states = torch.cat([
    s for s in batch.next_state
    if s is not None
])
```

这是**列表推导式**：遍历 `batch.next_state`，只保留不是 `None` 的状态。

`torch.cat(...)` 将这些状态张量沿默认维度拼接起来。

```python
state_batch = torch.cat(batch.state)
action_batch = torch.cat(batch.action)
reward_batch = torch.cat(batch.reward)
```

分别把这一批状态、动作和奖励张量拼接起来，方便网络一次处理整个 batch。

### 5. 计算网络对实际动作的预测 Q 值

```python
state_action_values = self.policy_net(state_batch).gather(1, action_batch)
```

- `self.policy_net(state_batch)` 对每个状态计算所有动作的 Q 值。
- `.gather(1, action_batch)` 沿第 `1` 维（动作这一维）取出实际执行的动作对应的 Q 值。

例如，网络对左、右动作分别给出 Q 值，而 `action_batch` 记录了实际选了哪个动作；`gather` 就选出那个动作的预测值。

### 6. 计算下一状态的最大 Q 值

```python
next_state_values = torch.zeros(self.BATCH_SIZE, device=self.device)
```

创建一个长度为 batch 大小、初始值为 0 的张量。终止状态对应的值保持为 0。

```python
with torch.no_grad():
    next_state_values[non_final_mask] = (
        self.target_net(non_final_next_states).max(1).values
    )
```

- `with ...:` 是上下文管理语法；这里的 `torch.no_grad()` 暂停梯度跟踪，因为目标网络只用来计算目标值，不在这里训练。
- `self.target_net(non_final_next_states)` 计算非终止下一状态的 Q 值。
- `.max(1)` 沿动作维寻找最大 Q 值；`.values` 取最大值本身（不是动作索引）。
- `next_state_values[non_final_mask] = ...` 用布尔掩码把结果填回对应的位置。终止状态的位置仍然为 0。

### 7. 计算 Bellman 目标值

```python
expected_state_action_values = (
    next_state_values * self.GAMMA
) + reward_batch
```

计算目标：

\[
Q_{\text{目标}} = r + \gamma \max_{a'} Q_{\text{target}}(s', a')
\]

- `reward_batch` 是即时奖励 \(r\)。
- `self.GAMMA` 是折扣因子 \(\gamma\)。
- 对终止状态，下一状态值是 0，因此目标就是即时奖励。

### 8. 计算误差（损失）

```python
criterion = nn.SmoothL1Loss()
loss = criterion(
    state_action_values,
    expected_state_action_values.unsqueeze(1)
)
```

To minimize this error, we will use the Huber loss.
![alt text](image.png)

- `nn.SmoothL1Loss()` 创建 Smooth L1（Huber）损失函数。
- `unsqueeze(1)` 在第 1 维增加一个维度，使目标张量形状与 `state_action_values` 对齐。
- `criterion(预测值, 目标值)` 计算两者的误差，结果是 `loss`。

### 9. 更新策略网络

```python
self.optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
self.optimizer.step()
```

按顺序执行：

1. `zero_grad()` 清空上一次更新留下的梯度；PyTorch 默认会累积梯度。
2. `loss.backward()` 根据损失进行反向传播，计算参数梯度。
3. `clip_grad_value_(..., 100)` 将策略网络参数的梯度值限制在 `-100` 到 `100` 之间，避免梯度过大。
4. `step()` 让优化器根据梯度更新策略网络参数。

## 一个边界情况

这一行：

```python
torch.cat([s for s in batch.next_state if s is not None])
```

要求列表里至少有一个非 `None` 状态；如果抽到的整批经验的 `next_state` 全是 `None`，`torch.cat` 会因为输入为空而报错。就你贴出的实现而言，这是该函数值得留意的边界情况。
