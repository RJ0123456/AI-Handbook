# [Frozen Lake Environment](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)

<div style="text-align: center;">
    <img src="./frozen_lake.gif" alt="frozen lake">
</div>

**Frozen Lake** is a classic discrete grid-world environment from the [Toy Text](https://gymnasium.farama.org/environments/toy_text/) collection in Gymnasium. Its core objective is straightforward: **navigate a character from the starting point on a frozen lake to the goal, while avoiding holes in the ice.**

Because the ice surface is "slippery" by default, the character may not always move in the exact direction you specify. This characteristic makes it a quintessential introductory environment for reinforcement learning—particularly for algorithms such as tabular Q-learning, policy iteration, and value iteration.

---

## 1. Space and State Design

* **Map Elements**:
* `S` (Start): The starting position, fixed at the top-left corner `[0, 0]`.
* `F` (Frozen): Safe ice surface; the character can move across it.
* `H` (Hole): A hole in the ice; falling in results in immediate failure.
* `G` (Goal): The destination (marked with a red flag), fixed at the bottom-right corner.


* **Action Space**: `Discrete(4)`, consisting of 4 discrete actions:
* `0`: Left
* `1`: Down
* `2`: Right
* `3`: Up


* **Observation Space**: `Discrete(16)` (assuming the default `4x4` map).
* The environment returns an **integer** representing the index of the character's current cell, calculated as: `current_row * total_columns + current_column` (with both rows and columns indexed from 0).
* For example: The starting position `[0, 0]` corresponds to `0`; the goal position `[3, 3]` on a `4x4` map corresponds to `3 * 4 + 3 = 15`. ---

## 2. Core Feature: The Slippery Ice Mechanism (`is_slippery`)

This is the most challenging aspect of Frozen Lake. When `is_slippery=True` (enabled by default), the environment becomes stochastic:

* The agent moves in the **intended direction** with a probability defined by `success_rate` (default is `1/3`).
* The remaining probability is **split equally between the two directions perpendicular** to the intended direction.

> **Example**: Suppose you choose to move "Up (3)." With the default `success_rate=1/3`:
> * Probability of moving Up: `1/3`
> * Probability of moving Left: `1/3`
> * Probability of moving Right: `1/3`
>
>
> If you set `success_rate` to `3/4`, the probability of moving Up becomes `3/4`, while the probabilities for moving Left and Right become `1/8` each.

---

## 3. Rewards and Episode Termination

* **Default Reward Structure**:
  * Reaching the goal (`G`): `+1`
  * Falling into a hole (`H`): `0`
  * Moving across regular ice (`F` or `S`): `0`
  * (This is a classic sparse-reward environment; rewards can be customized via the `reward_schedule` parameter.)*

* **Episode End**:
  * **Termination**: The agent falls into a hole or successfully reaches the goal.
  * **Truncation**: The maximum step limit is reached (**100** steps for a `4x4` grid, **200** steps for an `8x8` grid).

## 4. Common Configuration Parameters

When creating an environment, you can pass the following five key parameters via `gymnasium.make()`:

```python
import gymnasium as gym

env = gym.make(
"FrozenLake-v1",
desc=None,                  # Custom map (list of strings)
map_name="4x4",             # Preset map: "4x4" or "8x8"
is_slippery=True,           # Whether to enable slipping
success_rate=1.0 / 3.0,     # Probability of moving in the intended direction when slipping occurs
reward_schedule=(1, 0, 0),  # Rewards for (reaching the goal, falling into a hole, moving on ice/starting position)
)
```

* **Custom Map**: You can define your own map using a list of strings (e.g., `desc=["SFFF", "FHFH", "FFFH", "HFFG"]`).
* **Random Map**: Use the built-in `generate_random_map` function to create a random map that is guaranteed to have a solution:

```python
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

env = gym.make("FrozenLake-v1", desc=generate_random_map(size=8))
```

If both `desc` and `map_name` are set to `None`, the environment will automatically generate a random `8x8` map where 80% of the surface is safe ice.

---

## 5. Why Is It Suitable for Learning Reinforcement Learning?

1. **Small State and Action Spaces**: It is ideal for implementing a Q-table from scratch, providing an intuitive understanding of how value updates work.
2. **Supports Both Deterministic and Stochastic Dynamics**: Beginners can start by setting `is_slippery=False` to get their code running, then enable `is_slippery=True` to explore how a policy must balance risks in an uncertain environment (e.g., by staying further away from the edges of ice holes).
3. **Sparse Reward Challenge**: Since a `+1` reward is granted only upon reaching the goal, this scenario is well-suited for practicing exploration versus exploitation (e.g., using an $\epsilon$-greedy strategy).
