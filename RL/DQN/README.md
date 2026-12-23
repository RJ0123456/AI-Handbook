# Deep Q-Network (DQN): From Mathematical Principles to Practical Implementation

DQN is one of the most important algorithms in deep reinforcement learning. It connects two fundamental ideas:

- **Reinforcement Learning:** learning optimal decisions through interaction with an environment.
- **Deep Learning:** using neural networks to approximate complex functions.

Since you have already been studying the Bellman equation, Monte Carlo (MC), and Temporal Difference (TD) learning, we can build directly on those concepts.

The central idea of DQN is surprisingly simple:

> Replace the Q-table in traditional Q-Learning with a neural network, and use the Bellman equation to construct the neural network's training targets.

However, making this neural network train successfully introduces several important mathematical and engineering problems.

---

## 1. The learning roadmap

The following progression shows how DQN is developed from fundamental reinforcement learning algorithms.

```text
Markov Decision Process (MDP)
            │
            ▼
     Value Function
            │
            ▼
     Bellman Equation
            │
            ▼
    Temporal Difference
            │
            ▼
       Q-Learning
            │
            ▼
   Function Approximation
            │
            ▼
      Naive Deep Q-Learning
            │
            ├── Experience Replay
            ├── Target Network
            │
            ▼
           DQN
            │
            ├── Double DQN
            ├── Dueling DQN
            ├── Prioritized Experience Replay
            └── Rainbow DQN
```

Understanding why each step is necessary is more important than memorizing the final algorithm.

## 2. Mathematical foundations

### 2.1 Markov Decision Process

A reinforcement learning problem is generally represented as an MDP:

\[
\mathcal M=(\mathcal S,\mathcal A,P,R,\gamma)
\]

| Symbol | Meaning |
|---|---|
| \(\mathcal S\) | State space |
| \(\mathcal A\) | Action space |
| \(P(s'\|s,a)\) | State transition probability |
| \(R\) | Reward function |
| \(\gamma\) | Discount factor |
| \(\pi(a\|s)\) | Policy |

At each time step, the agent interacts with the environment:

```text
        Action aₜ
Agent ──────────────► Environment
  ▲                        │
  │                        │
  └────────────────────────┘
       State sₜ₊₁
       Reward rₜ₊₁
```

The objective is to maximize the expected discounted cumulative reward.

\[
G_t=R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}+\cdots
\]

Equivalently:

\[
G_t=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1}
\]

Notice the recursive relationship:

\[
\boxed{G_t=R_{t+1}+\gamma G_{t+1}}
\]

This simple relationship is the mathematical starting point of the Bellman equation and ultimately DQN.

### 2.2 State-value and action-value functions

The state-value function is:

\[
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]
\]

It answers the question:

**How good is it to be in state \(s\), if I follow policy \(\pi\)?**

The action-value function is:

\[
Q^\pi(s,a)=
\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
\]

It answers a slightly different question:

**How good is it to take action \(a\) in state \(s\), and then follow policy \(\pi\)?**

For example, suppose a robot has four possible actions.

| State | Action | Q-value |
|---|---|---:|
| \(s_1\) | Up | 3.2 |
| \(s_1\) | Down | 1.5 |
| \(s_1\) | Left | -0.8 |
| \(s_1\) | Right | 5.6 |

If these are accurate optimal Q-values, the robot should move right.

\[
a^*=\arg\max_a Q^*(s_1,a)
\]

An important observation is that once we know the optimal Q-function, we can derive an optimal greedy policy without training a separate policy network.

\[
\boxed{\pi^*(s)=\arg\max_a Q^*(s,a)}
\]

This is why DQN focuses on learning Q-values.

---

## 3. The Bellman equation behind DQN

### 3.1 Deriving the Bellman equation

Starting from the definition:

\[
Q^\pi(s,a)=
\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
\]

Substitute:

\[
G_t=R_{t+1}+\gamma G_{t+1}
\]

We obtain:

\[
Q^\pi(s,a)=
\mathbb E_\pi[
R_{t+1}+\gamma G_{t+1}
\mid S_t=s,A_t=a]
\]

Using the conditional expectation of the future return:

\[
Q^\pi(s,a)=
\mathbb E_\pi[
R_{t+1}+\gamma Q^\pi(S_{t+1},A_{t+1})
\mid S_t=s,A_t=a]
\]

Expanding the expectation:

\[
Q^\pi(s,a)=
\sum_{s',r}p(s',r|s,a)
\left[
r+\gamma\sum_{a'}\pi(a'|s')Q^\pi(s',a')
\right]
\]

This is the **Bellman expectation equation** for the action-value function.

### 3.2 Bellman optimality equation

Define the optimal action-value function:

\[
Q^*(s,a)=\max_\pi Q^\pi(s,a)
\]

If the agent behaves optimally after reaching the next state, it selects the action with the highest Q-value.

Therefore:

\[
\boxed{
Q^*(s,a)=
\mathbb E\left[
R_{t+1}+
\gamma\max_{a'}Q^*(S_{t+1},a')
\mid S_t=s,A_t=a
\right]
}
\]

Or in expanded form:

\[
Q^*(s,a)=
\sum_{s',r}p(s',r|s,a)
\left[
r+\gamma\max_{a'}Q^*(s',a')
\right]
\]

This is the most important equation in DQN.

Almost everything DQN does is an attempt to find a neural network that approximately satisfies this equation.

### 3.3 Why Bellman iteration converges

Define the Bellman optimality operator:

\[
(\mathcal T^*Q)(s,a)=
\mathbb E[
r+\gamma\max_{a'}Q(s',a')
\mid s,a]
\]

Bellman iteration can be written as:

\[
Q_{k+1}=\mathcal T^*Q_k
\]

For \(0\leq\gamma<1\), this operator is a contraction mapping under the supremum norm:

\[
\boxed{
\|\mathcal T^*Q_1-\mathcal T^*Q_2\|_\infty
\leq
\gamma\|Q_1-Q_2\|_\infty
}
\]

The key mathematical inequality is:

\[
|\max_a x_a-\max_a y_a|
\leq\max_a|x_a-y_a|
\]

Consequently:

\[
\begin{aligned}
|(\mathcal T^*Q_1)(s,a)
-(\mathcal T^*Q_2)(s,a)|
&\leq
\gamma\mathbb E\left[
|\max_{a'}Q_1(s',a')
-\max_{a'}Q_2(s',a')|
\right]\\
&\leq
\gamma\|Q_1-Q_2\|_\infty
\end{aligned}
\]

Because \(Q^*=\mathcal T^*Q^*\):

\[
\|Q_k-Q^*\|_\infty
\leq
\gamma^k\|Q_0-Q^*\|_\infty
\]

As \(k\rightarrow\infty\):

\[
\gamma^k\rightarrow0
\]

Therefore:

\[
Q_k\rightarrow Q^*
\]

This explains why exact Bellman iteration converges to the optimal Q-function.

**An important distinction:** this mathematical convergence guarantee does not automatically extend to DQN, because DQN introduces nonlinear function approximation and stochastic optimization.

---

## 4. From the Bellman equation to Q-Learning

In practice, we usually do not know the environment's transition probabilities:

\[
p(s',r|s,a)
\]

Therefore, we cannot directly calculate the expectation in the Bellman equation.

Instead, the agent interacts with the environment and obtains a sample:

\[
(s_t,a_t,r_{t+1},s_{t+1})
\]

Using this sample, we construct an estimate of the Bellman target:

\[
y_t=r_{t+1}+\gamma\max_{a'}Q(s_{t+1},a')
\]

The difference between the target and the current estimate is called the **TD error**:

\[
\delta_t=
r_{t+1}+\gamma\max_{a'}Q(s_{t+1},a')
-Q(s_t,a_t)
\]

Then we update the Q-value:

\[
\boxed{
Q(s_t,a_t)\leftarrow
Q(s_t,a_t)+\alpha\delta_t
}
\]

Expanding it:

\[
\boxed{
Q(s_t,a_t)\leftarrow Q(s_t,a_t)
+\alpha
\left[
r_{t+1}+
\gamma\max_{a'}Q(s_{t+1},a')
-Q(s_t,a_t)
\right]
}
\]

This is traditional Q-Learning.

### 4.1 A numerical example

Suppose:

\[
Q(s_1,\text{right})=2
\]

After taking the action, the agent receives:

\[
r=1
\]

At the next state:

\[
Q(s_2,\cdot)=[3,5,2,4]
\]

Let:

\[
\gamma=0.9,\qquad\alpha=0.1
\]

Calculate the target:

\[
y=1+0.9\times5=5.5
\]

Calculate the TD error:

\[
\delta=5.5-2=3.5
\]

Update:

\[
Q_{\text{new}}=2+0.1\times3.5=2.35
\]

The original estimate was 2, but the new experience suggests it should be higher. We move the estimate toward the target.

### 4.2 Relationship between MC, TD, SARSA and Q-Learning

| Algorithm | Learning target |
|---|---|
| Monte Carlo | \(G_t\) |
| TD(0) | \(r+\gamma V(s')\) |
| SARSA | \(r+\gamma Q(s',a')\) |
| Q-Learning | \(r+\gamma\max_{a'}Q(s',a')\) |
| DQN | \(r+\gamma\max_{a'}Q_{\theta^-}(s',a')\) |

Notice that DQN does not introduce an entirely new learning principle. It inherits the bootstrapping mechanism of TD learning and the optimality target of Q-Learning.

---

## 5. Why do we need Deep Q-Learning?

### 5.1 The limitations of Q-tables

Traditional Q-Learning stores values in a table.

```python
Q = np.zeros((num_states, num_actions))
```

For a small GridWorld with 100 states and four actions:

\[
100\times4=400
\]

Only 400 Q-values need to be stored.

But consider more complex environments.

| Environment | Possible states | Q-table feasibility |
|---|---:|---|
| Small GridWorld | 100 | Easy |
| Large GridWorld | 10,000 | Possible |
| Chess | Enormous | Impractical |
| CartPole | Continuous | Cannot directly enumerate |
| Atari games | High-dimensional images | Impractical |
| Robot control | High-dimensional continuous states | Impractical |

Consider an 84×84 grayscale image with 256 possible values per pixel.

The theoretical number of possible images is:

\[
256^{84\times84}
\]

\[
=2^{56448}
\]

Clearly, we cannot construct a Q-table for such a state space.

### 5.2 Function approximation

Instead of storing every Q-value separately, we approximate the Q-function using a parameterized function:

\[
Q(s,a)\approx Q(s,a;\theta)
\]

Here, \(\theta\) represents the parameters of a neural network.

\[
\theta=\{W_1,b_1,W_2,b_2,\ldots\}
\]

The network learns a mapping from states to action values.

```text
State s
   │
   ▼
Input Layer
   │
   ▼
Hidden Layer 1
   │
   ▼
Hidden Layer 2
   │
   ▼
Output Layer
   │
   ├── Q(s, action 0)
   ├── Q(s, action 1)
   ├── Q(s, action 2)
   └── Q(s, action 3)
```

Mathematically, a simple Q-network can be represented as:

\[
h_1=\operatorname{ReLU}(W_1s+b_1)
\]

\[
h_2=\operatorname{ReLU}(W_2h_1+b_2)
\]

\[
\mathbf q=W_3h_2+b_3
\]

Where:

\[
\mathbf q=
\begin{bmatrix}
Q(s,a_0;\theta)\\
Q(s,a_1;\theta)\\
Q(s,a_2;\theta)\\
Q(s,a_3;\theta)
\end{bmatrix}
\]

The network can generalize across similar states, including states that have never been encountered before.

### 5.3 Why DQN does not use Softmax

This is an important difference between DQN and a typical classification neural network.

A classification model usually produces:

\[
P(a|s)=\operatorname{softmax}(z)
\]

But DQN produces:

\[
Q(s,a;\theta)
\]

For example:

\[
Q_\theta(s)=[-3.5,\ 12.8,\ 7.2,\ -1.0]
\]

These are estimates of expected cumulative rewards, not probabilities.

They can be negative, greater than one, and do not need to sum to one.

Therefore, the final layer of a standard DQN is generally a linear layer without Softmax.

---

## 6. How do we train a Q-network?

This is the central mathematical problem of DQN.

In supervised learning, we have a dataset:

\[
\mathcal D=\{(x_i,y_i)\}
\]

The neural network predicts:

\[
\hat y_i=f_\theta(x_i)
\]

And minimizes:

\[
L(\theta)=\frac12(y_i-\hat y_i)^2
\]

But reinforcement learning does not provide the true optimal Q-value:

\[
Q^*(s,a)
\]

We do not have a teacher telling us the correct answer.

Instead, we construct a training target using the Bellman equation.

### 6.1 Constructing the target

For a sampled transition:

\[
(s,a,r,s')
\]

The current prediction is:

\[
\hat q=Q(s,a;\theta)
\]

The training target is:

\[
y=r+\gamma\max_{a'}Q(s',a';\theta^-)
\]

Where:

- \(\theta\) represents the online network parameters.
- \(\theta^-\) represents the target network parameters.

We will explain why two networks are necessary later.

For terminal states, there is no future return:

\[
y=r
\]

Combining both cases:

\[
\boxed{
y=r+\gamma(1-d)
\max_{a'}Q(s',a';\theta^-)
}
\]

Where \(d=1\) if the transition reaches a terminal state and \(d=0\) otherwise.

### 6.2 DQN loss function

Using squared error:

\[
\boxed{
L(\theta)=
\frac12
\left[
y-Q(s,a;\theta)
\right]^2
}
\]

Substitute the target:

\[
L(\theta)=\frac12
\left[
r+\gamma(1-d)\max_{a'}Q(s',a';\theta^-)
-Q(s,a;\theta)
\right]^2
\]

For a batch of \(B\) transitions:

\[
\boxed{
L(\theta)=
\frac{1}{2B}
\sum_{i=1}^{B}
\left[
y_i-Q(s_i,a_i;\theta)
\right]^2
}
\]

This is a regression problem in which the labels are generated dynamically from reinforcement learning experience.

### 6.3 Deriving the gradient

Define:

\[
\delta=y-Q(s,a;\theta)
\]

Then:

\[
L(\theta)=\frac12\delta^2
\]

Apply the chain rule:

\[
\nabla_\theta L
=
\delta\nabla_\theta\delta
\]

Because the target is treated as a constant during this update:

\[
\nabla_\theta y=0
\]

Therefore:

\[
\nabla_\theta\delta
=-\nabla_\theta Q(s,a;\theta)
\]

We obtain:

\[
\boxed{
\nabla_\theta L
=
-\delta\nabla_\theta Q(s,a;\theta)
}
\]

Using gradient descent:

\[
\theta_{\text{new}}
=\theta-\alpha\nabla_\theta L
\]

Substituting:

\[
\boxed{
\theta_{\text{new}}
=
\theta+
\alpha\delta\nabla_\theta Q(s,a;\theta)
}
\]

Expanding the TD error:

\[
\boxed{
\theta_{\text{new}}=
\theta+
\alpha
\left[
r+\gamma(1-d)\max_{a'}Q(s',a';\theta^-)
-Q(s,a;\theta)
\right]
\nabla_\theta Q(s,a;\theta)
}
\]

This is the fundamental parameter update rule behind squared-error DQN with gradient descent.

In practice, we usually use Adam rather than plain gradient descent.

### 6.4 Comparing Q-Learning and DQN mathematically

Traditional Q-Learning:

\[
Q_{\text{new}}=Q+\alpha\delta
\]

Deep Q-Learning:

\[
\theta_{\text{new}}
=\theta+\alpha\delta\nabla_\theta Q
\]

The essential difference is:

| Q-Learning | Deep Q-Learning |
|---|---|
| Updates a table entry | Updates neural network parameters |
| Changes one stored Q-value | May change many predicted Q-values |
| Explicit state representation | Learned feature representation |
| Limited generalization | Generalizes across states |
| Tabular convergence guarantees under suitable conditions | No general convergence guarantee |

In fact, tabular Q-Learning can be viewed as a special case of function approximation.

Suppose:

\[
Q(s,a;\theta)=\theta^\top\phi(s,a)
\]

Where \(\phi(s,a)\) is a one-hot vector identifying a state-action pair.

Then:

\[
\nabla_\theta Q(s,a;\theta)=\phi(s,a)
\]

The update becomes:

\[
\theta\leftarrow\theta+\alpha\delta\phi(s,a)
\]

Because only one element of the one-hot vector is nonzero, only the corresponding Q-table entry is updated.

Thus, neural-network Q-Learning is a natural generalization of tabular Q-Learning.

---

## 7. A complete numerical example of neural network training

For simplicity, suppose our Q-network consists of just one linear layer:

\[
Q_\theta(s)=Ws
\]

Let the state be:

\[
s=
\begin{bmatrix}
1\\
2
\end{bmatrix}
\]

And the weights be:

\[
W=
\begin{bmatrix}
0.2&0.4\\
0.5&0.1
\end{bmatrix}
\]

There are two possible actions.

### Step 1: Forward propagation

\[
Q_\theta(s)=
\begin{bmatrix}
0.2&0.4\\
0.5&0.1
\end{bmatrix}
\begin{bmatrix}
1\\2
\end{bmatrix}
\]

\[
=
\begin{bmatrix}
1.0\\
0.7
\end{bmatrix}
\]

Suppose the agent selects action 0.

\[
Q_\theta(s,a_0)=1.0
\]

### Step 2: Interact with the environment

The agent receives:

\[
r=2
\]

Suppose the target network predicts the following Q-values for the next state:

\[
Q_{\theta^-}(s')=[3,4]
\]

Let:

\[
\gamma=0.9
\]

### Step 3: Calculate the Bellman target

\[
y=2+0.9\times4=5.6
\]

### Step 4: Calculate the loss

\[
L=\frac12(5.6-1.0)^2
\]

\[
L=10.58
\]

### Step 5: Calculate gradients

For action 0:

\[
Q(s,a_0)=w_{00}s_0+w_{01}s_1
\]

Therefore:

\[
\frac{\partial Q}{\partial w_{00}}=1
\]

\[
\frac{\partial Q}{\partial w_{01}}=2
\]

The TD error is:

\[
\delta=5.6-1.0=4.6
\]

Consequently:

\[
\frac{\partial L}{\partial w_{00}}=-4.6
\]

\[
\frac{\partial L}{\partial w_{01}}=-9.2
\]

### Step 6: Update weights

Using:

\[
\alpha=0.1
\]

We obtain:

\[
w_{00}'=0.2+0.1\times4.6=0.66
\]

\[
w_{01}'=0.4+0.1\times9.2=1.32
\]

The new weight matrix is:

\[
W'=
\begin{bmatrix}
0.66&1.32\\
0.5&0.1
\end{bmatrix}
\]

### Step 7: Calculate the new prediction

\[
Q_{\theta'}(s,a_0)
=0.66\times1+1.32\times2
\]

\[
=3.3
\]

The prediction has moved toward the target.

| Training stage | Q-value |
|---|---:|
| Original prediction | 1.0 |
| Updated prediction | 3.3 |
| Bellman target | 5.6 |

This is essentially what happens during DQN training. A real DQN simply uses more layers, more parameters, and batches of experience.

---

## 8. Why naive Deep Q-Learning is unstable

It might seem that replacing the Q-table with a neural network is sufficient.

Unfortunately, naive Deep Q-Learning can be highly unstable.

There are two major practical problems.

### 8.1 Problem 1: Correlated training samples

In supervised learning, training samples are often shuffled to reduce correlation.

However, reinforcement learning experience is sequential:

\[
s_1\rightarrow s_2\rightarrow s_3\rightarrow s_4
\]

For example, a robot walking along a corridor observes:

```text
Step 1: Position = 1.00
Step 2: Position = 1.01
Step 3: Position = 1.02
Step 4: Position = 1.03
```

These observations are highly correlated.

Training directly on sequential samples can cause the neural network to overfit recent experiences, forget previous experiences, and produce unstable gradient updates.

### 8.2 Problem 2: Moving training targets

Suppose we use the same network for both prediction and target:

\[
y_\theta=r+\gamma\max_{a'}Q(s',a';\theta)
\]

\[
\hat q_\theta=Q(s,a;\theta)
\]

When we update \(\theta\), both quantities can change.

```text
Iteration 1:

Prediction = 2
Target     = 5

Iteration 2:

Prediction = 3
Target     = 7

Iteration 3:

Prediction = 5
Target     = 10
```

The network is trying to approach a target that it also influences.

Unlike supervised learning, the labels are not fixed.

This creates a feedback loop that can amplify estimation errors.

### 8.3 The deadly triad

The deeper theoretical problem is known as the **deadly triad**.

| Component | Meaning |
|---|---|
| Function approximation | Using a neural network to estimate Q-values |
| Bootstrapping | Using estimated future values to construct targets |
| Off-policy learning | Learning a policy different from the behavior policy |

DQN contains all three.

Their combination can cause divergence, even in some linear function approximation problems.

DQN introduces two major mechanisms to improve stability:

**Experience Replay and Target Networks.**

---

## 9. Experience Replay

### 9.1 Basic idea

Instead of immediately training on each new transition, store transitions in a replay buffer:

\[
\mathcal D=
\{(s_i,a_i,r_i,s_i',d_i)\}_{i=1}^{N}
\]

For example:

| State | Action | Reward | Next state | Done |
|---|---:|---:|---|---|
| \(s_1\) | 0 | 1 | \(s_2\) | False |
| \(s_2\) | 1 | 0 | \(s_3\) | False |
| \(s_3\) | 0 | -1 | \(s_4\) | False |
| \(s_4\) | 1 | 10 | \(s_5\) | True |

During training, randomly sample a mini-batch:

\[
\mathcal B\sim\operatorname{Uniform}(\mathcal D)
\]

```text
Environment
     │
     ▼
New experience (s,a,r,s',done)
     │
     ▼
┌─────────────────────────────┐
│       Replay Buffer         │
│                             │
│  Experience 1              │
│  Experience 2              │
│  Experience 3              │
│  ...                        │
│  Experience 50000          │
└─────────────────────────────┘
     │
     │ Random sampling
     ▼
Mini-batch of experiences
     │
     ▼
Neural network training
```

### 9.2 Mathematical interpretation

The replay-buffer training objective is:

\[
L(\theta)=
\mathbb E_{(s,a,r,s',d)\sim\mathcal D}
\left[
\frac12(y-Q(s,a;\theta))^2
\right]
\]

Random sampling gives a stochastic approximation to this expectation:

\[
L_B(\theta)=
\frac1{2B}\sum_{i=1}^B
(y_i-Q(s_i,a_i;\theta))^2
\]

For a fixed buffer and fixed target network, the uniformly sampled mini-batch gradient estimates the gradient of the empirical buffer objective.

Experience replay reduces temporal correlation, improves data efficiency through reuse of previous experiences, and exposes the network to a broader distribution of states.

It does not, however, guarantee that samples are independent or that DQN converges.

### 9.3 Python implementation

```python
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(
            (state, action, reward, next_state, done)
        )

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)
```

The replay buffer is effectively a dynamically generated training dataset.

---

## 10. Target Network

### 10.1 Why use two neural networks?

DQN maintains two neural networks with identical architectures.

| Network | Parameters | Purpose |
|---|---|---|
| Online network | \(\theta\) | Action selection and current Q-value prediction |
| Target network | \(\theta^-\) | Constructing training targets |

The online network is trained frequently.

The target network is held fixed for a period of time.

```text
State s                         Next state s'
   │                                  │
   ▼                                  ▼
Online Network                  Target Network
   θ                                  θ⁻
   │                                  │
   ▼                                  ▼
Q(s,a;θ)                        max Q(s',a';θ⁻)
   │                                  │
   │                                  ▼
   │                           y = r + γ max Q
   │                                  │
   └──────────────┬───────────────────┘
                  ▼
           Loss = ½(y-Q)²
                  │
                  ▼
           Backpropagation
                  │
                  ▼
          Update online θ
```

Only the online network receives gradients.

### 10.2 Hard target update

Every \(C\) training steps, copy the online network parameters to the target network.

\[
\boxed{\theta^-\leftarrow\theta}
\]

For example:

```python
if training_step % 500 == 0:
    target_net.load_state_dict(
        online_net.state_dict()
    )
```

During the intervening training steps:

\[
\theta^-=\text{constant}
\]

This makes the optimization problem closer to ordinary supervised learning.

### 10.3 Soft target update

An alternative is to gradually update the target network.

\[
\boxed{
\theta^-\leftarrow
\tau\theta+(1-\tau)\theta^-
}
\]

Typically, \(\tau\) is a small positive number.

For example:

\[
\tau=0.005
\]

Expanding the recurrence:

\[
\theta_t^-=
(1-\tau)^t\theta_0^-
+
\tau\sum_{k=1}^{t}(1-\tau)^{t-k}\theta_k
\]

This is an exponential moving average of historical online network parameters.

The target network behaves like a low-pass filter, reducing rapid fluctuations in the training target.

### 10.4 Connection to Bellman iteration

There is a particularly useful way to understand the target network.

Suppose the target network represents:

\[
Q_k
\]

We construct the regression target:

\[
y=r+\gamma\max_{a'}Q_k(s',a')
\]

Then train the online network to approximate:

\[
Q_{k+1}\approx\mathcal T^*Q_k
\]

After sufficient training, copy the online network into the target network.

Conceptually:

\[
Q_0
\xrightarrow{\mathcal T^*}
Q_1
\xrightarrow{\mathcal T^*}
Q_2
\xrightarrow{\mathcal T^*}
\cdots
\]

This resembles the **Fitted Q-Iteration** algorithm.

More precisely, with a restricted function class and a replay sampling distribution \(\mu\), we can think of the idealized update as:

\[
Q_{k+1}\approx
\Pi_\mu\mathcal T^*Q_k
\]

Where \(\Pi_\mu\) represents approximation or projection into the class of functions representable by the neural network.

Unlike the exact Bellman operator, this combined operation is not necessarily a contraction.

This explains both why DQN can work and why its convergence is not mathematically guaranteed in general.

---

## 11. Exploration: ε-greedy policy

DQN must balance exploration and exploitation.

The most common approach is the ε-greedy policy.

\[
a=
\begin{cases}
\text{random action},&\text{with probability }\epsilon\\
\arg\max_aQ(s,a;\theta),&\text{with probability }1-\epsilon
\end{cases}
\]

For a unique greedy action and \(m\) possible actions:

\[
\pi_\epsilon(a|s)=
\begin{cases}
1-\epsilon+\frac{\epsilon}{m},&a=a^*\\
\frac{\epsilon}{m},&a\neq a^*
\end{cases}
\]

Usually, we begin with a relatively high ε and gradually reduce it.

For example:

\[
\epsilon_t=
\epsilon_{\min}
+
(\epsilon_{\max}-\epsilon_{\min})
e^{-t/\lambda}
\]

Where:

\[
\epsilon_{\max}=1.0
\]

\[
\epsilon_{\min}=0.05
\]

\[
\lambda=5000
\]

| Training step | ε |
|---:|---:|
| 0 | 1.000 |
| 2,500 | 0.626 |
| 5,000 | 0.399 |
| 10,000 | 0.179 |
| 20,000 | 0.067 |
| 50,000 | 0.050 |

Early training emphasizes exploration. Later training increasingly exploits learned knowledge.

As with Multi-Armed Bandits, there is no universally optimal ε value for every reinforcement learning problem.

### Why is DQN off-policy?

The behavior policy that generates experience is ε-greedy:

\[
\pi_b=\pi_\epsilon
\]

But the policy implicitly used in the learning target is greedy:

\[
\pi_{\text{target}}(s')
=\arg\max_{a'}Q(s',a')
\]

Even if the agent actually takes a random action at the next state, DQN uses the maximum estimated Q-value when constructing the target.

This difference makes DQN an off-policy algorithm.

---

## 12. Complete DQN algorithm

The entire algorithm can be summarized as follows:

```text
Initialize online network Qθ
Initialize target network Qθ⁻ = Qθ
Initialize replay buffer D

For each episode:

    Initialize state s

    For each time step:

        1. Select action using ε-greedy policy

        2. Execute action in environment

        3. Observe reward r and next state s'

        4. Store (s,a,r,s',done) in replay buffer

        5. Randomly sample a mini-batch

        6. Calculate Bellman targets:

           y = r + γ(1-done) max Qθ⁻(s',a')

        7. Calculate current predictions:

           q = Qθ(s,a)

        8. Calculate loss:

           L = mean((y-q)²)

        9. Backpropagate and update θ

       10. Periodically copy θ to θ⁻

       11. Set s = s'

       12. Reduce ε
```

The two most important mathematical operations are:

\[
\boxed{
y_i=r_i+\gamma(1-d_i)
\max_{a'}Q(s_i',a';\theta^-)
}
\]

\[
\boxed{
\theta\leftarrow\theta-
\alpha\nabla_\theta
\frac1{2B}\sum_i
(y_i-Q(s_i,a_i;\theta))^2
}
\]

Everything else supports these operations.

---

## 13. Practical experiment: Implement DQN from scratch using PyTorch

I recommend starting with CartPole rather than Atari. CartPole has a continuous state space, a small discrete action space, and relatively low computational requirements. It allows you to concentrate on the algorithm itself without introducing CNNs or image preprocessing.

It should also be suitable for CPU-based experiments on your existing computer.

### 13.1 CartPole environment

The objective is to balance a pole on a movable cart.

```text
                /
               /  Pole
              /
         ┌─────────┐
         │  Cart   │
         └─O─────O─┘
──────────────────────────
       ←             →
     Action 0      Action 1
```

The state contains four continuous variables:

\[
s=
\begin{bmatrix}
x\\
\dot x\\
\theta\\
\dot\theta
\end{bmatrix}
\]

| Variable | Meaning |
|---|---|
| \(x\) | Cart position |
| \(\dot x\) | Cart velocity |
| \(\theta\) | Pole angle |
| \(\dot\theta\) | Pole angular velocity |

There are two actions: push left or push right.

The network architecture is:

```text
Input: 4
    │
Linear(4, 128)
    │
ReLU
    │
Linear(128, 128)
    │
ReLU
    │
Linear(128, 2)
    │
Output: [Q(left), Q(right)]
```

### 13.2 Install dependencies

```bash
uv pip install torch gymnasium numpy matplotlib
```

### 13.3 Complete training code

Save the following as `dqn.py`.

```python
import math
import random
from collections import deque

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# =====================================
# 1. Hyperparameters
# =====================================

SEED = 42

GAMMA = 0.99
LR = 1e-3

BATCH_SIZE = 64
BUFFER_SIZE = 50000
LEARNING_STARTS = 1000

EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 5000

TARGET_UPDATE = 500
NUM_EPISODES = 500

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# =====================================
# 2. Q-Network
# =====================================

class QNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# =====================================
# 3. Replay Buffer
# =====================================

class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, ns, terminated):
        self.buffer.append(
            (s, a, r, ns, terminated)
        )

    def sample(self, batch_size):

        batch = random.sample(
            self.buffer, batch_size
        )

        states, actions, rewards, next_states, dones = \
            zip(*batch)

        return (
            torch.as_tensor(
                np.array(states),
                dtype=torch.float32,
                device=DEVICE
            ),

            torch.as_tensor(
                actions,
                dtype=torch.long,
                device=DEVICE
            ),

            torch.as_tensor(
                rewards,
                dtype=torch.float32,
                device=DEVICE
            ),

            torch.as_tensor(
                np.array(next_states),
                dtype=torch.float32,
                device=DEVICE
            ),

            torch.as_tensor(
                dones,
                dtype=torch.float32,
                device=DEVICE
            )
        )

    def __len__(self):
        return len(self.buffer)


# =====================================
# 4. Initialize Environment
# =====================================

env = gym.make("CartPole-v1")
env.action_space.seed(SEED)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n


# =====================================
# 5. Initialize Networks
# =====================================

online_net = QNetwork(
    state_dim, action_dim
).to(DEVICE)

target_net = QNetwork(
    state_dim, action_dim
).to(DEVICE)

target_net.load_state_dict(
    online_net.state_dict()
)

target_net.requires_grad_(False)
target_net.eval()

optimizer = optim.Adam(
    online_net.parameters(),
    lr=LR
)

buffer = ReplayBuffer(BUFFER_SIZE)


# =====================================
# 6. Epsilon-Greedy Action Selection
# =====================================

def get_epsilon(step):

    return EPS_END + (
        EPS_START - EPS_END
    ) * math.exp(-step / EPS_DECAY)


def select_action(state, step):

    epsilon = get_epsilon(step)

    if random.random() < epsilon:
        return env.action_space.sample()

    state = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = online_net(state)

    return q_values.argmax(dim=1).item()


# =====================================
# 7. DQN Training Step
# =====================================

def train_step():

    if len(buffer) < LEARNING_STARTS:
        return None

    states, actions, rewards, next_states, dones = \
        buffer.sample(BATCH_SIZE)

    # Current Q(s, a)
    q_values = online_net(states)

    current_q = q_values.gather(
        dim=1,
        index=actions.unsqueeze(1)
    ).squeeze(1)

    # Bellman target
    with torch.no_grad():

        next_q = target_net(
            next_states
        ).max(dim=1).values

        target_q = rewards + (
            GAMMA * (1.0 - dones) * next_q
        )

    # Huber loss
    loss = F.smooth_l1_loss(
        current_q,
        target_q
    )

    optimizer.zero_grad()

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        online_net.parameters(),
        max_norm=10.0
    )

    optimizer.step()

    return loss.item()


# =====================================
# 8. Main Training Loop
# =====================================

global_step = 0

episode_rewards = []
training_losses = []

for episode in range(NUM_EPISODES):

    state, _ = env.reset(
        seed=SEED if episode == 0 else None
    )

    episode_reward = 0

    while True:

        action = select_action(
            state, global_step
        )

        next_state, reward, terminated, truncated, _ = \
            env.step(action)

        # Bootstrap through time-limit truncation,
        # but not through true terminal states.
        buffer.push(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        loss = train_step()

        if loss is not None:
            training_losses.append(loss)

        global_step += 1

        if global_step % TARGET_UPDATE == 0:

            target_net.load_state_dict(
                online_net.state_dict()
            )

        state = next_state
        episode_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(episode_reward)

    if (episode + 1) % 10 == 0:

        avg_reward = np.mean(
            episode_rewards[-10:]
        )

        print(
            f"Episode: {episode + 1:4d} | "
            f"Reward: {episode_reward:6.1f} | "
            f"Avg Reward: {avg_reward:6.1f} | "
            f"Epsilon: {get_epsilon(global_step):.3f}"
        )


# =====================================
# 9. Evaluate Greedy Policy
# =====================================

eval_rewards = []

for episode in range(20):

    state, _ = env.reset(seed=1000 + episode)
    total_reward = 0

    while True:

        with torch.no_grad():

            x = torch.as_tensor(
                state,
                dtype=torch.float32,
                device=DEVICE
            ).unsqueeze(0)

            action = online_net(x).argmax(dim=1).item()

        state, reward, terminated, truncated, _ = \
            env.step(action)

        total_reward += reward

        if terminated or truncated:
            break

    eval_rewards.append(total_reward)

print("Evaluation mean:", np.mean(eval_rewards))
print("Evaluation std:", np.std(eval_rewards))

env.close()


# =====================================
# 10. Save Model and Plot Results
# =====================================

torch.save(
    online_net.state_dict(),
    "dqn_cartpole.pth"
)

plt.figure(figsize=(10, 5))

plt.plot(
    episode_rewards,
    alpha=0.4,
    label="Episode reward"
)

window = 20

if len(episode_rewards) >= window:

    moving_avg = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        range(window - 1, len(episode_rewards)),
        moving_avg,
        label="Moving average (20 episodes)"
    )

plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("DQN Training on CartPole")
plt.legend()
plt.grid()
plt.savefig("dqn_rewards.png")
plt.show()
```

Run:

```bash
uv run dqn.py
```

---

## 14. Understanding the most important lines of code

Rather than treating the above implementation as a black box, concentrate on the following operations.

## 14.1 `online_net(states)`

```python
q_values = online_net(states)
```

Suppose the batch size is 3, and there are two actions.

The output might be:

```python
tensor([
    [2.1, 3.5],
    [4.2, 1.8],
    [0.5, 2.7]
])
```

Mathematically:

\[
\begin{bmatrix}
Q(s_1,a_0)&Q(s_1,a_1)\\
Q(s_2,a_0)&Q(s_2,a_1)\\
Q(s_3,a_0)&Q(s_3,a_1)
\end{bmatrix}
\]

The shape is:

```text
[batch_size, num_actions]
```

### 14.2 `gather()`

Suppose the actual actions stored in the replay buffer are:

```python
actions = tensor([1, 0, 1])
```

We only need the Q-value corresponding to the action actually taken.

```python
current_q = q_values.gather(
    1, actions.unsqueeze(1)
).squeeze(1)
```

Result:

```python
tensor([3.5, 4.2, 2.7])
```

This corresponds to:

\[
\begin{bmatrix}
Q(s_1,a_1)\\
Q(s_2,a_0)\\
Q(s_3,a_1)
\end{bmatrix}
\]

Only the selected action's output is directly supervised for each transition, although shared network parameters can affect other outputs as well.

### 14.3 `max(dim=1)`

Suppose the target network outputs:

```python
tensor([
    [4.0, 5.0],
    [2.0, 6.0],
    [3.0, 1.0]
])
```

Then:

```python
next_q = target_net(next_states).max(dim=1).values
```

Produces:

```python
tensor([5.0, 6.0, 3.0])
```

Mathematically:

\[
\max_{a'}Q(s_i',a';\theta^-)
\]

### 14.4 Constructing Bellman targets

Suppose:

```python
rewards = tensor([1.0, 2.0, -1.0])
dones   = tensor([0.0, 1.0, 0.0])
next_q  = tensor([5.0, 6.0, 3.0])
```

Using \(\gamma=0.9\):

```python
target_q = rewards + 0.9 * (1 - dones) * next_q
```

The result is:

\[
\begin{aligned}
y_1&=1+0.9\times5=5.5\\
y_2&=2+0.9\times0\times6=2\\
y_3&=-1+0.9\times3=1.7
\end{aligned}
\]

Therefore:

```python
target_q = tensor([5.5, 2.0, 1.7])
```

Notice that the second transition is terminal, so the future Q-value is ignored.

### 14.5 Why `torch.no_grad()` is essential

```python
with torch.no_grad():
    next_q = target_net(next_states).max(dim=1).values
    target_q = rewards + GAMMA * (1 - dones) * next_q
```

The Bellman target is treated as a fixed label during optimization.

We want:

\[
\nabla_\theta L
=
-\delta\nabla_\theta Q(s,a;\theta)
\]

We do not want gradients to propagate through the construction of the target.

This is related to the **semi-gradient** principle in TD learning.

### 14.6 Why use Huber loss instead of MSE?

The implementation uses:

```python
F.smooth_l1_loss(current_q, target_q)
```

For threshold 1, this loss has the following form:

\[
L(\delta)=
\begin{cases}
\frac12\delta^2,&|\delta|\leq1\\
|\delta|-\frac12,&|\delta|>1
\end{cases}
\]

Its derivative with respect to the TD error is:

\[
\frac{\partial L}{\partial\delta}
=
\begin{cases}
\delta,&|\delta|\leq1\\
\operatorname{sign}(\delta),&|\delta|>1
\end{cases}
\]

| Property | MSE | Huber loss |
|---|---|---|
| Small errors | Quadratic | Quadratic |
| Large errors | Quadratic | Linear |
| Sensitivity to outliers | High | Lower |
| Gradient for large TD errors | Unbounded | Bounded |
| Training stability | Can be sensitive | Often more robust |

Because the Bellman targets can occasionally contain large estimation errors, Huber loss is frequently useful in DQN.

---

## 15. Advanced DQN algorithms

### 15.1 Double DQN

#### The overestimation problem

Standard DQN uses:

\[
y=r+\gamma\max_{a'}Q(s',a';\theta^-)
\]

Suppose estimated Q-values contain random errors:

\[
\hat Q(s,a)=Q^*(s,a)+\varepsilon_a
\]

Even if the estimation errors have zero mean:

\[
\mathbb E[\varepsilon_a]=0
\]

It generally follows that:

\[
\boxed{
\mathbb E[\max_a\hat Q(s,a)]
\geq
\max_a\mathbb E[\hat Q(s,a)]
}
\]

This follows from the convexity of the maximum function and Jensen's inequality.

#### Numerical example

Suppose the true Q-values are:

\[
Q^*(s,a_1)=5,\qquad Q^*(s,a_2)=5
\]

Each estimate independently contains an error of either \(+1\) or \(-1\), with equal probability.

| Estimated \(Q(a_1)\) | Estimated \(Q(a_2)\) | Maximum | Probability |
|---:|---:|---:|---:|
| 6 | 6 | 6 | 0.25 |
| 6 | 4 | 6 | 0.25 |
| 4 | 6 | 6 | 0.25 |
| 4 | 4 | 4 | 0.25 |

The expected maximum is:

\[
\mathbb E[\max\hat Q]
=0.75\times6+0.25\times4
\]

\[
=5.5
\]

But the true maximum is 5.

The overestimation bias is:

\[
5.5-5=0.5
\]

The maximum operation tends to select actions with positive estimation errors.

#### Double DQN solution

Double DQN separates action selection from action evaluation.

First, use the online network to select the action:

\[
a^*=\arg\max_{a'}Q(s',a';\theta)
\]

Then use the target network to evaluate it:

\[
\boxed{
y_{\text{DDQN}}
=r+\gamma(1-d)
Q(s',a^*;\theta^-)
}
\]

Combining:

\[
\boxed{
y_{\text{DDQN}}
=r+\gamma(1-d)
Q\left(
s',
\arg\max_{a'}Q(s',a';\theta);
\theta^-
\right)
}
\]

In the previous implementation, only the target calculation needs to change:

```python
with torch.no_grad():

    next_actions = online_net(
        next_states
    ).argmax(dim=1, keepdim=True)

    next_q = target_net(
        next_states
    ).gather(
        1, next_actions
    ).squeeze(1)

    target_q = rewards + (
        GAMMA * (1 - dones) * next_q
    )
```

Double DQN reduces overestimation bias, although it does not necessarily eliminate it because the two networks are correlated.

### 15.2 Dueling DQN

In some states, knowing the value of the state is more important than distinguishing between actions.

Dueling DQN decomposes the Q-function into two components:

\[
Q(s,a)=V(s)+A(s,a)
\]

Where:

\[
V(s)
\]

represents the state-value component, and:

\[
A(s,a)
\]

represents the relative advantage of an action.

However, the decomposition is not uniquely identifiable. For any constant \(c\):

\[
V'(s)=V(s)+c
\]

\[
A'(s,a)=A(s,a)-c
\]

The resulting Q-value is unchanged.

A common solution is mean-centered aggregation:

\[
\boxed{
Q(s,a;\theta)=
V(s;\theta)+
\left[
A(s,a;\theta)
-\frac1{|\mathcal A|}
\sum_{a'}A(s,a';\theta)
\right]
}
\]

This makes the advantage outputs relative to their mean.

The network architecture becomes:

```text
             State s
                │
                ▼
        Shared Feature Network
                │
         ┌──────┴──────┐
         ▼             ▼
    Value Stream   Advantage Stream
         │             │
       V(s)       A(s,a₀), A(s,a₁) ...
         │             │
         └──────┬──────┘
                ▼
      Q(s,a) = V + A - mean(A)
```

PyTorch implementation:

```python
class DuelingQNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.features = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        self.value = nn.Linear(128, 1)

        self.advantage = nn.Linear(
            128, action_dim
        )

    def forward(self, x):

        h = self.features(x)

        value = self.value(h)

        advantage = self.advantage(h)

        return value + (
            advantage
            - advantage.mean(dim=1, keepdim=True)
        )
```

The learned value stream here corresponds to the mean of the represented Q-values under this aggregation; it is not necessarily the optimal state value \(\max_a Q^*(s,a)\).

### 15.3 Prioritized Experience Replay

Standard experience replay samples every stored transition with equal probability:

\[
P(i)=\frac1N
\]

But some experiences may contain more useful learning information than others.

A transition with a large TD error:

\[
|\delta_i|=|y_i-Q(s_i,a_i;\theta)|
\]

indicates a large difference between the current prediction and the training target.

Prioritized Experience Replay (PER) assigns priorities:

\[
p_i=|\delta_i|+\varepsilon_p
\]

The sampling probability is:

\[
\boxed{
P(i)=\frac{p_i^\alpha}
{\sum_kp_k^\alpha}
}
\]

Where \(\alpha\) controls the degree of prioritization.

| α | Sampling behavior |
|---:|---|
| 0 | Uniform sampling |
| 0.6 | Moderate prioritization |
| 1.0 | Direct proportional prioritization |

Nonuniform sampling changes the training distribution. Importance sampling weights can compensate for this:

\[
w_i=
\left(
\frac1{NP(i)}
\right)^\beta
\]

The weighted loss is:

\[
L(\theta)=
\frac1B\sum_{i=1}^B
w_i\ell(\delta_i)
\]

Here, \(\ell\) can be squared error or Huber loss.

When \(\beta=1\), unnormalized importance weights correct the sampling distribution back to the uniform replay objective.

### 15.4 N-step DQN

Standard DQN uses a one-step target:

\[
y_t^{(1)}
=R_{t+1}+\gamma\max_aQ(s_{t+1},a)
\]

A multi-step target uses several observed rewards before bootstrapping:

\[
\boxed{
y_t^{(n)}
=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+
\gamma^n\max_aQ(s_{t+n},a)
}
\]

This assumes no terminal state is reached within the \(n\) steps; otherwise, the target stops at termination.

For three steps:

\[
y_t^{(3)}
=R_{t+1}+\gamma R_{t+2}
+\gamma^2R_{t+3}
+\gamma^3\max_aQ(s_{t+3},a)
\]

This connects directly to the MC versus TD learning problem.

| Target | Bootstrapping | Typical characteristics |
|---|---|---|
| 1-step | Strong | Lower variance, more reliance on estimated values |
| 3-step | Moderate | Faster reward propagation |
| Large n | Weak | More observed rewards, potentially higher variance |
| Monte Carlo | None | Uses complete observed return |

An additional complication is that intermediate actions may come from a different behavior policy. Consequently, naive off-policy multi-step targets can introduce additional bias.

### 15.5 Distributional DQN and Rainbow

Traditional DQN estimates the expected return:

\[
Q(s,a)=\mathbb E[Z(s,a)]
\]

Distributional reinforcement learning instead models the distribution of the random return:

\[
Z(s,a)
\]

For example, two actions may have identical expected returns but very different return distributions.

| Action | Possible returns | Expected return |
|---|---|---:|
| A | Always 5 | 5 |
| B | 0 or 10 with equal probability | 5 |

Traditional DQN represents both actions with the same Q-value. Distributional DQN can distinguish their return distributions.

Rainbow DQN combines six improvements to DQN.

| Improvement | Purpose |
|---|---|
| Double DQN | Reduce overestimation |
| Dueling architecture | Improve value representation |
| Prioritized replay | Improve experience utilization |
| Multi-step learning | Accelerate reward propagation |
| Distributional RL | Model the return distribution |
| Noisy Networks | Improve exploration |

I recommend implementing Double DQN first, followed by Dueling DQN and PER, before attempting Rainbow.

---

## 16. Recommended experiments

Given your preference for learning reinforcement learning through mathematical derivation and practical experiments, I suggest treating the following experiments as an essential part of studying DQN.

### Experiment 1: Experience Replay ablation

Compare the following configurations:

| Group | Experience Replay | Target Network |
|---|---|---|
| A | No | No |
| B | Yes | No |
| C | No | Yes |
| D | Yes | Yes |

Keep the network architecture, learning rate, exploration schedule and environment interaction budget as consistent as possible.

Measure the mean episode reward, reward variance, maximum predicted Q-value, TD error and training stability.

**Expected result:** the full DQN configuration will often be more stable. However, CartPole is relatively simple, so the naive versions may also succeed. Failure is not guaranteed.

### Experiment 2: Target network update frequency

| Group | Target update interval |
|---|---:|
| A | 1 step |
| B | 100 steps |
| C | 500 steps |
| D | 1,000 steps |
| E | 5,000 steps |

When \(C=1\), the target network follows the online network closely.

When \(C\) is very large, the targets become increasingly stale.

The experiment investigates the trade-off between target stability and learning speed.

### Experiment 3: ε-greedy exploration

| Group | Exploration strategy |
|---|---|
| A | Fixed ε = 0.01 |
| B | Fixed ε = 0.1 |
| C | Fixed ε = 0.3 |
| D | Fixed ε = 0.5 |
| E | Decay from 1.0 to 0.05 |

Measure training rewards and greedy evaluation rewards separately.

This distinction matters because a well-trained Q-network may still receive relatively low training rewards if ε remains high.

### Experiment 4: Discount factor

Compare:

\[
\gamma\in\{0.5,0.9,0.95,0.99,0.999\}
\]

The approximate effective planning horizon is:

\[
H\approx\frac1{1-\gamma}
\]

| γ | Approximate effective horizon |
|---:|---:|
| 0.5 | 2 |
| 0.9 | 10 |
| 0.95 | 20 |
| 0.99 | 100 |
| 0.999 | 1,000 |

A higher discount factor emphasizes long-term rewards but can also increase sensitivity to errors in future value estimates.

### Experiment 5: DQN versus Double DQN

Implement both target calculations and compare them using the same environment and hyperparameters.

In addition to reward curves, compare predicted Q-values with independently estimated discounted returns.

For CartPole, each reward is 1 until termination or the episode limit. With \(\gamma=0.99\), the infinite-horizon discounted return cannot exceed:

\[
\frac1{1-0.99}=100
\]

Predictions significantly above 100 therefore provide a clear indication of overestimation in this environment.

### Experiment 6: MSE versus Huber loss

Replace:

```python
loss = F.smooth_l1_loss(current_q, target_q)
```

With:

```python
loss = F.mse_loss(current_q, target_q)
```

Compare the loss curve, gradient norms, Q-value estimates and evaluation performance.

### Experiment methodology

For meaningful comparisons, run each configuration using multiple random seeds, such as:

```python
seeds = [0, 1, 2, 3, 4]
```

Calculate the mean learning curve:

\[
\bar R_t=\frac1N\sum_{i=1}^NR_t^{(i)}
\]

And the standard deviation:

\[
\sigma_t=
\sqrt{
\frac1N\sum_{i=1}^N
(R_t^{(i)}-\bar R_t)^2
}
\]

Plot the mean reward and a shaded region representing variability across seeds.

A single training run is generally insufficient to determine whether one reinforcement learning algorithm is better than another.

The code above is a learning-oriented implementation. I selected CartPole, CPU execution, Huber loss and hard target updates as practical defaults. I have not executed the training here, so the expected experimental outcomes are hypotheses rather than measured results.

---

## 17. Recommended books, papers and courses

| Resource | Recommended content |
|---|---|
| Reinforcement Learning: An Introduction | Chapters 6, 9, 10 and 11 |
| David Silver's Reinforcement Learning Course | Model-free control and value function approximation |
| Berkeley CS285 | Deep RL and Deep Q-Learning |
| Original DQN paper | Experience replay and target networks |
| Double DQN paper | Mathematical analysis of overestimation |

### Books and courses

- [Sutton and Barto — Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)
- [David Silver — Reinforcement Learning Course](https://www.davidsilver.uk/teaching/?utm_source=chatgpt.com)
- [Berkeley CS285 — Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/?utm_source=chatgpt.com)
- [PyTorch DQN Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html?utm_source=chatgpt.com)

### Important research papers

| Year | Paper | Main contribution |
|---|---|---|
| 2013 | [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602?utm_source=chatgpt.com) | Early DQN |
| 2015 | [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236?utm_source=chatgpt.com) | Landmark DQN implementation |
| 2015 | [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461?utm_source=chatgpt.com) | Double DQN |
| 2015 | [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952?utm_source=chatgpt.com) | Prioritized sampling |
| 2015 | [Dueling Network Architectures for Deep Reinforcement Learning](https://arxiv.org/abs/1511.06581?utm_source=chatgpt.com) | Value and advantage streams |
| 2017 | [A Distributional Perspective on Reinforcement Learning](https://arxiv.org/abs/1707.06887?utm_source=chatgpt.com) | Distributional RL |
| 2017 | [Rainbow: Combining Improvements in Deep Reinforcement Learning](https://arxiv.org/abs/1710.02298?utm_source=chatgpt.com) | Combined DQN improvements |

---

## 18. Suggested two-week learning plan

| Day | Theory | Practical task |
|---|---|---|
| 1 | Bellman optimality equation | Derive the equation independently |
| 2 | Tabular Q-Learning | Implement GridWorld |
| 3 | Function approximation | Replace Q-table with a linear model |
| 4 | Neural network approximation | Implement naive Deep Q-Learning |
| 5 | Experience Replay | Implement replay buffer |
| 6 | Target Network | Implement hard and soft updates |
| 7 | Complete DQN | Train CartPole |
| 8 | ε-greedy | Compare exploration strategies |
| 9 | Discount factor | Compare different γ values |
| 10 | Training stability | Compare target update frequencies |
| 11 | Double DQN | Investigate overestimation |
| 12 | Dueling DQN | Implement the two-stream network |
| 13 | Prioritized Replay | Implement weighted sampling |
| 14 | Review | Compare results across multiple seeds |

## 19. Self-assessment questions

After completing the experiments, try answering these questions without referring to the implementation.

| Difficulty | Question |
|---|---|
| Basic | Why does DQN output Q-values rather than action probabilities? |
| Basic | Why is Softmax unnecessary in DQN's output layer? |
| Basic | How does DQN select an action? |
| Intermediate | How is the Bellman equation converted into a neural network loss function? |
| Intermediate | Why does DQN require `torch.no_grad()` when constructing its target? |
| Intermediate | Why is DQN an off-policy algorithm? |
| Intermediate | Why does experience replay improve training stability? |
| Intermediate | Why does the target network improve training stability? |
| Advanced | Why does the Bellman contraction proof not guarantee DQN convergence? |
| Advanced | Why does the maximum operation introduce overestimation bias? |
| Advanced | How does Double DQN reduce this bias? |
| Advanced | How does n-step DQN relate to MC and TD learning? |
| Advanced | Why does prioritized replay require importance sampling? |

---

## 20. Final mathematical summary

If you remember only five equations from this explanation, remember these.

### 1. Bellman optimality equation

\[
Q^*(s,a)=
\mathbb E[
r+\gamma\max_{a'}Q^*(s',a')
]
\]

### 2. Tabular Q-Learning

\[
Q(s,a)\leftarrow
Q(s,a)+\alpha\delta
\]

### 3. DQN target

\[
y=r+\gamma(1-d)
\max_{a'}Q(s',a';\theta^-)
\]

### 4. DQN loss

\[
L(\theta)=
\frac1{2B}\sum_{i=1}^B
(y_i-Q(s_i,a_i;\theta))^2
\]

### 5. DQN parameter update

\[
\theta\leftarrow\theta+
\frac{\alpha}{B}
\sum_{i=1}^B
\delta_i\nabla_\theta Q(s_i,a_i;\theta)
\]

The last two equations describe the squared-error, plain gradient descent formulation; practical implementations may use Huber loss and Adam instead.

The entire conceptual development can be reduced to:

```text
Bellman Equation
       ↓
Sample-based Bellman Target
       ↓
TD Error
       ↓
Q-Learning
       ↓
Neural Network Function Approximation
       ↓
Gradient Descent
       ↓
Experience Replay + Target Network
       ↓
DQN
```

**The deepest insight is that DQN converts a reinforcement learning fixed-point problem into a sequence of approximate supervised learning problems.**

The environment provides experience, the Bellman equation generates training labels, and the neural network learns to approximate the optimal action-value function.

Once you understand this connection between Bellman iteration, function approximation and gradient descent, you have established the mathematical foundation needed to study more advanced reinforcement learning algorithms such as Actor-Critic, DDPG, TD3, SAC and PPO.
