# SARSA and Q-learning on the cliff walking environment.

import numpy as np
import matplotlib.pyplot as plt

"""
------------------------------------

 .  .  .  .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .  .  .  .
 S  X  X  X  X  X  X  X  X  X  X  G

------------------------------------
Symbol  Meaning
S       Start
G       Goal
X       Cliff
.       Safe Area

The agent can move up, down, left, or right.
A standard move incurs a reward of -1, while falling off a cliff results in a reward of -100 and returns the agent to the starting position. 
Reaching the goal terminates the current episode.
The objective is to reach the goal while accumulating the highest possible total reward.
"""
class CliffWalkingEnvironment:
    def __init__(self):
        self.rows = 4
        self.cols = 12
        self.start_state = (3, 0)
        self.terminal_state = (3, 11)
        self.cliff_states = [(3, i) for i in range(1, 11)]
        self.current_state = self.start_state

    def reset(self):
        self.current_state = self.start_state
        return self.current_state

    def step(self, action):
        row, col = self.current_state
        if action == 'up':
            next_state = (max(row - 1, 0), col)
        elif action == 'down':
            next_state = (min(row + 1, self.rows - 1), col)
        elif action == 'left':
            next_state = (row, max(col - 1, 0))
        elif action == 'right':
            next_state = (row, min(col + 1, self.cols - 1))
        else:
            raise ValueError("Invalid action. Use 'up', 'down', 'left', or 'right'.")

        if next_state in self.cliff_states:
            reward = -100
            done = True
            next_state = self.start_state
        elif next_state == self.terminal_state:
            reward = 0
            done = True
        else:
            reward = -1
            done = False

        self.current_state = next_state
        return next_state, reward, done

    def print_environment(self):
        for row in range(self.rows):
            for col in range(self.cols):
                if (row, col) == self.start_state:
                    print('S', end=' ')
                elif (row, col) == self.terminal_state:
                    print('G', end=' ')
                elif (row, col) in self.cliff_states:
                    print('X', end=' ')
                else:
                    print('.', end=' ')
            print()

# implement ε-greedy Policy
def epsilon_greedy_policy(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.choice(['up', 'down', 'left', 'right'])
    else:
        row, col = state
        actions = ['up', 'down', 'left', 'right']
        q_values = [Q[row, col, a] for a in range(4)]
        max_q = np.max(q_values)
        best_actions = [actions[i] for i in range(4) if q_values[i] == max_q]
        return np.random.choice(best_actions)

# implement SARSA algorithm
def sarsa(env, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    Q = np.zeros((env.rows, env.cols, 4))  # Q-values for each state-action pair
    rewards = []
    for episode in range(num_episodes):
        state = env.reset()
        action = epsilon_greedy_policy(Q, state, epsilon)
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            next_action = epsilon_greedy_policy(Q, next_state, epsilon)
            row, col = state
            next_row, next_col = next_state
            action_index = ['up', 'down', 'left', 'right'].index(action)
            next_action_index = ['up', 'down', 'left', 'right'].index(next_action)
            Q[row, col, action_index] += alpha * (reward + gamma * Q[next_row, next_col, next_action_index] - Q[row, col, action_index])
            state = next_state
            action = next_action
            rewards.append(reward)
    return Q, rewards

# implement Q-learning algorithm
def q_learning(env, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    Q = np.zeros((env.rows, env.cols, 4))  # Q-values for each state-action pair
    rewards = []
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            action = epsilon_greedy_policy(Q, state, epsilon)
            next_state, reward, done = env.step(action)
            row, col = state
            next_row, next_col = next_state
            action_index = ['up', 'down', 'left', 'right'].index(action)
            Q[row, col, action_index] += alpha * (reward + gamma * np.max(Q[next_row, next_col]) - Q[row, col, action_index])
            state = next_state
            rewards.append(reward)
    return Q, rewards

# Train and plot the results
def plot_results(Q_sarsa, Q_q_learning):
    # Plotting the Q-values for SARSA
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('SARSA Q-values')
    plt.imshow(np.max(Q_sarsa, axis=2), cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.xticks(range(12))
    plt.yticks(range(4))
    plt.xlabel('Columns')
    plt.ylabel('Rows')

    # Plotting the Q-values for Q-learning
    plt.subplot(1, 2, 2)
    plt.title('Q-learning Q-values')
    plt.imshow(np.max(Q_q_learning, axis=2), cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.xticks(range(12))
    plt.yticks(range(4))
    plt.xlabel('Columns')
    plt.ylabel('Rows')

    plt.tight_layout()
    plt.show()

def plot_rewards(rewards_sarsa, rewards_q_learning):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.title('SARSA Rewards')
    plt.plot(rewards_sarsa)
    plt.xlabel('Steps')
    plt.ylabel('Reward')

    plt.subplot(1, 2, 2)
    plt.title('Q-learning Rewards')
    plt.plot(rewards_q_learning)
    plt.xlabel('Steps')
    plt.ylabel('Reward')

    plt.tight_layout()
    plt.show()

# print the optimal policy derived from Q-values
def print_optimal_policy(Q, env):
    policy = np.full((env.rows, env.cols), ' ')
    actions = ['up', 'down', 'left', 'right']
    for row in range(env.rows):
        for col in range(env.cols):
            if (row, col) == env.terminal_state:
                policy[row, col] = 'G'
            elif (row, col) in env.cliff_states:
                policy[row, col] = 'X'
            else:
                best_action_index = np.argmax(Q[row, col])
                policy[row, col] = actions[best_action_index][0].upper()  # Use first letter of action
    print("{} Optimal Policy:".format("SARSA" if Q is Q_sarsa else "Q-learning"))
    for row in policy:
        # Using . ↑  ← →  ↓ replecement for better visualization
        row = ['↑' if x == 'U' else '↓' if x == 'D' else '←' if x == 'L' else '→' if x == 'R' else x for x in row]
        print(' '.join(row))

if __name__ == "__main__":
    env = CliffWalkingEnvironment()
    Q_sarsa, rewards_sarsa = sarsa(env, num_episodes=1000, alpha=0.5, gamma=0.9, epsilon=0.1)
    Q_q_learning, rewards_q_learning = q_learning(env, num_episodes=1000, alpha=0.5, gamma=0.9, epsilon=0.1)
    print_optimal_policy(Q_sarsa, env)
    print_optimal_policy(Q_q_learning, env)
    plot_results(Q_sarsa, Q_q_learning)
    plot_rewards(rewards_sarsa, rewards_q_learning)
