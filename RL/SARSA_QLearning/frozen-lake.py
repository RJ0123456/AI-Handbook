# Frozen Lake Environment with SARSA and Q-learning algorithms
import numpy as np
import gymnasium as gym

# Need pip install gymnasium[toy-box] to install the FrozenLake environment
class FrozenLake:

    def __init__(self, success_rate=1.0/3.0) -> None:
        self.env = self.make_env()

    def make_env(self, map_name="4x4", is_slippery=True, success_rate=1.0/3.0, render_mode="ansi", reward_schedule=(1.0, 0.0, 0.0)):
        env = gym.make("FrozenLake-v1",
                    map_name=map_name,
                    is_slippery=is_slippery, 
                    success_rate=success_rate, #1.0/3.0,
                    reward_schedule=reward_schedule,
                    render_mode=render_mode)
        return env

    def print_env(self):
        self.env.reset()
        print(self.env.render())

    def print_policy(self, Q, title):
        print(title)
        tiles = self.env.unwrapped.desc
        rows, columns = tiles.shape
        action_symbols = ("←", "↓", "→", "↑")

        for row in range(rows):
            policy_row = []
            for column in range(columns):
                tile = tiles[row, column].decode("utf-8")
                if tile in ("H", "G"):
                    policy_row.append(tile)
                else:
                    state = row * columns + column
                    best_action = int(np.argmax(Q[state]))
                    policy_row.append(action_symbols[best_action])
            print(" ".join(policy_row))

    def demo_policy(self, Q):
        env_ = self.make_env(render_mode="human")
        state = env_.reset()[0]
        done = False
        while not done:
            best_actions = np.flatnonzero(Q[state] == np.max(Q[state]))
            action = np.random.choice(best_actions)
            next_state, reward, done, _, _ = env_.step(action)
            state = next_state

        env_.close()

    # SARSA algorithm
    def sarsa(self, num_episodes=500, alpha=0.1, gamma=1.0, espilon=0.1):
        # Q-values for each state-action pair
        # Table: Q_pi(state, action)
        Q = np.zeros((self.env.observation_space.n, self.env.action_space.n))
        rewards = []
        for episode in range(num_episodes):
            state = self.env.reset()[0]
            terminated  = False
            action = self.epsilon_greedy_policy(Q=Q, state=state, espilon=espilon)
            while not terminated:
                next_state, reward, terminated, _, _ = self.env.step(action)
                next_action = self.epsilon_greedy_policy(Q=Q, state=state, espilon=espilon)
                next_action = self.epsilon_greedy_policy(Q=Q, state=next_state, espilon=espilon)
                Q[state, action] += alpha * (reward + gamma * Q[next_state, next_action] - Q[state, action])
                state = next_state
                action = next_action
                rewards.append(reward)
  
        return Q, rewards

    # Q-learning algorithm
    def qlearning(self,  num_episodes=500, alpha=0.1, gamma=1.0, espilon=0.1):
        # Q_values for each state-action pair
        # Table: Q_pi(state, action)
        Q = np.zeros((self.env.observation_space.n, self.env.action_space.n))
        rewards = []
        for episode in range(num_episodes):
            state = self.env.reset()[0]
            terminated = False
            while not terminated:
                action = self.epsilon_greedy_policy(Q=Q, state=state, espilon=espilon)
                next_state, reward, terminated, _, _ = self.env.step(action)
                Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
                state = next_state
                rewards.append(reward)

        return Q, rewards
    
    def epsilon_greedy_policy(self, Q, state, espilon):
        if np.random.rand() < espilon:
            return np.random.randint(self.env.action_space.n)
        else:
            best_actions = np.flatnonzero(Q[state] == np.max(Q[state]))
            return np.random.choice(best_actions)

if __name__ == "__main__":
    fronzen_lake = FrozenLake(success_rate=0.6)
    q_sarsa, rewards_sarsa = fronzen_lake.sarsa(num_episodes=1000, alpha=0.1, gamma=0.9, espilon=0.1)
    q_q_learning, rewards_q_learning = fronzen_lake.qlearning(num_episodes=1000, alpha=0.1, gamma=0.9, espilon=0.1)
    fronzen_lake.print_env()
    fronzen_lake.print_policy(Q=q_sarsa, title="SARSA")
    fronzen_lake.print_policy(Q=q_sarsa, title="QLearning")
    fronzen_lake.demo_policy(Q=q_sarsa)
    fronzen_lake.demo_policy(Q=q_q_learning)
