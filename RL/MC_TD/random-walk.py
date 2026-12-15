# Random Walk
# MC and TD methods for estimating the value function of a random walk problem.
import numpy as np
import matplotlib.pyplot as plt

"""
End L ◄──► A ◄──► B ◄──► C ◄──► D ◄──► E ◄──► End R
0                                              +1
"""
class RandomWalkEnvironment:
    def __init__(self):
        self.states = np.arange(1, 6)  # States 1 to 5
        self.start_state = 3
        self.terminal_states = [0, 6]  # Terminal states
        self.current_state = self.start_state

    def reset(self):
        self.current_state = self.start_state
        return self.current_state

    def step(self, action):
        if action == 'left':
            next_state = self.current_state - 1
        elif action == 'right':
            next_state = self.current_state + 1
        else:
            raise ValueError("Invalid action. Use 'left' or 'right'.")

        if next_state in self.terminal_states:
            reward = 0 if next_state == 0 else 1
            done = True
        else:
            reward = 0
            done = False

        self.current_state = next_state
        return next_state, reward, done


def initialize_true_values():
    true_values = np.zeros(7)  # States 0 to 6
    true_values[1:6] = np.array([1/6, 2/6, 3/6, 4/6, 5/6])  # True values for states 1 to 5
    return true_values

def calculate_rmse(estimated_values, true_values):
    num_states = len(estimated_values)
    return np.sqrt(np.mean(1/num_states * (estimated_values - true_values) ** 2))

# train MC
def train_mc(env, num_episodes=1000):
    value_estimates = np.zeros(7)  # States 0 to 6
    returns_count = np.zeros(7)

    for episode in range(num_episodes):
        state = env.reset()
        episode_states = []
        episode_rewards = []

        done = False
        while not done:
            action = np.random.choice(['left', 'right'])
            next_state, reward, done = env.step(action)
            episode_states.append(state)
            episode_rewards.append(reward)
            state = next_state

        # Every visit MC.
        G = 0
        for t in reversed(range(len(episode_states))):
            G += episode_rewards[t]
            state_t = episode_states[t]
            returns_count[state_t] += 1
            value_estimates[state_t] += (G - value_estimates[state_t]) / returns_count[state_t]

    return value_estimates

# train TD
def train_td(env, num_episodes=1000, alpha=0.1):
    value_estimates = np.zeros(7)  # States 0 to 6

    for episode in range(num_episodes):
        state = env.reset()
        done = False

        while not done:
            action = np.random.choice(['left', 'right'])
            next_state, reward, done = env.step(action)
            value_estimates[state] += alpha * (reward + value_estimates[next_state] - value_estimates[state])
            state = next_state

    return value_estimates

# Run experiments and plot learning curves
def run_experiments(num_runs=100, num_episodes=1000):
    env = RandomWalkEnvironment()
    true_values = initialize_true_values()

    mc_rmse = np.zeros(num_episodes)
    td_rmse = np.zeros(num_episodes)

    for run in range(num_runs):
        mc_values = train_mc(env, num_episodes)
        td_values = train_td(env, num_episodes)

        mc_rmse += calculate_rmse(mc_values, true_values)
        td_rmse += calculate_rmse(td_values, true_values)

        # for debugging purposes, print the first few estimated values every 10 runs
        if (run + 1) % 10 == 0:
            print(f"mc_values: {mc_values[1:6]}, td_values: {td_values[1:6]}")

    mc_rmse /= num_runs
    td_rmse /= num_runs

    plt.plot(mc_rmse, label='MC RMSE')
    plt.plot(td_rmse, label='TD RMSE')
    plt.xlabel('Episodes')
    plt.ylabel('RMSE')
    plt.title('Learning Curves for MC and TD Methods')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_experiments()
