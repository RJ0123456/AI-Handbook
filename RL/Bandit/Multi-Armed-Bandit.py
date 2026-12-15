# Exploitation and Exploration in Multi-Armed Bandit Problem
# epsilon-greedy strategy for balancing exploration and exploitation.
# Robbins-Monro(RM) stochastic approximation algorithm for updating the estimated value of each arm.
import numpy as np
import matplotlib.pyplot as plt

class BanditEnvironment:
    def __init__(self, n_arms=10, mean=0, std_dev=1.0):
        self.n_arms = n_arms
        self.probabilities = np.random.normal(mean, std_dev, n_arms)  # Normal distribution for each arm
        self.probabilities = np.clip(self.probabilities, 0, 1)  # Ensure probabilities are between 0 and 1
       
    def pull_arm(self, arm):
        """Simulate pulling an arm and return a reward (1 or 0) based on the arm's probability."""
        if arm < 0 or arm >= self.n_arms:
            raise ValueError("Arm index out of bounds.")
        return 1 if np.random.rand() < self.probabilities[arm] else 0

class EpsilonGreedyAgent:
    def __init__(self, n_arms=10, epsilon=0.1):
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.counts = np.zeros(n_arms)  # Count of pulls for each arm
        self.Q = np.zeros(n_arms)  # Estimated value for each arm

    def select_arm(self):
        """Select an arm to pull based on the epsilon-greedy strategy."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_arms)  # Explore: random arm
        else:
            return np.argmax(self.Q)  # Exploit: best known arm

    def update(self, arm, reward):
        """Update the estimated value of the selected arm based on the received reward."""
        self.counts[arm] += 1
        n = self.counts[arm]
        value = self.Q[arm]
        # Mean estimate update formula: Q_new = Q_old + (reward - Q_old) / n. 
        # The mean estimate is not a weighted average of the rewards received from that arm, but rather an incremental update that adjusts the estimate based on the new reward and the number of times the arm has been pulled. 
        # Pro: This approach allows for efficient updating without storing all past rewards.
        # The algorithm is Stochastic Approximation [Stochastic iteration Algorithm].
        #
        # Update the estimated value using incremental formula
        new_value = value + (reward - value) / n
        self.Q[arm] = new_value

    def print_estimates(self):
        """Print the estimated values and counts for each arm."""
        print("Estimated values (Q):", self.Q)
        print("Counts of pulls:", self.counts)

def experiment(n_arms=10, epsilon=0.1, n_steps=1000):
    env = BanditEnvironment(n_arms)
    agent = EpsilonGreedyAgent(n_arms, epsilon)

    rewards = np.zeros(n_steps)
    for step in range(n_steps):
        arm = agent.select_arm()
        reward = env.pull_arm(arm)
        agent.update(arm, reward)
        rewards[step] = reward

    print("Experiment completed with epsilon =", epsilon)
    print("True probabilities of each arm:\n", env.probabilities)
    agent.print_estimates()
    print("Total reward accumulated:", np.sum(rewards))
    print("\n")
    return rewards, env.probabilities

def run_diff_epsilon_experiments(n_arms=10, n_steps=1000, epsilons=[0, 0.01, 0.1, 0.2, 0.5]):
    plt.figure(figsize=(12, 6))
    for epsilon in epsilons:
        rewards, probabilities = experiment(n_arms, epsilon, n_steps)
        plt.plot(np.cumsum(rewards), label=f'Epsilon={epsilon}')

    plt.title('Cumulative Reward over Time for Different Epsilon Values')
    plt.xlabel('Steps')
    plt.ylabel('Cumulative Reward')
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    n_arms = 10
    epsilon = 0.1
    n_steps = 1000

    # Run experiments with different epsilon values
    run_diff_epsilon_experiments(n_arms, n_steps, epsilons=[0, 0.01, 0.1, 0.2, 0.5])
