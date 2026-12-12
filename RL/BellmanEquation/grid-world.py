# Model Base. Determistic Action, Deterministic Transition, Deterministic Reward
# Value iteration and policy iteration for a simple grid world environment
from typing import Optional
from matplotlib.pylab import size
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch

class GridWorldEnv(gym.Env):
    def __init__(self, size=(5, 5)):
        super(GridWorldEnv, self).__init__()
        # The size of the square grid (5x5 by default)
        self.size = size
        self.n_states = size[0] * size[1]  # Total number of states in the grid

        # Initialize positions - will be set randomly in reset()
        self._agent_location = np.array([0, 0], dtype=np.int32)
        self._target_location = np.array([size[0] - 1, size[1] - 1], dtype=np.int32)

        # Define what the agent can observe
        # Dict space gives us structured, human-readable observations
        self.observation_space = gym.spaces.Dict(
            {
                "agent": gym.spaces.Box(0, size[0] - 1, shape=(2,)),   # [x, y] coordinates
                "target": gym.spaces.Box(0, size[1] - 1, shape=(2,)),  # [x, y] coordinates
            }
        )

        # Define what actions are available (4 directions)
        self.action_space = gym.spaces.Discrete(4)

        # Map action numbers to actual movements on the grid
        # This makes the code more readable than using raw numbers
        self._action_to_direction = {
            0: np.array([0, 1]),   # Move right (column + 1)
            1: np.array([-1, 0]),  # Move up (row - 1)
            2: np.array([0, -1]),  # Move left (column - 1)
            3: np.array([1, 0]),   # Move down (row + 1)
        }

    def _get_obs(self):
        """Convert internal state to observation format.

        Returns:
            dict: Observation with agent and target positions
        """
        return {"agent": self._agent_location, "target": self._target_location}

    def _get_info(self):
        """Compute auxiliary information for debugging.

        Returns:
            dict: Info with distance between agent and target
        """
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start a new episode.

        Args:
            seed: Random seed for reproducible episodes
            options: Additional configuration (unused in this example)

        Returns:
            tuple: (observation, info) for the initial state
        """
        # IMPORTANT: Must call this first to seed the random number generator
        super().reset(seed=seed)

        # Randomly place the agent anywhere on the grid
        self._agent_location = self.np_random.integers(0, self.size[0], size=2, dtype=int)

        # Randomly place target, ensuring it's different from agent position
        self._target_location = self._agent_location
        while np.array_equal(self._target_location, self._agent_location):
            self._target_location = self.np_random.integers(
                0, self.size[1], size=2, dtype=int
            )

        observation = self._get_obs()
        info = self._get_info()

        return observation, info
    
    def step(self, action):
        """Execute one timestep within the environment.

        Args:
            action: The action to take (0-3 for directions)

        Returns:
            tuple: (observation, reward, terminated, truncated, info)
        """
        # Map the discrete action (0-3) to a movement direction
        direction = self._action_to_direction[action]

        # Update agent position, ensuring it stays within grid bounds
        # np.clip prevents the agent from walking off the edge
        self._agent_location = self._agent_location + direction
        self._agent_location = np.clip(
            self._agent_location, 0, self.size[0] - 1 # row and column indices must be within grid bounds
        )

        # Check if agent reached the target
        terminated = np.array_equal(self._agent_location, self._target_location)

        # We don't use truncation in this simple environment
        # (could add a step limit here if desired)
        truncated = False

        # Simple reward structure: +1 for reaching target, 0 otherwise
        # Alternative: could give small negative rewards for each step to encourage efficiency
        reward = 1 if terminated else 0

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def render(self):
        """Render the current state of the environment to the console."""
        grid = np.full(self.size, ".", dtype=str)  # Empty cells represented by '.'
        grid[tuple(self._target_location)] = "T"    # Target represented by 'T'
        grid[tuple(self._agent_location)] = "A"     # Agent represented by 'A'

        print("\n".join(" ".join(row) for row in grid))
        print()  # Add an empty line for better readability

    def is_terminal(self):
        """Check if the current state is terminal (agent reached target).

        Returns:
            bool: True if terminal, False otherwise
        """
        return np.array_equal(self._agent_location, self._target_location)

# Value iteration algorithm
# Find the fixed point of the Bellman expectation operator. [the contraction mapping]
def value_iteration(env, gamma=0.90, theta=1e-6, max_iterations=1000):
    """Perform value iteration to find the optimal value function.

    Args:
        env: The environment to perform value iteration in
        gamma: Discount factor for future rewards
        theta: Threshold for determining convergence

    Returns:
        np.ndarray: Optimal value function for each state
    """
    V = np.zeros((env.size[0], env.size[1]))  # Initialize value function for each state
    iteration = 0

    while iteration < max_iterations:
        delta = 0
        for i in range(env.size[0]): # Loop over each row of the grid
            for j in range(env.size[1]): # Loop over each column of the grid
                old_value = V[i, j]
                new_value = 0
                action_values = []

                # Evaluate all possible actions from this state
                for action in range(env.action_space.n):
                    # Simulate taking the action and getting the next state and reward
                    env._agent_location = np.array([i, j])
                    observation, reward, terminated, truncated, info = env.step(action)
                    next_state_index = tuple(env._agent_location)
                    action_values.append(reward + gamma * V[next_state_index])

                # maximize over all actions to find the best action value
                new_value = max(action_values)
                # Update the value function for this state
                V[i, j] = new_value
                # Track the maximum change across all states for convergence check
                delta = max(delta, abs(old_value - V[i, j]))

        iteration += 1
        if delta < theta:
            break

    return V, iteration

# Policy iteration algorithm
# Find the fixed point of the Bellman expectation operator. [the contraction mapping]
def policy_iteration(env, gamma=0.90, theta=1e-6, max_iterations=1000):
    """Perform policy iteration to find the optimal policy.

    Args:
        env: The environment to perform policy iteration in
        gamma: Discount factor for future rewards
        theta: Threshold for determining convergence

    Returns:
        tuple: (optimal_policy, optimal_value_function)
    """
    # Initialize a random policy (uniformly random actions)
    policy = np.random.choice(env.action_space.n, size=(env.size[0], env.size[1]))
    V = np.zeros((env.size[0], env.size[1]))  # Initialize value function

    iteration = 0
    while iteration < max_iterations:
        # Policy Evaluation Step
        while True:
            delta = 0
            for i in range(env.size[0]): # Loop over each row of the grid
                for j in range(env.size[1]): # Loop over each column of the grid
                    old_value = V[i, j]
                    action = policy[i, j]
                    env._agent_location = np.array([i, j])
                    observation, reward, terminated, truncated, info = env.step(action)
                    next_state_index = tuple(env._agent_location)
                    V[i, j] = reward + gamma * V[next_state_index]
                    delta = max(delta, abs(old_value - V[i, j]))
            if delta < theta:
                break

        # Policy Improvement Step
        policy_stable = True
        for i in range(env.size[0]): # Loop over each row of the grid
            for j in range(env.size[1]): # Loop over each column of the grid
                old_action = policy[i, j]
                action_values = []
                for action in range(env.action_space.n):
                    env._agent_location = np.array([i, j])
                    observation, reward, terminated, truncated, info = env.step(action)
                    next_state_index = tuple(env._agent_location)
                    action_values.append(reward + gamma * V[next_state_index])
                best_action = np.argmax(action_values)
                policy[i, j] = best_action
                if old_action != best_action:
                    policy_stable = False

        if policy_stable:
            break

    return policy, V

def visualize_value_function(V):
    """Visualize the value function as a heatmap.

    Args:
        V: The value function to visualize
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(V, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True)
    plt.title("Value Function Heatmap")
    plt.xlabel("Column Index")
    plt.ylabel("Row Index")
    plt.show()

def visualize_policy(policy, target_location=None, agent_location=None, values=None):
    """Visualize the grid, policy, and optional state values.

    Args:
        policy: The policy to visualize
        target_location: Optional (row, column) target position
        agent_location: Optional (row, column) agent position
        values: Optional state-value array to display in each cell
    """
    rows, columns = policy.shape
    fig, ax = plt.subplots(figsize=(max(7, columns * 1.2), max(6, rows * 1.1)))
    arrow_directions = {
        0: (0.34, 0),   # Right
        1: (0, -0.34),  # Up
        2: (-0.34, 0),  # Left
        3: (0, 0.34),   # Down
    }

    for i in range(rows):
        for j in range(columns):
            is_target = target_location is not None and (i, j) == tuple(target_location)
            is_agent = agent_location is not None and (i, j) == tuple(agent_location)
            cell_color = "#d9ead3" if is_target else "#d9eaf7" if is_agent else "white"
            ax.add_patch(plt.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=cell_color, edgecolor="#aab4be", linewidth=1.2,
            ))

            if values is not None:
                ax.text(j + 0.38, i - 0.38, f"{values[i, j]:.2f}",
                        ha="right", va="top", fontsize=9, color="#52606d")

            if is_target:
                ax.text(j, i, "T", ha="center", va="center",
                        fontsize=16, fontweight="bold", color="#27632a")
                continue

            action = policy[i, j]
            dx, dy = arrow_directions[action]
            ax.annotate("", xy=(j + dx, i + dy), xytext=(j, i),
                        arrowprops={"arrowstyle": "->", "color": "#243447", "lw": 2})

            if is_agent:
                ax.text(j - 0.32, i + 0.32, "A", ha="center", va="center",
                        fontsize=8, fontweight="bold", color="white",
                        bbox={"boxstyle": "circle,pad=0.2", "facecolor": "#2878b5",
                              "edgecolor": "white"})

    ax.set_xlim(-0.5, columns - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_xticks(range(columns))
    ax.set_yticks(range(rows))
    ax.set_xticks(np.arange(columns + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#aab4be", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title("GridWorld: optimal policy")

    legend_handles = []
    if agent_location is not None:
        legend_handles.append(Patch(facecolor="#d9eaf7", label="Agent start"))
    if target_location is not None:
        legend_handles.append(Patch(facecolor="#d9ead3", label="Target"))
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))

    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Create the GridWorld environment
    env = GridWorldEnv()
    env.reset()
    initial_agent_location = env._agent_location.copy()
    env.render()

    # Perform value iteration to find the optimal value function
    V, iters = value_iteration(env, gamma=0.9, theta=1e-6, max_iterations=1000)
    visualize_value_function(V)

    # Perform policy iteration to find the optimal policy
    optimal_policy, optimal_value_function = policy_iteration(env, gamma=0.9, theta=1e-6, max_iterations=1000)
    visualize_value_function(optimal_value_function)
    visualize_policy(
        optimal_policy,
        target_location=env._target_location,
        agent_location=initial_agent_location,
        values=optimal_value_function,
    )
