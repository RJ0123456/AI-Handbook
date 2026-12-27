import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.distributions import Categorical

# ==========================
# 1. Policy Network
# ==========================
class PolicyNetwork(nn.Module):

    def __init__(self, n_states_dim, n_action_dim) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_states_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_action_dim)
        )

    def forward(self, state):
        # Return logits, not probabilities
        return self.net(state)

class Agent:

    def __init__(self) -> None:
        pass

    # ==========================
    # 2. Monte Carlo Return
    # ==========================
    def compute_returns(self, rewards, gamma):
        returns = []
        G = 0.0

        for reward in reversed(rewards):
            G = reward + gamma * G
            returns.append(G)

        returns.reverse()

        return torch.tensor(returns, dtype=torch.float32)

    # ==========================
    # 3. Training
    # ==========================
    def train(
            self,
            num_episodes=600,
            gamma=0.99,
            learning_rate=1e-3,
            seed=42
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        env = gym.make("CartPole-v1")
        state_dim = env.observation_space.shape[0]
        acation_dim = env.action_space.n

        policy = PolicyNetwork(state_dim, acation_dim)
        optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)

        reward_history = []

        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed if episode == 0 else None)
            log_probs = []
            rewards = []
            done = False

            # ----------------------
            # Collect one trajectory
            # ----------------------
            while not done:
                state_tensor = torch.tensor(state, dtype=torch.float32)
                logits = policy(state_tensor)
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                next_state, reward, terminate, trucated, _ = env.step(action=action.item())
                log_probs.append(log_prob)
                rewards.append(reward)
                state = next_state
                done = terminate or trucated

            # Compute returns and update once for the completed trajectory.
            returns = self.compute_returns(rewards=rewards, gamma=gamma)
            log_probs_tensor = torch.stack(log_probs)
            discounts = gamma ** torch.arange(len(rewards), dtype=torch.float32)
            # Reward-to-Go
            # Gradient ascent algorithm
            # However, optimizers in PyTorch—such as SGD and Adam—perform gradient descent by default:
            # THEN:
            # $
            # -1 * (L(/theta)) = \sum_{t=0}^{T-1} \gamma^t G_t\log\pi_\theta(a_t|s_t) }
            # nabla_\theta L(\theta)=- \sum_{t=0}^{T-1} \gamma^tG_t \nabla_\theta\log\pi_\theta(a_t|s_t)
            # $
            loss = -(discounts * returns * log_probs_tensor).sum()

            optimizer.zero_grad() #Clear the gradients left over from the previous update.
            loss.backward() #Calculate the gradient corresponding to the current trajectory.
            optimizer.step() #Using these gradients, update the weights and biases in `policy.parameters()` via Adam.

            episode_reward = sum(rewards)
            reward_history.append(episode_reward)

            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(reward_history[-50:])
                print(
                    f"Episode {episode + 1:4d} | "
                    f"Reward: {episode_reward:6.1f} | "
                    f"Avg50: {avg_reward:6.1f}"
                )

        env.close()
        return policy, reward_history

    # ==========================
    # 4. Evaluation
    # ==========================
    @torch.no_grad()
    def evalulate(self, policy, episodes=20):
        env = gym.make("CartPole-v1")
        scores = []
        for i in range(episodes):
            state, _ = env.reset(seed=10000+i)
            done = False
            total_reward = 0.0
            while not done:
                state_tensor = torch.as_tensor(state, dtype=torch.float32)
                dist = Categorical(logits=policy(state_tensor))
                action = dist.sample().item()
                state, reward, terminated, truncated, _ = env.step(action=action)
                total_reward += reward
                done = terminated or truncated

            scores.append(total_reward)
        env.close()
        return np.mean(scores), np.std(scores)

    @torch.no_grad()
    def demo_policy(self, policy):
        env = gym.make("CartPole-v1", render_mode="human")
        state, _ = env.reset()
        done = False

        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32)
            dist = Categorical(logits=policy(state_tensor))
            action = dist.sample().item()
            state, reword, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        env.close()

if __name__ == "__main__":
    agent = Agent()
    policy, history = agent.train()
    mean, std = agent.evalulate(policy=policy)
    print(f"Evaluation: {mean:.2f} +/- {std:.2f}")
    torch.save(policy.state_dict(), "reinforce_cartpole.pt")

    agent.demo_policy(policy=policy)

    plt.plot(
        history,
        alpha=0.3,
        label="Episode Reward"
    )

    window = 50
    moving_avg = np.convolve(
        history,
        np.ones(window) / window,
        mode="valid"
    )

    plt.plot(
        np.arange(window - 1, len(history)),
        moving_avg,
        label="Moving Average (50)"
    )

    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.show()
