# Lunar Lander Env 
# Actor-Crict
from typing import Any, List, Tuple
from datetime import datetime
import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

class Actor(nn.Module):

    def __init__(self, state_dim: int, action_dim: int, hidden_dim=128) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        logits = self.net(state)
        return Categorical(logits=logits)

class Critic(nn.Module):

    def __init__(self, state_dim: int, hidden_dim = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        return self.net(state)


class RunningMeanStd():
    """
    Online status statistics: mean / var (Welford parallel merging, numerically stable)
    """

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon # Initial count is extremely small => Approximately an identity mapping in the early stage

    def update(self, x: np.ndarray) -> None:
        """x: (state_dim,) for a single instance, or (B, state_dim) for a batch"""
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            x = x[None, :]
        self._update_from_moments(x.mean(axis=0), x.var(axis=0), x.shape[0])

    def _update_from_moments(self, batch_mean, batch_var, batch_count) -> None:
        delta = batch_mean - self.mean
        total = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total

        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        """
        NOTE (for CartPole-v1): Since the statistical data does not fully reflect the actual state, many training states may be directly clipped to -10 or +10.
        """
        x = np.asarray(x, dtype=np.float64)
        y = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(y, -clip, clip).astype(np.float32)   # Prevent early outliers from destabilizing the network

class Agent():

    def __init__(self, env_name: str, n_steps: int = 10, normalize_obs: bool = True, obs_clip: float = 10.0,) -> None:
        # is GPU is to be used
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else 
            "mps" if torch.mps.is_available() else 
            "cpu"
        )

        self.n_steps = n_steps

        self.env_name = env_name
        self.env = gym.make(self.env_name)
        self.env.reset()
        self.state_dim = self.env.observation_space.shape[0]
        self.acation_dim = self.env.action_space.n
        self.actor = Actor(self.state_dim, self.acation_dim).to(self.device)
        self.critic = Critic(self.state_dim).to(self.device)
        self.env.close()

        """
            Discounting of future rewards with different Gamma values:
            Steps   Gamma=0.90	Gamma=0.99
            1       0.900	    0.990
            10      0.349	    0.904
            20      0.122	    0.818
            50      0.0052	    0.605
            100     0.000027    0.366

            When Gamma = 0.90, rewards after 100 steps have almost no impact.

            This leads to (if like Gamma <= 0.90):
            - The agent focusing excessively on short-term rewards.
            - Inaccurate evaluation of long-term strategies.
            - Compromised estimates of future value by the critic.
            - Potential instability in the policy learned by the actor.
        """
        self.gamma = 0.99
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

        # ---- State normalization ----
        self.normalize_obs = normalize_obs
        self.obs_clip = obs_clip
        self.obs_rms = RunningMeanStd((self.state_dim,))

    # ---------------- Normalization Tool ----------------
    def _norm(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return self.obs_rms.normalize(x, clip=self.obs_clip) if self.normalize_obs else x

    def _state_tensor(self, obs) -> torch.Tensor:
        return torch.as_tensor(self._norm(obs), dtype=torch.float32, device=self.device)

    def train_step(self, states: List, actions: List, rewards : List, next_states: List, terminateds: List, episode: int, episodes: int) -> Tuple[float, float]:
        """
        n-step Actor-Critic update
        """
        states_tensor = torch.as_tensor(self._norm(np.stack(states)), dtype=torch.float32, device=self.device)
        next_states_tensor = torch.as_tensor(self._norm(np.stack(next_states)), dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        terminateds_tensor = torch.stack([torch.as_tensor(s, dtype=torch.float32, device=self.device) for s in terminateds])

        # Calculate n-step returns
        with torch.no_grad():
            # Get value of the last state in the n-step sequence
            last_value = self.critic(next_states_tensor[-1]).squeeze()

            # Calculate n-step returns backwards
            n_step_returns = []
            R = last_value * (1.0 - terminateds_tensor[-1])
            for i in reversed(range(len(rewards))):
                R = rewards_tensor[i] + self.gamma * R * (1.0 - terminateds_tensor[i])
                n_step_returns.insert(0, R)
            n_step_returns = torch.stack(n_step_returns)

        # Update Critic
        state_values = self.critic(states_tensor).squeeze(-1)
        critic_loss = F.mse_loss(state_values, n_step_returns)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_optimizer.step()

        # 6. Update Actor
        dist = self.actor(states_tensor)
        log_probs = dist.log_prob(actions_tensor)
        entropy = dist.entropy().mean()
        
        # Calculate advantages (n-step returns - state values)
        advantages = (n_step_returns - state_values).detach()

        """
        Actor loss with entropy regularization
        The entropy coefficient gradually decreases during training.

        Initial stage:
        ```
        Action 0: 0.50
        Action 1: 0.50
        ```

        After some time spent learning:
        
        ```
        Action 0: 0.95
        Action 1: 0.05
        ```

        This means the actor has gradually converged toward better actions.

        However, entropy regularization encourages the policy to maintain a certain degree of randomness.
        In other words:
        Even when a relatively good policy has been found, the model is still encouraged to explore other actions.
        This is partly related to the issue you observed.
        That said, entropy is not the only source of fluctuation; random sampling during the training phase also inherently introduces variability.
        A better approach: entropy annealing.
        """
        entropy_coef = max(0.0005, 0.01 * (1 - episode / episodes))
        actor_loss = -(log_probs * advantages).mean() - entropy_coef * entropy
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        return critic_loss.item(), actor_loss.item()

    def train(self, episodes = 1000, max_step = 600) -> List[float]:
        env = gym.make(self.env_name)
        episode_rewards = []
        critic_loss_data = []
        actor_loss_data = []

        for episode in range(episodes):
            state, info = env.reset()
            self.obs_rms.update(state) # Statistic: Each observation is used for an update only once.

            terminated = False
            trancated = False
            steps = 0
            done = False

            # Buffer for n-step transitions
            states_buffer = []
            actions_buffer = []
            rewards_buffer = []
            next_states_buffer = []
            terminateds_buffer = []
            dones_buffer = []
            total_reward = 0

            while not done and (steps < max_step):
                # actor sample action
                dist = self.actor(self._state_tensor(state))
                action = dist.sample().item()
                next_state, reward, terminated, trancated, info = env.step(action=action)
                done = terminated or trancated

                # Store transition
                states_buffer.append(state)
                actions_buffer.append(action)
                rewards_buffer.append(reward)
                next_states_buffer.append(next_state)
                terminateds_buffer.append(terminated)

                # Update when we have n steps or episode ends
                if len(states_buffer) >= self.n_steps or done:
                    critic_loss, actor_loss = self.train_step(
                        states=states_buffer,
                        actions=actions_buffer,
                        rewards=rewards_buffer,
                        next_states=next_states_buffer,
                        terminateds=terminateds_buffer,
                        episode=episode,
                        episodes=episodes
                    )
                    critic_loss_data.append(critic_loss)
                    actor_loss_data.append(actor_loss)
                    
                    # Clear buffer
                    states_buffer = []
                    actions_buffer = []
                    rewards_buffer = []
                    next_states_buffer = []
                    dones_buffer = []
                
                state = next_state
                total_reward += reward
                steps += 1

            episode_rewards.append(total_reward)
            if (episode + 1) % 20 == 0:
                print( f"Episode: {episode},"
                        f"Reward: {total_reward}", 
                        f"Avg Reward: {np.mean(episode_rewards[-20:]):.4f}",
                        f" Critic_loss: {critic_loss_data[episode]:.4f} Avg Critic_loss: {np.mean(critic_loss_data[-20:]):.4f}",
                        f" Actor loss: {actor_loss_data[episode]:.4f} Avg Actor_loss: {np.mean(actor_loss_data[-20:]):.4f}")

        env.close()
        return episode_rewards

    def plot_reward(self, episode_rewards: List[float], window: int = 50) -> None:
        if not episode_rewards:
            raise ValueError("episode_rewards must contain at least one reward.")
        if window <= 0:
            raise ValueError("window must be a positive integer.")

        rewards = np.asarray(episode_rewards, dtype=np.float32)
        episodes = np.arange(1, len(rewards) + 1)

        plt.figure(figsize=(10, 5))
        plt.plot(episodes, rewards, alpha=0.3, label="Episode reward")

        if len(rewards) >= window:
            moving_average = np.convolve(
                rewards,
                np.ones(window, dtype=np.float32) / window,
                mode="valid",
            )
            plt.plot(
                np.arange(window, len(rewards) + 1),
                moving_average,
                label=f"Moving average ({window} episodes)",
            )

        plt.xlabel("Episode")
        plt.ylabel("Total reward")
        plt.title("Training rewards")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def demo_policy(self):
        env = gym.make(self.env_name, render_mode="human")
        state, info = env.reset()
        terminated = False
        trancated = False
        total_reward = 0

        while not (terminated or trancated):
            dist = self.actor(self._state_tensor(state))
            action = torch.argmax(dist.logits).item()
            next_state, reward, terminated, trancated, _ = env.step(action=action)
            state = next_state
            total_reward += reward

        print(f"reward: {total_reward}")

        env.close()


if __name__ == "__main__":
    #agent = Agent("LunarLander-v3", normalize_obs=False, n_steps=32)
    agent = Agent("CartPole-v1", normalize_obs=False, n_steps=32)
    episode_rewards = agent.train(episodes=1000, max_step=1000)
    agent.plot_reward(episode_rewards)
    agent.demo_policy()
