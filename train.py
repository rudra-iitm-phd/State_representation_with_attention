# train_with_attention.py
import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from buffer import Buffer
from critic_net import ValueNetwork
from policy_net import Policy
from representation_net import FeatureSelfAttention  # <- uses forward(x) to produce phi(x)

# env
env = gym.make("LunarLander-v2")
# env = gym.make("CartPole-v0")

state0, _ = env.reset()
state_dim = state0.shape[-1]
embedding_dim = 128
n_actions = env.action_space.n

# device selection
device = "mps" if torch.backends.mps.is_available() else "cpu"
# device = "cpu"
batch_size = 256
seed = 0
torch.manual_seed(seed)
np.random.seed(seed)


def train_actor_critic_with_target(env, episodes=2000, gamma=0.99, tau=0.005, lr=3e-4):
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # --- networks ---
    # policy expects input_dim = embedding_dim (phi(x) size)
    policy = Policy(embedding_dim, n_actions).to(device)

    critic = ValueNetwork(embedding_dim).to(device)

    critic_target = ValueNetwork(embedding_dim).to(device)
    critic_target.load_state_dict(critic.state_dict())

    # Use FeatureSelfAttention as the representation network
    # (it takes raw state vectors and returns phi(x) of size embedding_dim)
    embedding = FeatureSelfAttention(input_dim=state_dim, embed_dim=embedding_dim, num_heads=8).to(device)

    embedding_target = FeatureSelfAttention(input_dim=state_dim, embed_dim=embedding_dim, num_heads=8).to(device)
    embedding_target.load_state_dict(embedding.state_dict())

    # optimizers
    # embedding is included in both optimizers (it will receive gradients from both updates)
    policy_params = list(policy.parameters()) + list(embedding.parameters())
    critic_params = list(critic.parameters()) + list(embedding.parameters())

    optimizer_policy = torch.optim.Adam(policy_params, lr=lr)
    optimizer_critic = torch.optim.Adam(critic_params, lr=lr)

    # replay buffer
    buffer = Buffer(100000)

    # track rewards (last 100)
    reward_history = deque(maxlen=100)

    for ep in range(episodes):
        obs, _ = env.reset()
        state = obs.copy()
        ep_reward = 0.0
        done = False

        while not done:
            # prepare state tensor (single sample)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)  # [1, state_dim]

            # get representation phi(s) for action sampling (use no_grad to save compute)
            with torch.no_grad():
                phi_state_single = embedding(state_tensor).squeeze(0)  # [embedding_dim]

            # sample action from policy
            probs = policy(phi_state_single.unsqueeze(0))  # [1, n_actions]
            dist = torch.distributions.Categorical(probs)
            action = dist.sample().item()

            # step environment
            new_state, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            # convert states to cpu tensors for storage (so buffer is device-agnostic)
            state_to_store = torch.FloatTensor(state)    # cpu
            next_state_to_store = torch.FloatTensor(new_state)  # cpu

            # store transition
            buffer.add(state_to_store, action, reward, next_state_to_store, done)

            # advance
            state = new_state
            ep_reward += reward

            # training step
            if len(buffer) > batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(batch_size)

                # move to device
                states = states.to(device)           # [B, state_dim]
                actions = actions.to(device)
                rewards = rewards.to(device)
                next_states = next_states.to(device)
                dones = dones.to(device)

                # ---- compute target y using embedding_target and critic_target ----
                with torch.no_grad():
                    phi_next = embedding_target(next_states)            # [B, embedding_dim]
                    target_values = critic_target(phi_next).squeeze()   # [B]
                    y = rewards + gamma * (1.0 - dones) * target_values  # [B]

                # ---- critic update ----
                # compute phi_states for critic (fresh graph)
                phi_states_for_critic = embedding(states)               # [B, embedding_dim]
                values = critic(phi_states_for_critic).squeeze()        # [B]
                critic_loss = nn.functional.mse_loss(values, y)



                # compute value diff

                s_prime, _, _, _, _ = buffer.sample(batch_size)

                s_prime = s_prime.to(device)

                value_diff = critic_target(embedding_target(states)).squeeze() - critic_target(embedding_target(s_prime)).squeeze()

                del_embedding = torch.norm(embedding(states) - embedding(s_prime), dim = -1)

                bisim_loss = nn.functional.mse_loss(del_embedding, value_diff)

                total_critic_loss = critic_loss + 0.4 * bisim_loss

                optimizer_critic.zero_grad()
                total_critic_loss.backward()
                optimizer_critic.step()




                # ---- actor update ----
                # recompute phi_states so actor's backward uses a fresh graph (no retain_graph needed)
                phi_states_for_actor = embedding(states)                # [B, embedding_dim]

                # using advantage = y - V(s) (use target networks for stability)
                with torch.no_grad():
                    values_actor = critic_target(embedding_target(states)).squeeze()  # [B]
                    advantages = y - values_actor
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                probs = policy(phi_states_for_actor)  # [B, n_actions]
                dist = torch.distributions.Categorical(probs)
                log_probs = dist.log_prob(actions)  # [B]

                actor_loss = -(log_probs * advantages).mean()

                optimizer_policy.zero_grad()
                actor_loss.backward()
                optimizer_policy.step()

                # ---- soft updates for targets ----
                for param, target_param in zip(critic.parameters(), critic_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

                for param, target_param in zip(embedding.parameters(), embedding_target.parameters()):
                    target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

        # end episode
        reward_history.append(ep_reward)
        avg_reward = np.mean(reward_history) if len(reward_history) > 0 else ep_reward

        if (ep + 1) % 20 == 0:
            print(f"Episode {ep+1}, Avg Reward (last {len(reward_history)} eps): {avg_reward:.2f}")

    return list(reward_history)


if __name__ == "__main__":
    train_actor_critic_with_target(env, episodes=400, gamma=0.99, tau=0.005, lr=3e-4)
