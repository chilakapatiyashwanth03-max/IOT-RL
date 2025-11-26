from collections import deque
import random
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env_iot import IoTSecurityEnvVector


class DQN(nn.Module):
    """
    Simple MLP Q-network for DQN.
    """

    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 10000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done) -> None:
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return s, a, r, s2, d

    def __len__(self) -> int:
        return len(self.buffer)


def train_dqn(
    env: IoTSecurityEnvVector,
    num_episodes: int = 2000,
    gamma: float = 0.99,
    lr: float = 1e-3,
    batch_size: int = 64,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    target_update: int = 100,
    buffer_capacity: int = 10000,
    episode_len: int = 50,
) -> Tuple[DQN, List[float]]:
    """
    Basic DQN training loop.
    Returns trained policy network and list of episode returns.
    """
    state_dim = env.state_dim
    n_actions = env.n_actions

    policy_net = DQN(state_dim, n_actions)
    target_net = DQN(state_dim, n_actions)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_capacity)

    eps = epsilon_start
    episode_rewards: List[float] = []

    for ep in range(num_episodes):
        s = env.reset()
        total_r = 0.0

        for t in range(episode_len):
            # epsilon-greedy over Q-network
            if np.random.rand() < eps:
                a = np.random.randint(n_actions)
            else:
                with torch.no_grad():
                    q_values = policy_net(torch.FloatTensor(s).unsqueeze(0))
                    a = int(q_values.argmax(dim=1).item())

            s2, r, done, _ = env.step(a)
            buffer.push(s, a, r, s2, done)

            s = s2
            total_r += r

            # learning step
            if len(buffer) >= batch_size:
                bs, ba, br, bs2, bd = buffer.sample(batch_size)
                bs = torch.FloatTensor(bs)
                ba = torch.LongTensor(ba)
                br = torch.FloatTensor(br)
                bs2 = torch.FloatTensor(bs2)
                bd = torch.FloatTensor(bd.astype(np.float32))

                q_vals = policy_net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q = target_net(bs2).max(1)[0]
                    target = br + gamma * next_q * (1.0 - bd)

                loss = nn.MSELoss()(q_vals, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        episode_rewards.append(total_r)
        eps = max(epsilon_end, eps * epsilon_decay)

        if ep % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

    return policy_net, episode_rewards
