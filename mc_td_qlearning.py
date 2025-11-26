import numpy as np
from typing import Tuple, List

from env_iot import IoTSecurityEnvTabular


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float) -> int:
    """
    Epsilon-greedy action selection.
    """
    if np.random.rand() < epsilon:
        return int(np.random.randint(Q.shape[1]))
    return int(np.argmax(Q[state]))


def softmax_action(Q: np.ndarray, state: int, temperature: float) -> int:
    """
    Softmax (Boltzmann) action selection.
    """
    prefs = Q[state] / max(temperature, 1e-6)
    prefs = prefs - np.max(prefs)  # numerical stability
    probs = np.exp(prefs)
    probs /= probs.sum()
    return int(np.random.choice(len(probs), p=probs))


def mc_control_epsilon_greedy(
    env: IoTSecurityEnvTabular,
    num_episodes: int = 5000,
    gamma: float = None,
    epsilon: float = 0.1,
    episode_len: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Every-visit Monte Carlo control with fixed epsilon-greedy exploration.
    """
    if gamma is None:
        gamma = env.gamma

    Q = np.zeros((env.n_states, env.n_actions), dtype=float)
    returns_sum = np.zeros_like(Q)
    returns_count = np.zeros_like(Q)

    for _ in range(num_episodes):
        episode: List[Tuple[int, int, float]] = []
        s = env.reset()
        for _ in range(episode_len):
            a = epsilon_greedy(Q, s, epsilon)
            s_next, r, done, _ = env.step(a)
            episode.append((s, a, r))
            s = s_next

        G = 0.0
        # every-visit MC
        for t in reversed(range(len(episode))):
            s_t, a_t, r_t = episode[t]
            G = gamma * G + r_t
            returns_sum[s_t, a_t] += G
            returns_count[s_t, a_t] += 1.0
            Q[s_t, a_t] = returns_sum[s_t, a_t] / returns_count[s_t, a_t]

    # derive greedy policy
    policy = np.zeros_like(Q)
    for s in range(env.n_states):
        best_a = int(np.argmax(Q[s]))
        policy[s, best_a] = 1.0

    return Q, policy


def td0_prediction(
    env: IoTSecurityEnvTabular,
    policy: np.ndarray,
    num_episodes: int = 5000,
    gamma: float = None,
    alpha: float = 0.1,
    episode_len: int = 50,
) -> np.ndarray:
    """
    TD(0) prediction for state values under a given policy.
    """
    if gamma is None:
        gamma = env.gamma

    V = np.zeros(env.n_states, dtype=float)

    for _ in range(num_episodes):
        s = env.reset()
        for _ in range(episode_len):
            a = int(np.random.choice(env.n_actions, p=policy[s]))
            s_next, r, done, _ = env.step(a)
            V[s] += alpha * (r + gamma * V[s_next] - V[s])
            s = s_next

    return V


def q_learning(
    env: IoTSecurityEnvTabular,
    num_episodes: int = 5000,
    gamma: float = None,
    alpha: float = 0.1,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    episode_len: int = 50,
    exploration: str = "eps_greedy",
    optimistic_init: float = None,
    softmax_temp: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """
    Q-learning with multiple exploration strategies:

    exploration:
      - "eps_greedy": epsilon-greedy with decaying epsilon
      - "softmax":    softmax (Boltzmann) exploration

    optimistic_init:
      - if not None, Q-table is initialized with this value (encourages exploration).

    Returns: (Q, policy, rewards_per_episode)
    """
    if gamma is None:
        gamma = env.gamma

    if optimistic_init is None:
        Q = np.zeros((env.n_states, env.n_actions), dtype=float)
    else:
        Q = np.full((env.n_states, env.n_actions), float(optimistic_init), dtype=float)

    eps = epsilon_start
    rewards_per_episode: List[float] = []

    for _ in range(num_episodes):
        s = env.reset()
        total_r = 0.0

        for _ in range(episode_len):
            if exploration == "eps_greedy":
                a = epsilon_greedy(Q, s, eps)
            elif exploration == "softmax":
                a = softmax_action(Q, s, softmax_temp)
            else:
                raise ValueError("Unknown exploration mode: {}".format(exploration))

            s_next, r, done, _ = env.step(a)

            best_next = int(np.argmax(Q[s_next]))
            td_target = r + gamma * Q[s_next, best_next]
            Q[s, a] += alpha * (td_target - Q[s, a])

            s = s_next
            total_r += r

        rewards_per_episode.append(total_r)

        # decay epsilon
        if exploration == "eps_greedy":
            eps = max(epsilon_end, eps * epsilon_decay)

    # greedy policy
    policy = np.zeros_like(Q)
    for s in range(env.n_states):
        best_a = int(np.argmax(Q[s]))
        policy[s, best_a] = 1.0

    return Q, policy, rewards_per_episode
