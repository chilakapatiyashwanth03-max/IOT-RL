import numpy as np
from typing import Tuple

from env_iot import IoTSecurityEnvTabular


def policy_evaluation(
    env: IoTSecurityEnvTabular,
    policy: np.ndarray,
    theta: float = 1e-6,
    gamma: float = None,
) -> np.ndarray:
    """
    Policy evaluation via iterative updates.
    policy: shape (n_states, n_actions)
    """
    if gamma is None:
        gamma = env.gamma

    V = np.zeros(env.n_states, dtype=float)

    while True:
        delta = 0.0
        for s in range(env.n_states):
            v = V[s]
            new_v = 0.0
            for a in range(env.n_actions):
                pi_sa = policy[s, a]
                if pi_sa == 0.0:
                    continue
                P_sa = env.P[s, a, :]
                R_sa = env.R[s, a, :]
                new_v += pi_sa * np.sum(P_sa * (R_sa + gamma * V))
            V[s] = new_v
            delta = max(delta, abs(v - new_v))
        if delta < theta:
            break

    return V


def policy_improvement(
    env: IoTSecurityEnvTabular,
    V: np.ndarray,
    policy: np.ndarray,
    gamma: float = None,
) -> Tuple[np.ndarray, bool]:
    """
    Policy improvement step: greedy w.r.t. V.
    Returns: (new_policy, policy_stable)
    """
    if gamma is None:
        gamma = env.gamma

    new_policy = np.zeros_like(policy, dtype=float)
    policy_stable = True

    for s in range(env.n_states):
        old_best_a = int(np.argmax(policy[s]))

        q_sa = np.zeros(env.n_actions, dtype=float)
        for a in range(env.n_actions):
            q_sa[a] = np.sum(env.P[s, a, :] * (env.R[s, a, :] + gamma * V))
        best_a = int(np.argmax(q_sa))
        new_policy[s, best_a] = 1.0

        if best_a != old_best_a:
            policy_stable = False

    return new_policy, policy_stable


def policy_iteration(
    env: IoTSecurityEnvTabular,
    gamma: float = None,
    theta: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classical policy iteration:
      - start with random policy
      - alternate policy evaluation and policy improvement
    """
    if gamma is None:
        gamma = env.gamma

    policy = np.ones((env.n_states, env.n_actions), dtype=float) / env.n_actions

    while True:
        V = policy_evaluation(env, policy, theta=theta, gamma=gamma)
        policy, stable = policy_improvement(env, V, policy, gamma=gamma)
        if stable:
            break

    return policy, V


def value_iteration(
    env: IoTSecurityEnvTabular,
    gamma: float = None,
    theta: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Value iteration:
      - Bellman optimality updates on V
      - derive greedy policy from V
    """
    if gamma is None:
        gamma = env.gamma

    V = np.zeros(env.n_states, dtype=float)

    while True:
        delta = 0.0
        for s in range(env.n_states):
            v = V[s]
            q_sa = np.zeros(env.n_actions, dtype=float)
            for a in range(env.n_actions):
                q_sa[a] = np.sum(env.P[s, a, :] * (env.R[s, a, :] + gamma * V))
            V[s] = np.max(q_sa)
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break

    # derive greedy policy
    policy = np.zeros((env.n_states, env.n_actions), dtype=float)
    for s in range(env.n_states):
        q_sa = np.zeros(env.n_actions, dtype=float)
        for a in range(env.n_actions):
            q_sa[a] = np.sum(env.P[s, a, :] * (env.R[s, a, :] + gamma * V))
        best_a = int(np.argmax(q_sa))
        policy[s, best_a] = 1.0

    return policy, V


def extract_policy_from_Q(Q: np.ndarray) -> np.ndarray:
    """
    Convert Q-table (n_states, n_actions) to deterministic policy.
    """
    n_states, n_actions = Q.shape
    policy = np.zeros_like(Q, dtype=float)
    for s in range(n_states):
        best_a = int(np.argmax(Q[s]))
        policy[s, best_a] = 1.0
    return policy


def print_policy(env: IoTSecurityEnvTabular, policy: np.ndarray) -> None:
    """
    Pretty-print policy in terms of (battery, network, threat).
    """
    action_names = {0: "LocalSecure", 1: "Edge", 2: "Cloud"}
    for s in range(env.n_states):
        b, n, h = env.index_to_state(s)
        a = int(np.argmax(policy[s]))
        print(f"State (b={b}, n={n}, h={h}) -> {action_names[a]}")
