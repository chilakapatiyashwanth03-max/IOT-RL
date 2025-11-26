import numpy as np
from typing import Optional, Tuple


class IoTSecurityEnvTabular:
    """
    Tabular MDP for security-aware service acquisition in IoT.

    State: (battery, network, threat, criticality) each in {0,1} -> 16 states.
        battery:      0 = low, 1 = high
        network:      0 = congested, 1 = good
        threat:       0 = low, 1 = high
        criticality:  0 = non-critical device, 1 = critical device

    Actions:
        0 = Local secure gateway   (secure, high energy, low latency)
        1 = Edge service           (medium everything)
        2 = Cloud cheap service    (cheap, higher latency, less secure)
    """

    def __init__(
        self,
        gamma: float = 0.95,
        alpha: float = 0.5,       # latency weight
        beta: float = 0.3,        # energy weight
        gamma_att: float = 5.0,   # attack penalty weight
        seed: Optional[int] = None,
    ):
        self.gamma = gamma
        self.alpha = alpha
        self.beta = beta
        self.gamma_att = gamma_att

        self.n_battery = 2
        self.n_network = 2
        self.n_threat = 2
        self.n_criticality = 2
        self.n_states = (
            self.n_battery * self.n_network * self.n_threat * self.n_criticality
        )
        self.n_actions = 3  # local, edge, cloud

        if seed is not None:
            self.np_random = np.random.RandomState(seed)
        else:
            self.np_random = np.random.RandomState()

        # Transition & reward tensors
        # P[s, a, s'] and R[s, a, s']
        self.P = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)
        self.R = np.zeros((self.n_states, self.n_actions, self.n_states), dtype=float)

        self._build_mdp()
        self.state: Optional[int] = None

    # ---------- State indexing helpers ----------

    def state_to_index(self, battery: int, network: int, threat: int, criticality: int) -> int:
        assert 0 <= battery < self.n_battery
        assert 0 <= network < self.n_network
        assert 0 <= threat < self.n_threat
        assert 0 <= criticality < self.n_criticality
        # 4D -> 1D index
        return (
            battery * (self.n_network * self.n_threat * self.n_criticality)
            + network * (self.n_threat * self.n_criticality)
            + threat * self.n_criticality
            + criticality
        )

    def index_to_state(self, idx: int) -> Tuple[int, int, int, int]:
        assert 0 <= idx < self.n_states
        rem = idx
        battery = rem // (self.n_network * self.n_threat * self.n_criticality)
        rem = rem % (self.n_network * self.n_threat * self.n_criticality)
        network = rem // (self.n_threat * self.n_criticality)
        rem = rem % (self.n_threat * self.n_criticality)
        threat = rem // self.n_criticality
        criticality = rem % self.n_criticality
        return battery, network, threat, criticality

    def get_features(self, idx: int) -> np.ndarray:
        """
        Map discrete state index to continuous feature vector
        for use with function approximation / DQN.
        Features are in [0,1] (here just 0 or 1).
        """
        b, n, h, c = self.index_to_state(idx)
        return np.array([b, n, h, c], dtype=float)

    # ---------- MDP builder ----------

    def _build_mdp(self) -> None:
        # Base parameters per action (0: local, 1: edge, 2: cloud)
        base_latency = [1.0, 2.0, 3.0]
        base_energy = [3.0, 2.0, 1.0]
        base_attack = [0.05, 0.15, 0.3]

        for b in range(self.n_battery):
            for n in range(self.n_network):
                for h in range(self.n_threat):
                    for c in range(self.n_criticality):
                        s = self.state_to_index(b, n, h, c)
                        for a in range(self.n_actions):
                            # Attack probability depends on threat & criticality
                            p_attack = base_attack[a]
                            if h == 1:
                                p_attack *= 1.5  # higher threat
                            if c == 1:
                                p_attack *= 1.3  # critical devices are more targeted

                            # Latency / energy depend on current state
                            latency = base_latency[a] * (1.5 if n == 0 else 1.0)
                            energy = base_energy[a] * (1.5 if b == 0 else 1.0)

                            for b2 in range(self.n_battery):
                                for n2 in range(self.n_network):
                                    for h2 in range(self.n_threat):
                                        for c2 in range(self.n_criticality):
                                            s2 = self.state_to_index(b2, n2, h2, c2)

                                            # --------- Dynamics (simple but consistent) ---------

                                            # p(b'|b,a):
                                            # using local (a=0) drains battery, offloading can help recharge.
                                            if a == 0:
                                                intended_b2 = max(b - 1, 0)
                                            else:
                                                intended_b2 = min(b + 1, self.n_battery - 1)
                                            p_b = 0.7 if b2 == intended_b2 else 0.3

                                            # p(n'|n,a): cloud (a=2) tends to congest network
                                            if a == 2:
                                                intended_n2 = 0
                                            else:
                                                intended_n2 = n
                                            p_n = 0.7 if n2 == intended_n2 else 0.3

                                            # p(h'|h,a): in high threat + cloud -> threat stays high
                                            if h == 1 and a == 2:
                                                intended_h2 = 1
                                            else:
                                                intended_h2 = h
                                            p_h = 0.8 if h2 == intended_h2 else 0.2

                                            # p(c'|c,h): criticality is mostly static, but can increase after attacks
                                            # (here we approximate based on threat level)
                                            if c == 1:
                                                intended_c2 = 1
                                            else:
                                                # non-critical might be flagged as critical if threat high
                                                intended_c2 = 1 if h == 1 else 0
                                            p_c = 0.8 if c2 == intended_c2 else 0.2

                                            p = p_b * p_n * p_h * p_c
                                            self.P[s, a, s2] += p

                                            # Expected reward
                                            r_no_attack = 1.0 - self.alpha * latency - self.beta * energy
                                            r_attack = r_no_attack - self.gamma_att
                                            expected_r = (1 - p_attack) * r_no_attack + p_attack * r_attack
                                            self.R[s, a, s2] = expected_r

        # Normalize probabilities
        for s in range(self.n_states):
            for a in range(self.n_actions):
                total = self.P[s, a, :].sum()
                if total > 0:
                    self.P[s, a, :] /= total
                else:
                    # Fallback to uniform distribution if something went wrong
                    self.P[s, a, :] = 1.0 / self.n_states

    # ---------- Gym-like API ----------

    def reset(self) -> int:
        self.state = int(self.np_random.randint(self.n_states))
        return self.state

    def step(self, action: int):
        """
        One step in the environment.
        Episodes are controlled externally (fixed horizon),
        so 'done' is always False here.
        """
        assert 0 <= action < self.n_actions
        assert self.state is not None, "Call reset() before step()."

        s = self.state
        probs = self.P[s, action, :]
        s_next = int(self.np_random.choice(self.n_states, p=probs))
        r = float(self.R[s, action, s_next])
        self.state = s_next

        done = False
        info = {}
        return s_next, r, done, info


class IoTSecurityEnvVector:
    """
    Wrapper around IoTSecurityEnvTabular that exposes continuous feature vectors
    instead of discrete state indices. Suitable for DQN.

    State features: [battery, network, threat, criticality]
    """

    def __init__(
        self,
        gamma: float = 0.95,
        alpha: float = 0.5,
        beta: float = 0.3,
        gamma_att: float = 5.0,
        seed: Optional[int] = None,
    ):
        self._tab_env = IoTSecurityEnvTabular(
            gamma=gamma,
            alpha=alpha,
            beta=beta,
            gamma_att=gamma_att,
            seed=seed,
        )
        self.n_actions = self._tab_env.n_actions
        self.state_dim = 4  # battery, network, threat, criticality
        self.state_idx: Optional[int] = None

    def reset(self) -> np.ndarray:
        self.state_idx = self._tab_env.reset()
        return self._tab_env.get_features(self.state_idx)

    def step(self, action: int):
        assert self.state_idx is not None, "Call reset() before step()."
        s_next_idx, r, done, info = self._tab_env.step(action)
        self.state_idx = s_next_idx
        s_next_vec = self._tab_env.get_features(self.state_idx)
        return s_next_vec, r, done, info
