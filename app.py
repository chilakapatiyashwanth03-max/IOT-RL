import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

from env_iot import IoTSecurityEnvTabular, IoTSecurityEnvVector
from dp_methods import policy_iteration, value_iteration
from mc_td_qlearning import (
    mc_control_epsilon_greedy,
    td0_prediction,
    q_learning,
)
from dqn import train_dqn


# ==================== Utility functions ====================

def policy_to_dataframe(env: IoTSecurityEnvTabular, policy: np.ndarray) -> pd.DataFrame:
    """
    Convert policy (n_states, n_actions) to a human-readable table.
    """
    rows = []
    action_names = {0: "LocalSecure", 1: "Edge", 2: "Cloud"}
    for s in range(env.n_states):
        b, n, h, c = env.index_to_state(s)
        a = int(np.argmax(policy[s]))
        rows.append(
            {
                "state_id": s,
                "battery": "low" if b == 0 else "high",
                "network": "congested" if n == 0 else "good",
                "threat": "low" if h == 0 else "high",
                "criticality": "non-critical" if c == 0 else "critical",
                "best_action": action_names[a],
            }
        )
    return pd.DataFrame(rows)


def summarize_policy_actions(env: IoTSecurityEnvTabular, policy: np.ndarray) -> pd.DataFrame:
    """
    Summarize how many states choose each action under a given policy.
    """
    action_names = {0: "LocalSecure", 1: "Edge", 2: "Cloud"}
    counts = {name: 0 for name in action_names.values()}
    for s in range(env.n_states):
        a = int(np.argmax(policy[s]))
        counts[action_names[a]] += 1
    df = pd.DataFrame(
        {
            "action": list(counts.keys()),
            "num_states": list(counts.values()),
        }
    )
    df["percentage"] = df["num_states"] / env.n_states * 100.0
    return df


def plot_learning_curve(rewards_list, labels, window: int = 20, title: str = "Learning curve"):
    """
    Plot smoothed learning curves using matplotlib and show in Streamlit.
    """
    plt.figure()
    for rewards, label in zip(rewards_list, labels):
        rewards = np.array(rewards, dtype=float)
        if len(rewards) >= window and window > 1:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        else:
            smoothed = rewards
        plt.plot(smoothed, label=label)
    plt.xlabel("Episode")
    plt.ylabel("Smoothed return")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    st.pyplot(plt.gcf())
    plt.close()


def simulate_episode(env: IoTSecurityEnvTabular, policy: np.ndarray, horizon: int = 20) -> pd.DataFrame:
    """
    Run a single episode following a given policy and return a step-by-step dataframe.
    """
    action_names = {0: "LocalSecure", 1: "Edge", 2: "Cloud"}
    rows = []

    s = env.reset()
    cum_reward = 0.0

    for t in range(horizon):
        b, n, h, c = env.index_to_state(s)
        a = int(np.argmax(policy[s]))
        s_next, r, done, _ = env.step(a)
        cum_reward += r

        rows.append(
            {
                "t": t,
                "state_id": s,
                "battery": "low" if b == 0 else "high",
                "network": "congested" if n == 0 else "good",
                "threat": "low" if h == 0 else "high",
                "criticality": "non-critical" if c == 0 else "critical",
                "action": action_names[a],
                "reward": r,
                "cumulative_reward": cum_reward,
            }
        )

        s = s_next

    return pd.DataFrame(rows)


def df_to_csv_download(df: pd.DataFrame, filename: str, label: str):
    """
    Render a download button for a dataframe as CSV.
    """
    csv_buffer = StringIO()
    df.to_csv(csv_buffer, index=False)
    st.download_button(
        label=label,
        data=csv_buffer.getvalue(),
        file_name=filename,
        mime="text/csv",
    )


def plot_value_bar_chart(V: np.ndarray, title: str = "State Values"):
    """
    Simple bar chart of value function over states.
    """
    plt.figure()
    plt.bar(np.arange(len(V)), V)
    plt.xlabel("State ID")
    plt.ylabel("V(s)")
    plt.title(title)
    plt.grid(True)
    st.pyplot(plt.gcf())
    plt.close()


def summarize_rewards_stats(rewards: list, label: str, tail_frac: float = 0.2) -> dict:
    """
    Compute summary statistics of a reward sequence.
    - tail_frac: fraction of last episodes used for 'converged' performance.
    """
    arr = np.array(rewards, dtype=float)
    if len(arr) == 0:
        return {"strategy": label, "mean_return": np.nan, "std_return": np.nan, "tail_mean": np.nan}
    mean_ret = arr.mean()
    std_ret = arr.std()
    k = max(1, int(len(arr) * tail_frac))
    tail_mean = arr[-k:].mean()
    return {
        "strategy": label,
        "mean_return": mean_ret,
        "std_return": std_ret,
        "tail_mean": tail_mean,
    }


def generate_report_snippet(gamma, alpha_w, beta_w, gamma_att_w, episode_len):
    """
    Generate a markdown snippet summarizing the current experiment configuration.
    """
    dominant = max(
        [("latency (α)", alpha_w), ("energy (β)", beta_w), ("security (γ_attack)", gamma_att_w)],
        key=lambda x: x[1],
    )[0]

    snippet = f"""
### Experiment Configuration Summary

- Discount factor: γ = **{gamma:.2f}**
- Episode length: **{episode_len}** steps
- Latency weight: α = **{alpha_w:.2f}**
- Energy weight: β = **{beta_w:.2f}**
- Security penalty: γ_attack = **{gamma_att_w:.2f}**

Given these settings, the agent is currently **most sensitive to {dominant}**.

You can paste this configuration directly in your **Experimental Setup** section.
"""
    return snippet


# ==================== Page configuration ====================

st.set_page_config(
    page_title="IoT Security RL Project",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============== Top Header ===============

st.markdown(
    """
    <h1 style='text-align: center; margin-bottom: 0.2em;'>
        A Deep Reinforcement Learning Approach for Security-Aware Service Acquisition in IoT
    </h1>
    <h4 style='text-align: center; color: gray; margin-top: 0;'>
        Course Project – Reinforcement Learning
    </h4>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

# =============== Sidebar – global configuration ===============

st.sidebar.header("Global Configuration")

gamma = st.sidebar.slider("Discount factor γ", 0.80, 0.99, 0.95, 0.01)
episode_len = st.sidebar.slider("Episode length (steps)", 10, 200, 50, 5)
seed = st.sidebar.number_input("Random seed", value=0, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("Reward Weights (Multi-objective)")

alpha_w = st.sidebar.slider("Latency weight α", 0.0, 2.0, 0.5, 0.05)
beta_w = st.sidebar.slider("Energy weight β", 0.0, 2.0, 0.3, 0.05)
gamma_att_w = st.sidebar.slider("Security penalty γ_attack", 0.0, 20.0, 5.0, 0.5)

st.sidebar.markdown("---")
smooth_window = st.sidebar.slider("Learning curve smoothing window", 1, 100, 20, 1)
st.sidebar.info(
    "Use these settings to explore trade-offs between latency, energy consumption, "
    "and security risk in the IoT environment, and tune how smooth the learning curves appear."
)

# =============== Main Tabs ===============

tab_overview, tab_mdp, tab_dp, tab_model_free, tab_dqn, tab_report = st.tabs(
    [
        "📘 Project Overview",
        "📊 Environment & MDP",
        "📐 Dynamic Programming (DP)",
        "🎲 Model-Free RL",
        "🤖 Deep RL (DQN)",
        "📝 Report Helper"
    ]
)

# ==================== Tab 1: Project Overview ====================

with tab_overview:
    st.subheader("Problem Statement")

    st.write(
        """
In a smart IoT environment (e.g., smart building), devices such as cameras,
sensors, and smart locks periodically need to offload data to processing services.
Each request can be sent to one of several service providers:

- **Local secure gateway** (low latency, high energy cost, more secure)
- **Edge service** (moderate latency/energy/security)
- **Cloud service** (higher latency, low energy, less secure)

The objective is to learn a **security-aware service acquisition policy** that
decides, at each time step and device state, **which service to choose** in order
to minimise a long-term cost that combines:

- Communication **latency**
- Device **energy consumption**
- **Security risk** (probability and impact of attacks)
"""
    )

    st.subheader("Project Deliverables (Mapped to This App)")
    st.markdown(
        """
- ✅ **Domain & MDP formulation** → see **Environment & MDP** tab  
- ✅ **DP results (Policy / Value Iteration)** → see **Dynamic Programming (DP)** tab  
- ✅ **Model-free prediction & control** (MC, TD, Q-Learning) → see **Model-Free RL** tab  
- ✅ **Exploration comparison** (ε-greedy, optimistic, softmax) → see **Model-Free RL → Q-Learning**  
- ✅ **Learning curves & graphs** → all training modules show plots  
- ✅ **Final optimal policy** → DP & Q-Learning policies (tabular view and summaries)  
- ✅ **Error cases, limitations & future work** → can be written based on observations from all tabs
"""
    )

    st.subheader("Bellman Equations (for your report)")
    col1, col2 = st.columns(2)
    with col1:
        st.latex(r"V^\pi(s) = \sum_a \pi(a|s) \sum_{s'} P(s'|s,a) [R(s,a,s') + \gamma V^\pi(s')]")
        st.caption("Policy Evaluation (prediction)")
    with col2:
        st.latex(r"V^*(s) = \max_a \sum_{s'} P(s'|s,a) [R(s,a,s') + \gamma V^*(s')]")
        st.caption("Optimal Value Function (control)")

    st.subheader("Suggested Scenario Presets (for experiments)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Security-First**")
        st.write("Example: α = 0.5, β = 0.5, γ_attack = 10.0")
    with c2:
        st.markdown("**Energy-Saving**")
        st.write("Example: α = 0.5, β = 1.5, γ_attack = 4.0")
    with c3:
        st.markdown("**Low-Latency**")
        st.write("Example: α = 1.5, β = 0.5, γ_attack = 4.0")

    st.info(
        "Use these presets as different experimental conditions. "
        "Mention them explicitly in your report when you compare policies across scenarios."
    )

# ==================== Tab 2: Environment & MDP ====================

with tab_mdp:
    st.subheader("Environment Description")

    st.write(
        """
We model the problem as a **finite Markov Decision Process (MDP)**.

**State vector** \\(s = (b, n, h, c)\\):

- \\(b\\): battery level ∈ {low, high}
- \\(n\\): network condition ∈ {congested, good}
- \\(h\\): threat level ∈ {low, high}
- \\(c\\): device criticality ∈ {non-critical, critical}

Total number of states: \\(2 \\times 2 \\times 2 \\times 2 = 16\\).
"""
    )

    st.write(
        """
**Action space** \\(A\\):

- 0 – LocalSecure (local secure gateway)
- 1 – Edge
- 2 – Cloud
"""
    )

    st.write(
        """
**Reward function** (expected, per step):

We combine latency, energy and security into a single scalar reward:
"""
    )
    st.latex(
        r"R(s,a) \approx 1 - \alpha \cdot \text{latency}(s,a) "
        r"- \beta \cdot \text{energy}(s,a) - \gamma_{\text{attack}} \cdot \mathbb{P}[\text{attack}|s,a]"
    )

    st.markdown(
        f"""
With your current sidebar settings:

- Latency weight **α = {alpha_w:.2f}**
- Energy weight **β = {beta_w:.2f}**
- Attack penalty weight **γ_attack = {gamma_att_w:.2f}**
"""
    )

    st.subheader("State Space Summary")
    env_tmp = IoTSecurityEnvTabular(
        gamma=gamma, alpha=alpha_w, beta=beta_w, gamma_att=gamma_att_w, seed=seed
    )

    rows = []
    for s in range(env_tmp.n_states):
        b, n, h, c = env_tmp.index_to_state(s)
        rows.append(
            {
                "state_id": s,
                "battery": "low" if b == 0 else "high",
                "network": "congested" if n == 0 else "good",
                "threat": "low" if h == 0 else "high",
                "criticality": "non-critical" if c == 0 else "critical",
            }
        )
    st.dataframe(pd.DataFrame(rows))

    st.caption(
        "This table is very useful for the **Domain & MDP formulation** section: "
        "you can directly include a screenshot or re-create it in LaTeX/Word."
    )

# ==================== Tab 3: Dynamic Programming (DP) ====================

with tab_dp:
    st.subheader("Dynamic Programming – Policy Iteration & Value Iteration")

    env = IoTSecurityEnvTabular(
        gamma=gamma,
        alpha=alpha_w,
        beta=beta_w,
        gamma_att=gamma_att_w,
        seed=seed,
    )

    col_run, col_sim = st.columns(2)
    with col_run:
        run_dp = st.button("Run DP (Policy Iteration & Value Iteration)", key="run_dp_btn")
    with col_sim:
        simulate_opt = st.button("Simulate one episode with DP-optimal policy", key="sim_dp_btn")

    if run_dp:
        with st.spinner("Running policy iteration and value iteration..."):
            pi_policy, pi_V = policy_iteration(env, gamma=gamma)
            vi_policy, vi_V = value_iteration(env, gamma=gamma)

        st.session_state["pi_policy"] = pi_policy  # store for later use
        st.session_state["pi_V"] = pi_V

        st.markdown("### Policy from Policy Iteration")
        df_pi = policy_to_dataframe(env, pi_policy)
        st.dataframe(df_pi)

        st.markdown("### State values from Policy Iteration")
        st.write(pi_V)
        plot_value_bar_chart(pi_V, title="State Values V(s) from Policy Iteration")

        st.markdown("### Policy from Value Iteration")
        df_vi = policy_to_dataframe(env, vi_policy)
        st.dataframe(df_vi)

        st.markdown("### State values from Value Iteration")
        st.write(vi_V)

        st.markdown("### Action Distribution under DP-Optimal Policy")
        summary_df = summarize_policy_actions(env, pi_policy)
        st.dataframe(summary_df)

        st.success(
            "DP results generated. Use these in your report under 'DP results' and 'Final optimal policy'."
        )

    if simulate_opt:
        if "pi_policy" not in st.session_state:
            st.warning("Please run DP first to compute the optimal policy.")
        else:
            env_sim = IoTSecurityEnvTabular(
                gamma=gamma,
                alpha=alpha_w,
                beta=beta_w,
                gamma_att=gamma_att_w,
                seed=seed + 1,
            )
            with st.spinner("Simulating an episode under the DP-optimal policy..."):
                df_traj = simulate_episode(env_sim, st.session_state["pi_policy"], horizon=episode_len)

            st.markdown("### Episode Trajectory under DP-optimal Policy")
            st.dataframe(df_traj)

            df_to_csv_download(
                df_traj,
                filename="dp_optimal_policy_trajectory.csv",
                label="Download trajectory as CSV",
            )

            st.info(
                "Include this trajectory (or a subset) in your report to **illustrate how the optimal policy behaves** "
                "for different states and how it balances latency, energy, and security."
            )

# ==================== Tab 4: Model-Free RL ====================

with tab_model_free:
    st.subheader("Model-Free RL: MC, TD(0), Q-Learning")

    env = IoTSecurityEnvTabular(
        gamma=gamma,
        alpha=alpha_w,
        beta=beta_w,
        gamma_att=gamma_att_w,
        seed=seed,
    )

    sub_tab_mc, sub_tab_td, sub_tab_q = st.tabs(
        ["Monte Carlo Control", "TD(0) Prediction", "Q-Learning (Exploration)"]
    )

    # ----- Monte Carlo Control -----
    with sub_tab_mc:
        st.markdown("### Monte Carlo Control (Every-visit, ε-greedy)")

        num_episodes_mc = st.number_input(
            "Number of episodes (MC)",
            min_value=100,
            max_value=20000,
            value=5000,
            step=500,
            key="mc_episodes",
        )
        epsilon_mc = st.slider(
            "ε (exploration for MC)",
            0.01,
            1.0,
            0.1,
            0.01,
            key="mc_eps",
        )

        if st.button("Run Monte Carlo Control", key="run_mc_btn"):
            with st.spinner("Running Monte Carlo control..."):
                mc_Q, mc_policy = mc_control_epsilon_greedy(
                    env,
                    num_episodes=int(num_episodes_mc),
                    gamma=gamma,
                    epsilon=float(epsilon_mc),
                    episode_len=int(episode_len),
                )

            st.markdown("#### Policy learned by MC Control")
            df_mc = policy_to_dataframe(env, mc_policy)
            st.dataframe(df_mc)

            st.markdown("#### Q-table (first few rows)")
            q_df = pd.DataFrame(mc_Q, columns=["LocalSecure", "Edge", "Cloud"])
            st.dataframe(q_df)

            df_to_csv_download(
                q_df,
                filename="mc_q_table.csv",
                label="Download MC Q-table as CSV",
            )

            st.success("Monte Carlo control completed.")

    # ----- TD(0) Prediction -----
    with sub_tab_td:
        st.markdown("### TD(0) State-Value Prediction")

        st.write(
            "We first compute a near-optimal policy with **policy iteration**, "
            "and then estimate its value function using TD(0)."
        )

        num_episodes_td = st.number_input(
            "Number of episodes (TD)",
            min_value=100,
            max_value=20000,
            value=5000,
            step=500,
            key="td_episodes",
        )
        alpha_td = st.slider(
            "Learning rate α (TD)",
            0.01,
            1.0,
            0.1,
            0.01,
            key="td_alpha",
        )

        if st.button("Run TD(0) Prediction", key="run_td_btn"):
            with st.spinner("Running policy iteration + TD(0)..."):
                pi_policy, pi_V = policy_iteration(env, gamma=gamma)
                V_td = td0_prediction(
                    env,
                    pi_policy,
                    num_episodes=int(num_episodes_td),
                    gamma=gamma,
                    alpha=float(alpha_td),
                    episode_len=int(episode_len),
                )

            st.markdown("#### DP (Policy Iteration) state values")
            st.write(pi_V)

            st.markdown("#### TD(0) estimated state values")
            st.write(V_td)

            st.markdown("#### Absolute error |V_TD - V_DP|")
            err = np.abs(V_td - pi_V)
            st.write(err)

            err_df = pd.DataFrame({"V_DP": pi_V, "V_TD": V_td, "abs_error": err})
            df_to_csv_download(
                err_df,
                filename="td0_vs_dp_values.csv",
                label="Download value comparison as CSV",
            )

            st.success(
                "TD(0) prediction completed. This is ideal for discussing differences between DP (model-based) and TD (model-free)."
            )

    # ----- Q-Learning: Exploration Comparison -----
    with sub_tab_q:
        st.markdown("### Q-Learning: Exploration Strategy Comparison")

        num_episodes_q = st.number_input(
            "Number of episodes (Q-Learning)",
            min_value=200,
            max_value=20000,
            value=3000,
            step=200,
            key="q_episodes",
        )
        alpha_q = st.slider(
            "Learning rate α (Q-Learning)",
            0.01,
            1.0,
            0.1,
            0.01,
            key="q_alpha",
        )
        eps_start = st.slider("ε start", 0.0, 1.0, 1.0, 0.05, key="q_eps_start")
        eps_end = st.slider("ε end", 0.0, 1.0, 0.05, 0.01, key="q_eps_end")
        eps_decay = st.slider("ε decay", 0.900, 0.999, 0.995, 0.001, key="q_eps_decay")

        if st.button("Run Q-Learning with all exploration strategies", key="run_q_btn"):
            with st.spinner("Running Q-learning variants..."):

                Q_eps, pol_eps, rew_eps = q_learning(
                    env,
                    num_episodes=int(num_episodes_q),
                    gamma=gamma,
                    alpha=float(alpha_q),
                    epsilon_start=float(eps_start),
                    epsilon_end=float(eps_end),
                    epsilon_decay=float(eps_decay),
                    episode_len=int(episode_len),
                    exploration="eps_greedy",
                    optimistic_init=None,
                )

                Q_opt, pol_opt, rew_opt = q_learning(
                    env,
                    num_episodes=int(num_episodes_q),
                    gamma=gamma,
                    alpha=float(alpha_q),
                    epsilon_start=float(eps_start),
                    epsilon_end=float(eps_end),
                    epsilon_decay=float(eps_decay),
                    episode_len=int(episode_len),
                    exploration="eps_greedy",
                    optimistic_init=5.0,  # optimistic initial values
                )

                Q_soft, pol_soft, rew_soft = q_learning(
                    env,
                    num_episodes=int(num_episodes_q),
                    gamma=gamma,
                    alpha=float(alpha_q),
                    epsilon_start=float(eps_start),
                    epsilon_end=float(eps_end),
                    epsilon_decay=float(eps_decay),
                    episode_len=int(episode_len),
                    exploration="softmax",
                    optimistic_init=None,
                    softmax_temp=0.5,
                )

            st.markdown("#### Learning Curves (returns per episode)")
            plot_learning_curve(
                [rew_eps, rew_opt, rew_soft],
                ["ε-greedy", "optimistic init", "softmax"],
                window=smooth_window,
                title="Exploration strategy comparison",
            )

            # Save curves to CSV
            max_len = max(len(rew_eps), len(rew_opt), len(rew_soft))
            df_curves = pd.DataFrame(
                {
                    "episode": np.arange(max_len),
                    "return_eps_greedy": pd.Series(rew_eps),
                    "return_optimistic": pd.Series(rew_opt),
                    "return_softmax": pd.Series(rew_soft),
                }
            )
            df_to_csv_download(
                df_curves,
                filename="q_learning_exploration_curves.csv",
                label="Download learning curves as CSV",
            )

            st.markdown("#### Summary Statistics (returns)")
            stats_rows = [
                summarize_rewards_stats(rew_eps, "ε-greedy"),
                summarize_rewards_stats(rew_opt, "optimistic init"),
                summarize_rewards_stats(rew_soft, "softmax"),
            ]
            stats_df = pd.DataFrame(stats_rows)
            st.dataframe(stats_df.style.format({"mean_return": "{:.3f}", "std_return": "{:.3f}", "tail_mean": "{:.3f}"}))

            st.markdown("#### Greedy policies after training")
            st.write("**ε-greedy:**")
            st.dataframe(policy_to_dataframe(env, pol_eps))
            st.write("**Optimistic initial values:**")
            st.dataframe(policy_to_dataframe(env, pol_opt))
            st.write("**Softmax exploration:**")
            st.dataframe(policy_to_dataframe(env, pol_soft))

            st.success(
                "Exploration strategies compared. Use these plots and tables in the 'Exploration comparison' and "
                "'Learning curves & graphs' sections."
            )

# ==================== Tab 5: Deep RL (DQN) ====================

with tab_dqn:
    st.subheader("Deep Q-Network (DQN) on Feature-based IoT Environment")

    st.write(
        """
Here we move from a small tabular MDP to a **feature-based representation**:

- State: continuous vector `[battery, network, threat, criticality]`
- Q-function: approximated by a neural network (2 hidden layers, 64 units each)

This is your **Deep RL innovation** for the project.
"""
    )

    vec_env = IoTSecurityEnvVector(
        gamma=gamma,
        alpha=alpha_w,
        beta=beta_w,
        gamma_att=gamma_att_w,
        seed=seed,
    )

    num_episodes_dqn = st.number_input(
        "Number of episodes (DQN)",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100,
        key="dqn_episodes",
    )
    lr_dqn = st.number_input(
        "Learning rate (Adam, DQN)",
        min_value=1e-5,
        max_value=1e-1,
        value=1e-3,
        step=1e-3,
        format="%.5f",
        key="dqn_lr",
    )
    batch_size_dqn = st.number_input(
        "Batch size (DQN)",
        min_value=16,
        max_value=256,
        value=64,
        step=16,
        key="dqn_batch",
    )
    target_update_dqn = st.number_input(
        "Target network update frequency",
        min_value=10,
        max_value=1000,
        value=100,
        step=10,
        key="dqn_target_update",
    )

    if st.button("Train DQN", key="run_dqn_btn"):
        with st.spinner("Training DQN..."):
            policy_net, dqn_rewards = train_dqn(
                vec_env,
                num_episodes=int(num_episodes_dqn),
                gamma=0.99,
                lr=float(lr_dqn),
                batch_size=int(batch_size_dqn),
                epsilon_start=1.0,
                epsilon_end=0.05,
                epsilon_decay=0.995,
                target_update=int(target_update_dqn),
                episode_len=int(episode_len),
            )

        st.markdown("### DQN Learning Curve (returns per episode)")
        plot_learning_curve(
            [dqn_rewards],
            ["DQN"],
            window=smooth_window,
            title="DQN learning curve",
        )

        df_dqn = pd.DataFrame(
            {
                "episode": np.arange(len(dqn_rewards)),
                "return": dqn_rewards,
            }
        )
        df_to_csv_download(
            df_dqn,
            filename="dqn_learning_curve.csv",
            label="Download DQN learning curve as CSV",
        )

        st.info(
            "In your report, describe the **network architecture**, the **feature vector**, "
            "and interpret this learning curve. "
            "You can also compare DQN performance qualitatively with tabular Q-learning."
        )

        st.success("DQN training completed.")

# ==================== Tab 6: Report Helper ====================

with tab_report:
    st.subheader("Report Helper – Auto-generated Text")

    st.write(
        """
This tab helps you quickly prepare your **project report** by generating reusable text snippets
based on your current configuration and results. You can copy-paste and adapt them.
"""
    )

    st.markdown("### 1. Experiment Configuration Summary")
    config_md = generate_report_snippet(gamma, alpha_w, beta_w, gamma_att_w, episode_len)
    st.markdown(config_md)

    st.markdown("### 2. Suggested Structure for 'Limitations & Future Work'")
    st.markdown(
        """
**Limitations (examples you can adapt):**

- The MDP is low-dimensional (16 states) and assumes full observability; real IoT environments are much larger and partially observable.
- The attack model is simplified (probability depends only on threat level, criticality and chosen service).
- Only a single device is modeled; real deployments involve many interacting devices sharing the same network.
- Reward weights (α, β, γ_attack) are fixed manually instead of being learned or calibrated from real QoS/security data.

**Future Work (examples you can adapt):**

- Extend the environment to a **multi-agent setting** with multiple IoT devices competing for network and service resources.
- Model the problem as a **POMDP** and use recurrent or belief-based RL methods to handle partial observability.
- Incorporate a more realistic **adversary model**, possibly via adversarial or game-theoretic RL.
- Explore more advanced Deep RL algorithms such as **Double DQN, Dueling DQN, or PPO** for larger state/action spaces.
"""
    )

    st.markdown("### 3. Notes Section (for yourself)")
    notes = st.text_area(
        "Write any experiment notes here (e.g., which settings worked best, anomalies, etc.)",
        height=200,
    )
    if notes.strip():
        notes_df = pd.DataFrame({"notes": [notes]})
        df_to_csv_download(notes_df, "experiment_notes.csv", "Download notes as CSV")

    st.info(
        "Use this tab while writing your report. It keeps your story coherent with what you actually ran in the app."
    )
