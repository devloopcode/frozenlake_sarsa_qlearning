"""
Deep Reinforcement Learning Lab: FrozenLake - A Slippery Challenge
==================================================================

A tabular RL agent for gym's FrozenLake-v1 (4x4, slippery), written for gym 0.25.2.

Usage examples
--------------
    python frozenlake_lab.py                              # lab baseline (Tasks 2-8), SARSA
    python frozenlake_lab.py --algo qlearning             # same settings, Q-learning update
    python frozenlake_lab.py --preset improved            # epsilon decay, 20,000 episodes
    python frozenlake_lab.py --slippery false --preset improved --episodes 2000
    python frozenlake_lab.py --render                     # draw the board while training
    python frozenlake_lab.py --all                        # every experiment in the README

The file is split into "# %%" cells. The notebook frozenlake_lab.ipynb is built from them
(make_notebook.py), so the script and the notebook always contain the same code.
"""

# %% [markdown]
# # Deep Reinforcement Learning Lab: FrozenLake - A Slippery Challenge
#
# The agent starts at **S** and must reach the goal **G** on a 4x4 frozen lake without falling
# into a hole **H**. The ice is slippery: the agent moves in the chosen direction only 1/3 of
# the time, and slides to one of the two perpendicular directions otherwise.
# Reward is 1 for reaching G and 0 everywhere else.
#
# ```
# S F F F      actions: 0 = LEFT, 1 = DOWN, 2 = RIGHT, 3 = UP
# F H F H
# F F F H
# H F F G
# ```

# %%
# ---------------------------------------------------------------------------
# Task 1: Import the libraries
# ---------------------------------------------------------------------------
import argparse
import json
import os
import warnings

# gym 0.25.2 and its dependencies print many DeprecationWarnings on Python 3.7; hide them
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gym
import matplotlib.pyplot as plt
import numpy as np

SEED = 42             # one seed for numpy and the environment -> reproducible runs
RESULTS_DIR = "results"
ACTION_ARROWS = ["←", "↓", "→", "↑"]   # LEFT, DOWN, RIGHT, UP


# %%
# ---------------------------------------------------------------------------
# Task 2: Create the environment
#   Lab line:  env = gym.make('FrozenLake-v1')
#
# What gym 0.25.2 really does (checked by running it, see README "gym 0.25.2 API"):
#   * env.reset()            -> returns only the observation (an int), e.g. 0
#   * env.reset(seed=42)     -> same, and seeds the environment's random generator
#   * env.step(a)            -> OLD API by default: (obs, reward, done, info), 4 values,
#                               plus a deprecation warning
#   * new_step_api=True      -> NEW API: (obs, reward, terminated, truncated, info), 5 values
#   * render_mode            -> must be chosen in gym.make(). 'human' opens a pygame window
#                               and redraws it inside step(); 'ansi' returns text.
# We use the new 5-value API: it tells "fell in a hole / reached the goal" (terminated)
# apart from "ran out of time" (truncated, after 100 steps).
# ---------------------------------------------------------------------------
def make_env(slippery=True, render=False):
    kwargs = dict(is_slippery=slippery, new_step_api=True)
    if not render:
        return gym.make("FrozenLake-v1", **kwargs)
    try:
        env = gym.make("FrozenLake-v1", render_mode="human", **kwargs)
        env.reset(seed=SEED)          # the pygame window opens here; fails without a display
        return env
    except Exception as err:          # e.g. a headless server: never crash because of rendering
        print(f"[render] no pygame window ({err}); using text rendering instead.")
        return gym.make("FrozenLake-v1", render_mode="ansi", **kwargs)


def render_step(env):
    """Draw the current state. In 'human' mode gym already redraws the window inside step(),
    so only the text mode needs to be printed here."""
    if env.render_mode == "ansi":
        print(env.render()[-1])


env = make_env(slippery=True)


# %%
# ---------------------------------------------------------------------------
# Task 3: Initialise the parameters (exactly as in the lab)
# ---------------------------------------------------------------------------
epsilon = 0.9          # probability of taking a random action (exploration)
total_episodes = 100   # number of training episodes
max_steps = 100        # maximum steps per episode (gym's own time limit is also 100)
alpha = 0.85           # learning rate: how far each update moves Q towards the target
gamma = 0.95           # discount factor: how much future reward counts


# %%
# ---------------------------------------------------------------------------
# Task 4: Initialise the Q-table: one row per state (16), one column per action (4)
# ---------------------------------------------------------------------------
Q = np.zeros((env.observation_space.n, env.action_space.n))
print("Q-table shape:", Q.shape)


# %%
# ---------------------------------------------------------------------------
# Task 5: Choose an action with the epsilon-greedy strategy
# ---------------------------------------------------------------------------
def choose_action(state):
    if np.random.uniform(0, 1) < epsilon:
        action = env.action_space.sample()      # explore: random action
    else:
        action = int(np.argmax(Q[state, :]))    # exploit: best known action
        # Note: np.argmax returns the FIRST maximum, so an all-zero row always gives 0 (LEFT).
    return action


# %%
# ---------------------------------------------------------------------------
# Task 6: Learn the Q-value
#   Lab rule:  Q[s,a] += alpha * (r + gamma * Q[s2,a2] - Q[s,a])
#
# This uses a2, the action the agent will REALLY take next. That is SARSA (on-policy),
# not Q-learning, even though the lab text calls it Q-learning.
# Q-learning (off-policy) uses the best next action instead: max_a Q[s2,a].
# We keep both so they can be compared.
#
# Terminal states (holes, goal) are never updated, so their Q-row stays 0 and the target
# there is just the reward - exactly what we want.
# ---------------------------------------------------------------------------
def update(state, state2, reward, action, action2):
    """SARSA update (the lab's rule)."""
    predict = Q[state, action]
    target = reward + gamma * Q[state2, action2]
    Q[state, action] = Q[state, action] + alpha * (target - predict)


def update_qlearning(state, state2, reward, action):
    """Q-learning update: bootstrap from the best action in state2."""
    predict = Q[state, action]
    target = reward + gamma * np.max(Q[state2, :])
    Q[state, action] = Q[state, action] + alpha * (target - predict)


# %%
# ---------------------------------------------------------------------------
# Task 7: Training the learning agent
#
# eps_end=None  -> epsilon stays fixed (the lab baseline).
# eps_end=0.01  -> epsilon falls linearly from eps_start to eps_end over the first 80% of
#                  episodes, then stays at eps_end (the improved version).
# ---------------------------------------------------------------------------
def train(algo="sarsa", episodes=100, eps_start=0.9, eps_end=None, render=False, seed=SEED):
    global epsilon
    rewards = np.zeros(episodes)                 # reward collected in each episode

    for episode in range(episodes):
        # epsilon schedule
        if eps_end is None:
            epsilon = eps_start
        else:
            progress = min(1.0, episode / (0.8 * episodes))
            epsilon = eps_start + progress * (eps_end - eps_start)

        # seed the environment only once: later resets continue the same random sequence
        state1 = env.reset(seed=seed) if episode == 0 else env.reset()
        action1 = choose_action(state1)

        for t in range(max_steps):
            if render:
                render_step(env)

            state2, reward, terminated, truncated, info = env.step(action1)

            if algo == "sarsa":
                action2 = choose_action(state2)                      # pick a' first ...
                update(state1, state2, reward, action1, action2)     # ... then learn from it
            else:
                update_qlearning(state1, state2, reward, action1)    # learn from max_a Q[s',a]
                action2 = choose_action(state2)                      # then pick the next action

            state1, action1 = state2, action2
            rewards[episode] += reward

            if terminated or truncated:
                break

    return rewards


def run_experiment(algo="sarsa", episodes=100, eps_start=0.9, eps_end=None,
                   lr=0.85, discount=0.95, slippery=True, render=False, seed=SEED):
    """Reset everything (env, Q-table, parameters, seeds) and train one agent.
    Returns (Q-table, rewards per episode)."""
    global env, Q, alpha, gamma
    np.random.seed(seed)                         # numpy: epsilon-greedy coin flips
    env = make_env(slippery=slippery, render=render)
    env.action_space.seed(seed)                  # gym: env.action_space.sample()
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    alpha, gamma = lr, discount
    rewards = train(algo, episodes, eps_start, eps_end, render, seed)
    env.close()
    return Q.copy(), rewards


# %%
# ---------------------------------------------------------------------------
# Task 8: Evaluating the performance
#   Run the GREEDY policy (no exploration) and report the average reward.
#   On FrozenLake the reward is 1 only at the goal, so average reward = success rate.
# ---------------------------------------------------------------------------
def evaluate(q_table, n_episodes=100, slippery=True, seed=SEED + 1, policy=None, verbose=True):
    """policy=None -> greedy w.r.t. q_table. Pass policy='random' for a random agent."""
    eval_env = make_env(slippery=slippery)
    eval_env.action_space.seed(seed)
    total_reward = 0.0
    for episode in range(n_episodes):
        state = eval_env.reset(seed=seed) if episode == 0 else eval_env.reset()
        for t in range(max_steps):
            if policy == "random":
                action = eval_env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state, :]))
            state, reward, terminated, truncated, info = eval_env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
    eval_env.close()
    average = total_reward / n_episodes
    if verbose:
        print(f"Average Reward: {average:.3f}   ({n_episodes} greedy evaluation episodes)")
    return average


def watch(q_table, n_episodes=3, slippery=True, seed=SEED + 2000):
    """Show the trained (greedy) agent playing in a pygame window, 4 moves per second.
    Falls back to printing the board as text if no window can be opened."""
    names = ["LEFT", "DOWN", "RIGHT", "UP"]
    watch_env = make_env(slippery=slippery, render=True)
    for episode in range(n_episodes):
        state = watch_env.reset(seed=seed) if episode == 0 else watch_env.reset()
        render_step(watch_env)
        print(f"\n--- watch episode {episode + 1}/{n_episodes} ---")
        for t in range(max_steps):
            action = int(np.argmax(q_table[state, :]))
            next_state, reward, terminated, truncated, info = watch_env.step(action)   # 'human' mode redraws here
            render_step(watch_env)
            slipped = "" if next_state == expected_cell(state, action) else "  (slipped!)"
            print(f"step {t + 1:3d}: state {state:2d} -> {names[action]:5s} -> state {next_state:2d}{slipped}")
            state = next_state
            if terminated or truncated:
                result = "reached the GOAL" if reward == 1 else ("fell in a HOLE" if terminated else "ran out of time")
                print(f"episode {episode + 1}: {result} after {t + 1} steps")
                break
    watch_env.close()


def expected_cell(state, action, n=4):
    """The cell the agent would reach if the ice were not slippery."""
    row, col = divmod(state, n)
    if action == 0: col = max(col - 1, 0)
    elif action == 1: row = min(row + 1, n - 1)
    elif action == 2: col = min(col + 1, n - 1)
    else: row = max(row - 1, 0)
    return row * n + col


# %%
# ---------------------------------------------------------------------------
# Additional task: print the Q-table and draw it (heatmap + greedy-policy arrows)
# ---------------------------------------------------------------------------
def print_q_table(q_table):
    print("Q-table (rows = states 0..15, columns = LEFT, DOWN, RIGHT, UP):")
    with np.printoptions(precision=4, suppress=True):
        print(q_table)


def plot_q_heatmap(q_table, title, path, show=False):
    fig, ax = plt.subplots(figsize=(5, 8))
    im = ax.imshow(q_table, cmap="viridis", aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["LEFT", "DOWN", "RIGHT", "UP"])
    ax.set_yticks(range(q_table.shape[0]))
    ax.set_ylabel("state")
    ax.set_title(title)
    threshold = q_table.max() / 2 if q_table.max() > 0 else 1
    for s in range(q_table.shape[0]):
        for a in range(q_table.shape[1]):
            ax.text(a, s, f"{q_table[s, a]:.2f}", ha="center", va="center", fontsize=8,
                    color="black" if q_table[s, a] > threshold else "white")
    fig.colorbar(im, ax=ax, label="Q-value")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show() if show else plt.close(fig)


def plot_policy(q_table, title, path, show=False):
    """4x4 grid: the greedy action as an arrow in every safe cell, coloured by max Q."""
    desc = make_env().unwrapped.desc.astype(str)          # map letters: S, F, H, G
    n = desc.shape[0]
    best_value = q_table.max(axis=1).reshape(n, n)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(best_value, cmap="Blues", vmin=0, vmax=max(best_value.max(), 1e-9))
    for row in range(n):
        for col in range(n):
            s = row * n + col
            cell = desc[row, col]
            if cell == "H":
                ax.add_patch(plt.Rectangle((col - .5, row - .5), 1, 1, color="#444444"))
                ax.text(col, row, "H", ha="center", va="center", color="white", fontsize=18)
            elif cell == "G":
                ax.add_patch(plt.Rectangle((col - .5, row - .5), 1, 1, color="#f2c14e"))
                ax.text(col, row, "G", ha="center", va="center", fontsize=18)
            else:
                ax.text(col, row, ACTION_ARROWS[int(np.argmax(q_table[s]))],
                        ha="center", va="center", fontsize=26)
                ax.text(col - .42, row - .32, ("S " if cell == "S" else "") + str(s),
                        fontsize=8, color="#555555")
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show() if show else plt.close(fig)


def plot_learning_curves(curves, path, window=500, show=False):
    """curves: {label: rewards per episode}. Plots the moving-average reward."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, rewards in curves.items():
        w = min(window, len(rewards))
        moving_avg = np.convolve(rewards, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(w, len(rewards) + 1), moving_avg, label=label, linewidth=1.5)
    ax.set_xlabel("episode")
    ax.set_ylabel(f"success rate (moving average, {window} episodes)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_title("Training reward: SARSA vs Q-learning (slippery 4x4, exploring policy)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show() if show else plt.close(fig)


def save_outputs(q_table, tag, title, show=False):
    """Save the Q-table (.npy), its heatmap and the policy plot under results/."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.save(os.path.join(RESULTS_DIR, f"{tag}_qtable.npy"), q_table)
    plot_q_heatmap(q_table, f"Q-table: {title}", os.path.join(RESULTS_DIR, f"{tag}_qtable_heatmap.png"), show)
    plot_policy(q_table, f"Greedy policy: {title}", os.path.join(RESULTS_DIR, f"{tag}_policy.png"), show)


# %%
# ---------------------------------------------------------------------------
# Analysis helper: the best success rate ANY policy can reach.
# FrozenLake's transition table env.unwrapped.P is known, so we can compute it exactly with
# dynamic programming: V_k(s) = best probability of reaching G from s within k steps.
# ---------------------------------------------------------------------------
def optimal_success_rate(slippery=True, horizon=100):
    P = make_env(slippery).unwrapped.P          # P[s][a] = [(prob, next_state, reward, done), ...]
    n_states = len(P)
    V = np.zeros(n_states)
    for _ in range(horizon):
        V = np.array([max(sum(p * (r + (0.0 if done else V[s2])) for p, s2, r, done in P[s][a])
                          for a in P[s])
                      for s in range(n_states)])
    return V[0]                                  # start state


# %%
# ---------------------------------------------------------------------------
# Settings used in the README
# ---------------------------------------------------------------------------
PRESETS = {
    # exactly the lab's Task 3 values, evaluated over 100 episodes (Task 8)
    "baseline": dict(episodes=100, eps_start=0.9, eps_end=None, lr=0.85, discount=0.95, eval_episodes=100),
    # improved: epsilon decay 1.0 -> 0.01, many more episodes, smaller alpha, larger gamma
    "improved": dict(episodes=20000, eps_start=1.0, eps_end=0.01, lr=0.1, discount=0.99, eval_episodes=1000),
}


def describe(cfg):
    eps = (f"fixed {cfg['eps_start']}" if cfg["eps_end"] is None
           else f"linear {cfg['eps_start']} -> {cfg['eps_end']} (first 80%)")
    return eps


def run_all(show=False, seeds=(SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)):
    """Every experiment reported in the README. Writes plots, Q-tables and results/results.json."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    def row(name, cfg, success, extra=""):
        rows.append(dict(algorithm=name, episodes=cfg.get("episodes", "-"),
                         epsilon=describe(cfg) if "eps_start" in cfg else "-",
                         alpha=cfg.get("lr", "-"), gamma=cfg.get("discount", "-"),
                         success=success, note=extra))

    print("=== Reference points (slippery 4x4) ===")
    rand = evaluate(None, 1000, policy="random", verbose=False)
    best = optimal_success_rate(slippery=True)
    print(f"random policy success rate (1000 episodes): {rand:.3f}")
    print(f"optimal success rate within 100 steps (dynamic programming): {best:.3f}")
    row("random policy", {"episodes": 0}, rand, "1000 eval episodes")
    row("optimal policy (DP, exact)", {}, best, "computed from env.unwrapped.P")

    print("\n=== Baseline: lab settings exactly (Tasks 3-8) ===")
    cfg = PRESETS["baseline"]
    for algo, name in [("sarsa", "SARSA"), ("qlearning", "Q-learning")]:
        per_seed, wins = [], []
        for seed in seeds:
            q, rewards = run_experiment(algo, cfg["episodes"], cfg["eps_start"], cfg["eps_end"],
                                        cfg["lr"], cfg["discount"], seed=seed)
            wins.append(int(rewards.sum()))
            if seed == seeds[0]:                          # the "official" run: full Task 7/8 output
                print(f"\n{name} (seed {seed}): training successes {wins[-1]}/{cfg['episodes']}")
                print_q_table(q)
                evaluate(q, 100, seed=seed + 1000)        # Task 8: 100 greedy episodes
                save_outputs(q, f"baseline_{algo}", f"{name} baseline (seed {seed})", show)
            per_seed.append(evaluate(q, 1000, seed=seed + 1000, verbose=False))
        print(f"{name}: training successes per seed {wins}; greedy success (1000 episodes) per seed "
              f"{[round(x, 3) for x in per_seed]}  mean {np.mean(per_seed):.3f}")
        row(f"{name} (lab baseline)", cfg, float(np.mean(per_seed)),
            f"mean of {len(seeds)} seeds, range {min(per_seed):.3f}-{max(per_seed):.3f}; "
            f"training successes per seed {wins}")

    print("\n=== Improved: epsilon decay, 20,000 episodes, alpha 0.1, gamma 0.99 ===")
    cfg = PRESETS["improved"]
    curves = {}
    for algo, name in [("sarsa", "SARSA"), ("qlearning", "Q-learning")]:
        per_seed = []
        for seed in seeds:
            q, rewards = run_experiment(algo, cfg["episodes"], cfg["eps_start"], cfg["eps_end"],
                                        cfg["lr"], cfg["discount"], seed=seed)
            per_seed.append(evaluate(q, cfg["eval_episodes"], seed=seed + 1000, verbose=False))
            if seed == seeds[0]:                          # keep plots / Q-table of the first seed
                curves[name] = rewards
                save_outputs(q, f"improved_{algo}", f"{name} improved (seed {seed})", show)
                print(f"\n{name} (seed {seed}):")
                print_q_table(q)
        print(f"{name}: success per seed {[round(x, 3) for x in per_seed]}  "
              f"mean {np.mean(per_seed):.3f} +/- {np.std(per_seed):.3f}")
        row(f"{name} (improved)", cfg, float(np.mean(per_seed)),
            f"mean of {len(seeds)} seeds, std {np.std(per_seed):.3f}, "
            f"range {min(per_seed):.3f}-{max(per_seed):.3f}; 1000 eval episodes each")
    plot_learning_curves(curves, os.path.join(RESULTS_DIR, "learning_curves.png"), show=show)

    print("\n=== Not slippery (deterministic moves) ===")
    cfg = dict(PRESETS["improved"], episodes=2000)
    q, rewards = run_experiment("qlearning", cfg["episodes"], cfg["eps_start"], cfg["eps_end"],
                                cfg["lr"], cfg["discount"], slippery=False, seed=seeds[0])
    print(f"training successes: {int(rewards.sum())}/{cfg['episodes']}")
    print_q_table(q)
    s = evaluate(q, 1000, slippery=False, seed=seeds[0] + 1000)
    save_outputs(q, "deterministic_qlearning", "Q-learning, is_slippery=False", show)
    row("Q-learning, is_slippery=False", cfg, s, "1000 eval episodes")

    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\n" + results_table(rows))
    return rows


def results_table(rows):
    lines = ["| algorithm | episodes | epsilon schedule | alpha | gamma | eval success rate | note |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['algorithm']} | {r['episodes']} | {r['epsilon']} | {r['alpha']} | "
                     f"{r['gamma']} | {r['success']:.1%} | {r['note']} |")
    return "\n".join(lines)


# %% [script]
# ---------------------------------------------------------------------------
# Command line (script only - the notebook runs the cells above directly)
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="FrozenLake tabular RL lab")
    parser.add_argument("--algo", choices=["sarsa", "qlearning"], default="sarsa",
                        help="sarsa = the lab's update rule, qlearning = max over next actions")
    parser.add_argument("--preset", choices=list(PRESETS), default="baseline")
    parser.add_argument("--episodes", type=int, help="override the preset's number of episodes")
    parser.add_argument("--slippery", choices=["true", "false"], default="true")
    parser.add_argument("--render", action="store_true", help="draw the board during training (slow)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--all", action="store_true", help="run every experiment from the README")
    parser.add_argument("--watch", type=int, default=0, metavar="N",
                        help="after training, watch the trained agent play N episodes in a pygame window")
    parser.add_argument("--show", action="store_true", help="also open the plots in a window")
    args = parser.parse_args()

    if args.all:
        run_all(show=args.show)
        return

    cfg = dict(PRESETS[args.preset])
    if args.episodes:
        cfg["episodes"] = args.episodes
    slippery = args.slippery == "true"
    print(f"algo={args.algo} preset={args.preset} slippery={slippery} episodes={cfg['episodes']} "
          f"epsilon={describe(cfg)} alpha={cfg['lr']} gamma={cfg['discount']} seed={args.seed}")

    q, rewards = run_experiment(args.algo, cfg["episodes"], cfg["eps_start"], cfg["eps_end"],
                                cfg["lr"], cfg["discount"], slippery, args.render, args.seed)
    print(f"training successes: {int(rewards.sum())}/{cfg['episodes']}")
    print_q_table(q)
    evaluate(q, cfg["eval_episodes"], slippery, seed=args.seed + 1000)
    tag = f"{args.algo}_{args.preset}_{'slippery' if slippery else 'deterministic'}"
    save_outputs(q, tag, f"{args.algo} {args.preset}", show=args.show)
    print(f"saved {RESULTS_DIR}/{tag}_qtable.npy and plots")
    if args.watch:
        watch(q, args.watch, slippery)


if __name__ == "__main__":
    main()
