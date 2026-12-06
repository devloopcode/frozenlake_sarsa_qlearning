# Deep Reinforcement Learning Lab: FrozenLake – A Slippery Challenge

A tabular agent for gym's `FrozenLake-v1` (4x4, slippery), written for **gym 0.25.2 / Python 3.7**.
The code follows the lab's tasks, then compares SARSA with Q-learning and improves on the lab's settings.

| File | What it is |
|---|---|
| `frozenlake_lab.py` | The lab code (Tasks 1–8, additional task, analysis) with a command-line interface |
| `frozenlake_lab.ipynb` | The same code as a notebook, run top to bottom, outputs saved |
| `make_notebook.py` | Builds the notebook from the `# %%` cells of the script, so the two never differ |
| `results/` | Plots (`.png`), learned Q-tables (`.npy`), `results.json` with every number in this README |
| `environment.yml`, `requirements.txt` | Pinned environment |

---

## SETUP

### Commands

```bash
# Intel Mac / Linux / Windows
conda env create -f environment.yml
conda activate frozenlake

# Apple Silicon Mac (M1/M2/M3/...): build an x86_64 environment that runs under Rosetta 2
CONDA_SUBDIR=osx-64 conda env create -f environment.yml
conda activate frozenlake
conda config --env --set subdir osx-64      # keep later conda installs x86_64 as well
```

Or step by step, without the yml file (this is what was used on the lab machine):

```bash
CONDA_SUBDIR=osx-64 conda create -n frozenlake --override-channels -c conda-forge python=3.7.12 pip   # drop CONDA_SUBDIR=osx-64 on Intel/Linux
conda activate frozenlake
pip install -r requirements.txt
```

Without conda: `python3.7 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

### Installed versions

| Package | Lab asked for | Installed | Note |
|---|---|---|---|
| Python | 3.7.* | **3.7.12** (conda-forge, x86_64) | |
| gym | 0.25.2 | **0.25.2** | |
| tensorflow | 2.1.0 | **2.1.0** | installs, but **cannot be imported** on this Mac (see below); not used in this lab |
| keras-rl2 | any | **1.0.5** | not used in this lab |
| numpy | any | **1.21.6** | |
| pyglet | any | **1.5.27** | changed: pip chose 2.0.10, which refuses to import on Python 3.7 |
| protobuf | 3.20.* | **3.20.3** | |
| pygame | any | **2.6.1** | |
| matplotlib, jupyter, ipykernel, nbconvert, nbformat | (not in the list) | 3.5.3, 1.1.1, 6.16.2, 7.6.0, 5.8.0 | added for the plots and the notebook |

### Version problems on this machine (Apple Silicon M-series Mac, macOS 26, conda 25.5.1)

1. **No native Python 3.7 / TF 2.1.0 for Apple Silicon.** Neither exists for `osx-arm64`, so the environment is
   built for `osx-64` (`CONDA_SUBDIR=osx-64`) and runs under Rosetta 2.
2. **TensorFlow 2.1.0 crashes on import:**
   `The TensorFlow library was compiled to use AVX instructions, but these aren't available on your machine.`
   Rosetta 2 does not provide AVX to this x86_64 Python, and every official TF wheel for Python 3.7 needs AVX.
   So **no TF version works with Python 3.7 on this Mac**. The pin was kept (it installs fine and will import
   on an Intel machine or Linux/Colab), and nothing in this lab imports TensorFlow. For the later keras-rl2 labs,
   use an Intel/Linux machine or Google Colab.
3. **pyglet:** an unpinned `pip install pyglet` picks 2.0.10, which raises
   `pyglet 2.0.10 requires Python 3.8 or newer` on import. It is pinned to **1.5.27**, the last version for 3.7.
4. **Anaconda `defaults` channel Terms of Service:** conda 25 refuses to use `defaults` until its ToS are
   accepted. The environment uses **conda-forge** only (`nodefaults` in the yml, `--override-channels` above).
   On this machine `.condarc` also lists `defaults`, and `conda env create` still checked the ToS of
   `repo.anaconda.com/pkgs/r`. If that happens to you, either accept the ToS (`conda tos accept ...`) or run
   `CONDA_DEFAULT_CHANNELS=https://repo.anaconda.com/pkgs/main conda env create -f environment.yml`.
   The yml was tested by building a fresh environment from it and rerunning the script (same results).
5. When gym is imported it prints *"Gym has been unmaintained since 2022 …"*. That is only a notice; the lab requires gym 0.25.2.

---

## gym 0.25.2 API (checked by running it, not guessed)

```text
env = gym.make('FrozenLake-v1')
<TimeLimit<OrderEnforcing<StepAPICompatibility<PassiveEnvChecker<FrozenLakeEnv<FrozenLake-v1>>>>>>
env.reset(seed=0)                    -> 0                         # observation only
env.reset(seed=0, return_info=True)  -> (0, {'prob': 1})          # (obs, info) only if asked
env.step(1)                          -> (0, 0.0, False, {'prob': 0.333})          # OLD API: 4 values + DeprecationWarning
gym.make(..., new_step_api=True).step(1)
                                     -> (0, 0.0, False, False, {'prob': 0.333})   # NEW API: obs, reward, terminated, truncated, info
env.render()  (no render_mode)       -> falls back to 'human' with a DeprecationWarning
gym.make(..., render_mode='ansi').render() -> list of text frames
env.spec.max_episode_steps           -> 100
```

What the code does with this:

* `gym.make('FrozenLake-v1', is_slippery=..., new_step_api=True)` → `step()` returns 5 values. An episode ends
  when `terminated or truncated`. *terminated* = fell in a hole or reached the goal, *truncated* = 100-step time limit.
* `env.reset()` is used as returning a single integer (no `return_info`).
* **Rendering** (`--render`): the env is created with `render_mode='human'` (a pygame window that gym redraws inside
  every `step()`). The window is opened inside a `try`. If that fails (no display, headless server), the code prints a
  message and switches to `render_mode='ansi'` (text board in the terminal). It was tested both ways: with
  a dummy pygame video driver, and with a broken one, which correctly falls back to text. Rendering is **off by default**.
  The human window runs at 4 frames per second, so only use `--render` with few episodes.
* **Seeds:** `np.random.seed(seed)` (epsilon-greedy coin flips), `env.reset(seed=seed)` on the first episode
  (slippery transitions), `env.action_space.seed(seed)` (random actions). Evaluation uses its own env seeded with
  `seed + 1000`. Running the same command twice gives the same numbers; the notebook reproduces the script exactly.

---

## How to run

```bash
python frozenlake_lab.py                                   # lab baseline: SARSA, eps 0.9, 100 episodes, eval 100
python frozenlake_lab.py --algo qlearning                  # same settings, Q-learning update
python frozenlake_lab.py --preset improved                 # eps 1.0 -> 0.01, 20,000 episodes, alpha 0.1, gamma 0.99, eval 1000
python frozenlake_lab.py --preset improved --algo qlearning --episodes 10000
python frozenlake_lab.py --slippery false --preset improved --episodes 2000
python frozenlake_lab.py --render --episodes 3             # watch the agent (pygame window, or text if no display)
python frozenlake_lab.py --preset improved --watch 3       # train, then watch the TRAINED agent play 3 episodes in a window
python frozenlake_lab.py --preset improved --show          # also open the Q-table heatmap and policy plots in windows
python frozenlake_lab.py --all                             # every experiment in this README (~1 minute)

python make_notebook.py && jupyter nbconvert --to notebook --execute --inplace frozenlake_lab.ipynb
```

Flags: `--algo {sarsa,qlearning}`, `--preset {baseline,improved}`, `--episodes N`, `--slippery {true,false}`,
`--render`, `--seed N`, `--all`, `--watch N`, `--show`.

`--render` draws the board **during training** (mostly random moves). `--watch N` trains first without drawing,
then shows the **trained greedy agent** for N episodes and prints each move, marking the ones where the agent slipped.

---

## The lab tasks

| Task | What the code does |
|---|---|
| 1 – Imports | `gym`, `numpy`, `matplotlib` (+ `argparse`, `json`, `os` for the CLI and saving) |
| 2 – Environment | `make_env()` wraps `gym.make('FrozenLake-v1')` with `new_step_api=True`, `is_slippery`, and the safe rendering described above |
| 3 – Parameters | `epsilon=0.9, total_episodes=100, max_steps=100, alpha=0.85, gamma=0.95` |
| 4 – Q-table | `Q = np.zeros((env.observation_space.n, env.action_space.n))` → shape (16, 4), one row per cell, one column per action |
| 5 – `choose_action(state)` | epsilon-greedy: with probability ε a random action, otherwise `argmax Q[state]` |
| 6 – `update(state, state2, reward, action, action2)` | `Q[s,a] += α·(r + γ·Q[s2,a2] − Q[s,a])` (the lab's rule, which is **SARSA**). `update_qlearning()` uses `max_a Q[s2,a]` instead |
| 7 – Training loop | `train()`: reset, choose action, step, choose next action, update, repeat until the episode ends. Optional `--render`. Epsilon is fixed (lab) or decays (improved) |
| 8 – Evaluation | `evaluate()`: greedy policy (no exploration), prints `Average Reward`. Reward is 1 only at the goal, so average reward = **success rate** |
| Additional | `print_q_table()`, `plot_q_heatmap()` (16x4 heatmap), `plot_policy()` (4x4 grid with the greedy arrow in each safe cell) |

---

## Analysis

### 1. The lab's "Q-learning" is actually SARSA

The lab's update is

```
Q[s,a] ← Q[s,a] + α · ( r + γ · Q[s', a'] − Q[s,a] )      a' = the action the agent WILL take next
```

Because the target uses **a'**, the action picked by the same epsilon-greedy policy that is being learned, this is
**SARSA** (State-Action-Reward-State-Action), an **on-policy** method. It learns the value of the policy *including*
its random exploration moves.

**Q-learning** (off-policy) uses the best next action, whatever the agent actually does next:

```
Q[s,a] ← Q[s,a] + α · ( r + γ · max_a Q[s', a] − Q[s,a] )
```

It learns the value of the greedy policy directly. Both are implemented (`update` and `update_qlearning`), selected with `--algo`.

### 2. Baseline (lab settings exactly) – about as bad as random, or worse

Settings: ε = 0.9 fixed, 100 episodes, α = 0.85, γ = 0.95. Seed 42, Task 8 evaluation over 100 greedy episodes:

```
SARSA (seed 42):      training successes 0/100   →  Average Reward: 0.000
Q-learning (seed 42): training successes 0/100   →  Average Reward: 0.000
```

With seed 42 the agent **never reached the goal during training**, so every reward was 0, nothing was learned, and
the Q-table printed by the additional task is **all zeros**. Over 5 seeds (42–46), greedy evaluation over 1000 episodes each:

| | training successes per seed | greedy success per seed | mean |
|---|---|---|---|
| SARSA | 0, 0, 0, 3, 2 | 0.000, 0.000, 0.000, 0.000, 0.000 | **0.0%** |
| Q-learning | 0, 0, 0, 2, 2 | 0.000, 0.000, 0.000, 0.324, 0.143 | **9.3%** |
| random policy (reference) | – | – | **1.9%** |

Why it does so badly:

* **Almost always random actions.** With ε = 0.9, 90% of the moves are random, so training is close to a random walk,
  and a random walk reaches G only ~1.9% of the time. In 100 episodes that is about 2 successes, which matches
  the 0–3 above.
* **Far too few episodes.** 100 episodes with ~2 successes is not enough to spread the reward from the goal back
  through ~6–8 states to the start.
* **Sparse reward.** The only non-zero reward is at G. Until the agent stumbles onto G, every update adds 0 and the
  Q-table stays all zeros.
* **All-zero Q-table + `argmax` = always LEFT.** `np.argmax` returns the first maximum, so with an all-zero row the
  greedy policy moves LEFT from the start forever. That never reaches G, which is why the greedy result is **0%, even below
  random**. When a seed *does* get a couple of successes, the greedy policy follows that one lucky path (32% / 14% for
  two Q-learning seeds). For the SARSA seeds with 3 and 2 successes, the goal's value only reached the cells near
  the goal (non-zero Q-rows: states 2, 6, 9, 10, 13, 14 and 10, 13, 14). The start state's row was still all zeros,
  so the greedy agent still moved LEFT forever.
* **α = 0.85 is very high for a stochastic environment.** Each update almost overwrites Q with a single noisy
  sample (here a slip can turn a good move into a hole), so the estimates jump around instead of averaging out.

### 3. Improved version

Settings: ε decays **linearly 1.0 → 0.01 over the first 80% of episodes** (then stays 0.01), **20,000 episodes**,
**α = 0.1**, **γ = 0.99**, evaluated greedily over **1000 episodes**, for 5 seeds (42–46):

| | success per seed (42, 43, 44, 45, 46) | mean ± std |
|---|---|---|
| SARSA | 0.734, 0.721, 0.740, 0.730, 0.727 | **73.0% ± 0.6%** |
| Q-learning | 0.752, 0.739, 0.529, 0.760, 0.740 | **70.4% ± 8.8%** |

**What is the best possible?** The transition table is known (`env.unwrapped.P`), so `optimal_success_rate()` computes the
optimal success probability exactly with dynamic programming:

| step limit | best possible success rate |
|---|---|
| 100 (gym's time limit, what we evaluate with) | **74.4%** |
| 200 | 81.7% |
| unlimited (1000+) | 82.4% |

So the brief's "roughly 74–82%" range is these two numbers. With gym's 100-step limit the ceiling is 74.4%. Both agents reach it:
SARSA on every seed, Q-learning on 4 of 5 seeds. Values slightly above 74.4% (e.g. 0.760) are evaluation noise:
1000 episodes give a standard error of about ±1.4 points.

**The weak Q-learning seed (44, 52.9%).** Its policy is identical to the good one except at the **start state**, where
it picks DOWN instead of LEFT. Its Q-values there are LEFT 0.490 / DOWN 0.492, a tie within noise.
With a constant α = 0.1 the Q-values keep fluctuating, and the greedy choice there landed on the riskier action.
A learning rate that decays over time (or more episodes at low ε) would probably fix this (not tested here).
SARSA happened to be more consistent across these 5 seeds. With only 5 seeds, that is an observation, not a general rule.

**Learned vs optimal policy (seed 42).** The optimal actions were computed exactly with DP (100-step limit):

```
optimal          Q-learning       SARSA
←  ↑  ↑  ↑       ←  ↑  ↑  ↑       ←  ↑  ←  ↑        state 2: optimal UP (0.699) vs LEFT (0.628)
←  H ←/→ H       ←  H  ←  H       ←  H  →  H        state 6: LEFT and RIGHT are exactly tied
↑  ↓  ←  H       ↑  ↓  ←  H       ↑  ↓  ←  H
H  →  ↓  G       H  →  ↓  G       H  →  ↓  G
```

Q-learning (seed 42) found exactly the optimal policy. SARSA matches it everywhere except state 2. There
it learned LEFT, which gives a lower success probability from that cell (0.628 vs 0.699). Its overall score is
still close (73.4% vs 75.2% for this seed) because the agent passes through state 2 in only about 14% of episodes
(measured over 5000 greedy episodes). The optimal policy often moves "into a wall" (e.g. LEFT at the
start, UP along the top row). The two possible slips are then sideways along the wall, never into a hole.

### 4. Plots (`results/`)

| File | Content |
|---|---|
| `learning_curves.png` | Moving average (500 episodes) of the training reward, SARSA vs Q-learning, improved settings, seed 42 |
| `improved_sarsa_qtable_heatmap.png`, `improved_qlearning_qtable_heatmap.png` | Q-table heatmaps (16 states x 4 actions) |
| `improved_sarsa_policy.png`, `improved_qlearning_policy.png` | Greedy policy arrows on the 4x4 grid, shaded by max Q |
| `baseline_*`, `deterministic_qlearning_*` | Same plots for the lab baseline (all-zero table) and the non-slippery run |
| `*_qtable.npy` | The Q-tables, load with `np.load(...)` |

![learning curves](results/learning_curves.png)

Both curves rise slowly while ε is large (the reward measured during training includes the random moves), climb fast
between episodes ~12,000 and 16,000 as ε falls, and level off at about **0.68–0.70** once ε = 0.01 (from episode 16,000).
That is a bit below the greedy 73–75%, because 1% of moves are still random. The two algorithms learn at almost the same speed here.

<p>
<img src="results/improved_sarsa_policy.png" width="45%">
<img src="results/improved_qlearning_qtable_heatmap.png" width="35%">
</p>

### 5. Not slippery: 100%

`is_slippery=False`, Q-learning, improved settings, 2000 episodes → training successes 1083/2000, greedy evaluation
**Average Reward: 1.000** (1000 episodes). The DP optimum is also 1.0.

Without slipping, every action does exactly what it says, so one shortest path (6 moves) succeeds every time. The
**stochastic transitions** are what limit the slippery lake. The agent picks the right direction only 1/3 of the time,
and no policy can avoid all bad slips: from some cells next to a hole every action has some chance of sliding in.
The 74.4% ceiling is a property of the environment, not a weakness of the agent. The best an agent can do is choose
moves whose possible slips are safe (that is why the optimal policy often "pushes against a wall"), and accept
longer, safer routes. With a 100-step limit, a too-cautious route also runs out of time.

### 6. Results table

All numbers come from `python frozenlake_lab.py --all` (also in `results/results.json` and the notebook).
Evaluation = greedy policy, 1000 episodes per seed.

| algorithm | episodes | epsilon schedule | alpha | gamma | eval success rate |
|---|---|---|---|---|---|
| random policy (reference) | – | – | – | – | 1.9% |
| optimal policy (exact DP, 100-step limit) | – | – | – | – | 74.4% |
| SARSA – lab baseline | 100 | fixed 0.9 | 0.85 | 0.95 | **0.0%** (5 seeds: all 0.0%) |
| Q-learning – lab baseline | 100 | fixed 0.9 | 0.85 | 0.95 | **9.3%** (5 seeds: 0–32.4%) |
| SARSA – improved | 20,000 | linear 1.0 → 0.01 (first 80%) | 0.1 | 0.99 | **73.0%** ± 0.6 (5 seeds: 72.1–74.0%) |
| Q-learning – improved | 20,000 | linear 1.0 → 0.01 (first 80%) | 0.1 | 0.99 | **70.4%** ± 8.8 (5 seeds: 52.9–76.0%) |
| Q-learning – `is_slippery=False` | 2,000 | linear 1.0 → 0.01 (first 80%) | 0.1 | 0.99 | **100.0%** |

---

## Questions & Answers

**What does epsilon (ε) do?**
It controls the **exploration/exploitation** trade-off. With probability ε the agent takes a random action (explore,
to discover new paths), otherwise the action with the highest Q-value (exploit what it knows). High ε early is
useful because nothing is known yet. Keeping it high forever (the lab's 0.9) means the agent almost never uses
what it learned. Decaying ε (1.0 → 0.01) explores first and exploits later.

**What does alpha (α) do?**
The **learning rate**: how far each update moves Q[s,a] towards the new target. α = 1 replaces the old value with the
latest sample, α = 0.1 moves 10% of the way and so averages over many samples. In a stochastic environment the
target is noisy (the same move sometimes lands in a hole), so a small α gives more stable estimates. The cost is
that learning is slower and needs more episodes.

**What does gamma (γ) do?**
The **discount factor**: how much future reward counts compared to immediate reward. The only reward here is at the
goal, so γ decides how much value "reaching the goal in k steps" (γ^k) gives the earlier states. A γ close to 1 (0.99)
keeps the goal's value visible from far away and lets the agent prefer a long *safe* route over a short risky one.
A smaller γ pushes it towards short, riskier routes.

**What is the difference between SARSA and Q-learning?**
Both learn Q-values from (s, a, r, s'). **SARSA** (on-policy) bootstraps from Q[s', a'] with the action a' it will
really take, exploration included, so it learns the value of the policy it follows and tends to be more cautious
while exploring. **Q-learning** (off-policy) bootstraps from max_a Q[s', a], the value of acting greedily from s'
onwards, regardless of what it does next. So it learns the optimal greedy policy directly, even while behaving
randomly. As ε → 0 the two become the same. In this lab they reached similar final results (73.0% vs 70.4%; the
difference comes from one Q-learning seed). The lab's code is SARSA, although the text calls it Q-learning.

**Why does slipperiness limit the success rate?**
On the slippery lake the chosen move happens only 1/3 of the time, and 2/3 of the time the agent slides sideways. Some
cells have a hole next to them in a direction the agent cannot fully avoid, so every policy falls in with some
probability. The best achievable success rate is 74.4% with gym's 100-step limit and 82.4% with no limit (computed
exactly from the transition table). Without slipping the same agent reaches 100%. The limit comes from the
environment's randomness, not from the learning algorithm.

**Why do the baseline settings do badly?**
ε = 0.9 makes 90% of moves random, so training is almost a random walk, which reaches the goal ~2% of the time.
With only 100 episodes that is about 0–3 successes. The reward is sparse (only at the goal), so with no successes the
Q-table stays all zeros. Then the greedy policy is `argmax` of zeros = always LEFT, which scores 0%. Even with a couple of
successes, α = 0.85 overwrites the estimates with single noisy samples. Fixes: decay ε, train for 10,000+ episodes,
use α ≈ 0.1 and γ ≈ 0.99. That reaches 73% (SARSA), close to the 74.4% optimum.
