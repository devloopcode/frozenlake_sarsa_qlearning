# FrozenLake Lab – A Slippery Challenge

My solution for the Deep RL lab: a Q-table agent on gym's `FrozenLake-v1` (4x4, slippery).

- `frozenlake_lab.py` – the code (all lab tasks)
- `frozenlake_lab.ipynb` – same code as a notebook, with outputs
- `make_notebook.py` – rebuilds the notebook from the script
- `Makefile` – shortcuts to run everything
- `environment.yml` / `requirements.txt` – the environment

## Setup

```bash
make setup
```

Or by hand:

```bash
CONDA_SUBDIR=osx-64 conda create -n frozenlake --override-channels -c conda-forge python=3.7.12 pip
conda activate frozenlake
pip install -r requirements.txt
```

(`CONDA_SUBDIR=osx-64` is only needed on Apple Silicon Macs.)

**Problems I had on my Mac (M-series):**
- Python 3.7 and TensorFlow 2.1.0 don't exist for Apple Silicon, so I made an Intel (x86_64) env that runs with Rosetta.
- TensorFlow 2.1.0 installs but crashes on import (needs AVX, Rosetta doesn't have it). This lab doesn't use TF, so it's fine. For later labs, use Colab or an Intel/Linux PC.
- pip picked pyglet 2.0.10, which doesn't work on Python 3.7, so I pinned pyglet 1.5.27.
- conda's default channel asks to accept its Terms of Service, so I used conda-forge instead.

All other versions are as the lab asked (gym 0.25.2, protobuf 3.20.3, ...).

## How to run

```bash
make                # list all commands
make baseline       # the lab exactly as written
make improved       # improved agent (~73%)
make watch N=5      # watch the trained agent play in a window
make deterministic  # non-slippery lake (100%)
make all            # all experiments + results table (~1 min)
make plots          # show the plots
make notebook       # open the notebook
make activate       # open a shell with the env active (type `exit` to leave)
```

Or directly: `python frozenlake_lab.py --algo sarsa|qlearning --episodes N --slippery true|false --render`

## gym 0.25.2 notes

I checked these by running them:
- `env.reset()` returns just the state (an int).
- `env.step()` returns 4 values by default. I use `new_step_api=True`, so it returns 5: `state, reward, terminated, truncated, info`.
- Rendering: `--render` opens a pygame window. If there's no screen, it prints the board as text instead of crashing.
- Seeds are set for numpy and the env, so results are the same every run.

## The tasks

1. Import gym, numpy, matplotlib
2. Make the env: `gym.make('FrozenLake-v1')`
3. Parameters: epsilon=0.9, episodes=100, max_steps=100, alpha=0.85, gamma=0.95
4. Q-table of zeros, shape (16 states, 4 actions)
5. `choose_action()` – epsilon-greedy: random action with probability epsilon, otherwise the best one
6. `update()` – `Q[s,a] += alpha * (r + gamma*Q[s2,a2] - Q[s,a])`
7. Training loop
8. Evaluation: play greedy for 100 episodes and print the Average Reward (= success rate)
9. Extra: print the Q-table, plus a heatmap and an arrow map of the policy

## What I found

**The lab's update is SARSA, not Q-learning.** It uses `Q[s2, a2]`, the next action the agent actually takes. That's SARSA (on-policy). Q-learning uses the best next action instead: `max Q[s2, :]`. I implemented both (`--algo`).

**The baseline is bad (0%).** With epsilon=0.9 the agent moves randomly 90% of the time, and 100 episodes is way too few. The only reward is at the goal, and the agent almost never got there (0 times with seed 42). So the Q-table stayed all zeros, and the greedy agent just goes LEFT forever, which never wins. A random agent gets 1.9%.

**The improved version works (~73%).** Changes: epsilon goes down from 1.0 to 0.01, 20,000 episodes, alpha=0.1, gamma=0.99. The best possible score is 74.4% (I calculated it exactly from the env's transition table). It's ~82% with no step limit, but gym stops episodes at 100 steps. So the agent is close to perfect, and the slipping is what holds it back.

**Without slipping it gets 100%**, because every move goes where you want. On the slippery lake you only move the right way 1/3 of the time, so some falls can't be avoided.

**Results** (5 seeds, 1000 test episodes each):

| algorithm | episodes | epsilon | alpha | gamma | success rate |
|---|---|---|---|---|---|
| random agent | – | – | – | – | 1.9% |
| best possible | – | – | – | – | 74.4% |
| SARSA, lab settings | 100 | 0.9 | 0.85 | 0.95 | 0.0% |
| Q-learning, lab settings | 100 | 0.9 | 0.85 | 0.95 | 9.3% |
| SARSA, improved | 20,000 | 1.0 → 0.01 | 0.1 | 0.99 | **73.0%** |
| Q-learning, improved | 20,000 | 1.0 → 0.01 | 0.1 | 0.99 | **70.4%** |
| Q-learning, not slippery | 2,000 | 1.0 → 0.01 | 0.1 | 0.99 | **100%** |

Q-learning's average is lower because of one bad seed (52.9%). The other 4 seeds were 74–76%.

## Questions & Answers

**What does epsilon do?**
It's the chance of taking a random action. Random moves help explore at the start; later you want to use what you learned. That's why decreasing it works better than keeping it at 0.9.

**What does alpha do?**
The learning rate: how much each update changes the Q-value. A big alpha (0.85) jumps around because the lake is random. A small alpha (0.1) averages things out but needs more episodes.

**What does gamma do?**
How much future rewards count. The only reward is at the goal, so a high gamma (0.99) lets the agent "see" the goal from far away and choose a longer but safer path.

**SARSA vs Q-learning?**
SARSA learns from the action it really takes next, random moves included (on-policy). Q-learning learns from the best next action (off-policy). Here both ended up about the same.

**Why does slipping limit the success rate?**
You only go where you want 1/3 of the time. Next to some holes every move has a chance of sliding in. So even the best policy wins only 74.4% of the time (within 100 steps).

**Why do the baseline settings do badly?**
Too much randomness (epsilon=0.9), too few episodes (100), and a reward only at the goal. The agent almost never reaches the goal, so it learns nothing.
