"""Build frozenlake_lab.ipynb from the '# %%' cells of frozenlake_lab.py.

Cells marked '# %% [markdown]' become markdown cells, '# %% [script]' (the command-line
part) is left out, and a few notebook cells that run the experiments are appended.
Run:  python make_notebook.py  &&  jupyter nbconvert --to notebook --execute --inplace frozenlake_lab.ipynb
"""
import re
import nbformat

source = open("frozenlake_lab.py").read()
parts = re.split(r"^# %%(.*)$", source, flags=re.M)   # [preamble, tag1, body1, tag2, body2, ...]

cells = []
for tag, body in zip(parts[1::2], parts[2::2]):
    tag, body = tag.strip(), body.strip("\n")
    if tag == "[script]":
        continue
    if tag == "[markdown]":
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))

cells += [
    nbformat.v4.new_markdown_cell(
        "## Run the lab exactly as specified (Tasks 7 and 8)\n"
        "SARSA update (the lab's rule), epsilon = 0.9 fixed, 100 episodes, alpha = 0.85, gamma = 0.95."),
    nbformat.v4.new_code_cell(
        "Q, rewards = run_experiment('sarsa', episodes=total_episodes, eps_start=0.9, eps_end=None,\n"
        "                            lr=0.85, discount=0.95, slippery=True, render=False, seed=SEED)\n"
        "print('training successes:', int(rewards.sum()), '/', total_episodes)\n"
        "evaluate(Q, n_episodes=100, seed=SEED + 1000)"),
    nbformat.v4.new_markdown_cell("## Additional task: print and draw the Q-table"),
    nbformat.v4.new_code_cell(
        "print_q_table(Q)\n"
        "save_outputs(Q, 'baseline_sarsa', 'SARSA baseline (seed 42)', show=True)"),
    nbformat.v4.new_markdown_cell(
        "## Analysis and improvement\n"
        "Random and optimal reference points, both algorithms with the lab settings (5 seeds), "
        "the improved settings (epsilon decay, 20,000 episodes, alpha = 0.1, gamma = 0.99, 5 seeds), "
        "and the non-slippery lake. Everything is saved to `results/`."),
    nbformat.v4.new_code_cell("rows = run_all(show=True)"),
    nbformat.v4.new_markdown_cell("## Results table"),
    nbformat.v4.new_code_cell("from IPython.display import Markdown\nMarkdown(results_table(rows))"),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (frozenlake)", "language": "python"}
nbformat.write(nb, "frozenlake_lab.ipynb")
print(f"wrote frozenlake_lab.ipynb with {len(cells)} cells")
