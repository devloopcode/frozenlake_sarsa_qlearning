# FrozenLake lab - type `make` to see the commands.

ENV ?= frozenlake
N   ?= 2

# Python of the conda environment (no need to `conda activate`)
CONDA_BASE := $(shell conda info --base 2>/dev/null)
PY ?= $(firstword $(wildcard $(CONDA_BASE)/envs/$(ENV)/bin/python \
        /opt/anaconda3/envs/$(ENV)/bin/python $(HOME)/anaconda3/envs/$(ENV)/bin/python \
        /opt/miniconda3/envs/$(ENV)/bin/python $(HOME)/miniconda3/envs/$(ENV)/bin/python))
JUPYTER = $(dir $(PY))jupyter
LAB = $(PY) frozenlake_lab.py

# Apple Silicon: Python 3.7 / TF 2.1.0 only exist for x86_64 -> build the env for Rosetta
ifeq ($(shell uname -sm),Darwin arm64)
SUBDIR = CONDA_SUBDIR=osx-64
endif

.DEFAULT_GOAL := help

.PHONY: help setup activate deactivate check baseline qlearning improved watch deterministic all plots notebook notebook-run clean

help:
	@echo "FrozenLake lab"
	@echo "  make setup          create the '$(ENV)' conda env and install requirements.txt"
	@echo "  make activate       open a shell with '$(ENV)' active (type 'exit' to deactivate)"
	@echo "  make deactivate     how to leave that shell"
	@echo "  make baseline       the lab exactly as written (SARSA, eps 0.9, 100 episodes)"
	@echo "  make qlearning      same settings with the Q-learning update"
	@echo "  make improved       improved agent (eps decay, 20,000 episodes) ~73%"
	@echo "  make watch [N=5]    train, then watch the agent play N episodes in a window"
	@echo "  make deterministic  is_slippery=False -> 100%"
	@echo "  make all            every experiment + results table (~1 min)"
	@echo "  make plots          train the improved agent and show its plots in windows"
	@echo "  make notebook       open the notebook in Jupyter"
	@echo "  make notebook-run   rebuild the notebook from the script and run it top to bottom"
	@echo "  make clean          remove Python caches"

setup:
	$(SUBDIR) conda create -y -n $(ENV) --override-channels -c conda-forge python=3.7.12 pip
	$(SUBDIR) conda run -n $(ENV) pip install -r requirements.txt

# A Makefile cannot activate an env in YOUR current shell (each recipe runs in a child process).
# So `make activate` starts a new shell that loads your normal config and then runs `conda activate`.
# Leaving that shell with `exit` (or Ctrl-D) is the deactivate.
activate: check
	@echo "Activating '$(ENV)' in a new shell. Type 'exit' to deactivate and come back."
	@tmp=$$(mktemp -d); \
	if [ "$$(basename "$${SHELL:-/bin/zsh}")" = "bash" ]; then \
	  printf '[ -f ~/.bashrc ] && . ~/.bashrc\nconda activate $(ENV)\n' > $$tmp/rc; bash --rcfile $$tmp/rc -i; \
	else \
	  printf '[ -f ~/.zshrc ] && . ~/.zshrc\nconda activate $(ENV)\n' > $$tmp/.zshrc; ZDOTDIR=$$tmp zsh -i; \
	fi; rm -rf $$tmp; echo "Left '$(ENV)' (deactivated)."

deactivate:
	@if [ "$$CONDA_DEFAULT_ENV" = "$(ENV)" ]; then \
	  echo "You are inside '$(ENV)'. Type 'exit' (or 'conda deactivate') to leave it."; \
	else echo "'$(ENV)' is not active in this shell - nothing to deactivate."; fi

check:
	@test -x "$(PY)" || { echo "Conda env '$(ENV)' not found - run 'make setup' first."; exit 1; }

baseline: check
	$(LAB)

qlearning: check
	$(LAB) --algo qlearning

improved: check
	$(LAB) --preset improved

watch: check
	$(LAB) --preset improved --watch $(N)

deterministic: check
	$(LAB) --preset improved --slippery false --episodes 2000

all: check
	$(LAB) --all

plots: check
	$(LAB) --preset improved --show

notebook: check
	$(JUPYTER) notebook frozenlake_lab.ipynb

notebook-run: check
	$(PY) make_notebook.py
	$(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 frozenlake_lab.ipynb

clean:
	rm -rf __pycache__ .ipynb_checkpoints
