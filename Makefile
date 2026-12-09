PY ?= python

.PHONY: setup test lint qa data split memory-paper memory-t1 plot figures badges

setup:          ## install on a GPU machine and check CUDA + model access
	bash scripts/setup_env.sh

test:           ## CPU unit tests with a tiny random model
	$(PY) -m pytest

lint:
	ruff check src scripts tests

qa:             ## question files only (57 MB)
	$(PY) scripts/download_enginemt.py --qa-only

data:           ## questions and signals (about 18.9 GB)
	$(PY) scripts/download_enginemt.py

split:          ## clean train/test split, no shared windows
	$(PY) scripts/make_clean_split.py

memory-paper:   ## reproduce OpenTSLM Table 11
	$(PY) scripts/memory_sweep.py --config configs/memory/paper_table11.yaml

memory-t1:      ## Technique 1 sweep, 1k to 50k tokens
	$(PY) scripts/memory_sweep.py --config configs/memory/t1_sweep.yaml

plot:
	$(PY) scripts/plot_memory.py results/memory/*.csv --out results/memory/memory.png

figures:        ## README figures, light and dark, from one results folder
	$(PY) scripts/readme_figures.py --results results/2026-11-08_h200

diagrams:       ## README diagrams, light and dark, in assets/diagrams
	$(PY) scripts/readme_diagrams.py

badges:         ## static README badges in assets/badges (needs internet once)
	$(PY) scripts/make_badges.py
