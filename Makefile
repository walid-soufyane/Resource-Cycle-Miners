.PHONY: install test lint data research results thesis clean

install:          ## editable install with dev tools
	pip install -e ".[dev]"

test:             ## unit tests
	pytest

lint:             ## style and static checks
	ruff check . && ruff format --check .

data:             ## synthetic planted and null worlds (SYNTHETIC)
	rcq synth --world planted --out data/synthetic/planted
	rcq synth --world null --out data/synthetic/null

research: data    ## full research run on the planted synthetic world
	rcq research --data data/synthetic/planted --tag planted --out results/planted

results:          ## every table, figure and macro used by the thesis (about 30-40 minutes)
	python scripts/generate_results.py

thesis:           ## build thesis/thesis.pdf (needs a TeX distribution with latexmk)
	cd thesis && latexmk -pdf -interaction=nonstopmode thesis.tex

clean:
	rm -rf results logs .pytest_cache .ruff_cache
	cd thesis && latexmk -c
