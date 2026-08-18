VENV := .venv/bin/python

setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

cartpole:
	$(VENV) -m src.dqn_cartpole

forecast:
	$(VENV) -m src.forecast

backtest:
	$(VENV) -m src.backtest

all:
	$(VENV) run_all.py

clean:
	rm -rf results/*.png results/*.json results/*.csv __pycache__ src/__pycache__
.PHONY: setup cartpole forecast backtest all clean test readme

test:
	$(VENV) -m pytest tests/ -q

readme:
	$(VENV) scripts/update_readme.py
