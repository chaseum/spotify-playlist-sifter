PYTHON ?= python

.PHONY: run test msd_build msd_index sifter_profile

run:
	$(PYTHON) -m uvicorn app.main:app --reload --port 8000

test:
	$(PYTHON) -m pytest -q

msd_build:
	$(PYTHON) ml/train.py

msd_index:
	$(PYTHON) ml/eval.py

sifter_profile:
	$(PYTHON) -m cProfile -s cumtime ml/eval.py
