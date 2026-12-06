PY := ./.venv/bin/python

.PHONY: help setup dataset train evaluate ablation demo blind check test all clean-feedback

help:
	@echo "Project 33 — Multi-Modal Quality Inspection"
	@echo ""
	@echo "  make setup       create .venv and install requirements"
	@echo "  make dataset     download NEU-DET (if needed) and build paired dataset"
	@echo "  make train       train vision, text, early fusion + refit late fusion"
	@echo "  make evaluate    full test evaluation, challenge set, figures, tables"
	@echo "  make ablation    low-data ablation (10% / 25% / 100%)"
	@echo "  make demo        run the Flask demo on http://127.0.0.1:5001"
	@echo "  make blind       blind held-out demo (10 items, seed 11)"
	@echo "  make check       verify the local dataset counts"
	@echo "  make test        run the test suite"
	@echo "  make all         dataset + train + evaluate + test"
	@echo "  make clean-feedback  delete the demo feedback database"

setup:
	python3.9 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

dataset:
	$(PY) -m scripts.download_neu_det
	$(PY) -m src.build_dataset

train:
	$(PY) -m scripts.train_all

evaluate:
	$(PY) -m src.evaluate

ablation:
	$(PY) -m scripts.run_ablation

demo:
	$(PY) app/app.py

blind:
	$(PY) -m scripts.blind_demo --n 10 --seed 11

check:
	$(PY) -m scripts.download_neu_det --check

test:
	$(PY) -m pytest tests -q

all: dataset train evaluate test

clean-feedback:
	rm -f app/demo_feedback.db
	@echo "feedback database removed"
