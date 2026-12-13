# Shortcuts for the common checks. None of these retrain models or touch the test set.
PY ?= python3

.PHONY: help test verify aggregate seeds confusion initloss stability check

help:
	@echo "make test       run the unit/smoke tests"
	@echo "make verify     check reported metrics against saved artifacts"
	@echo "make aggregate  rebuild results/comparison_table.md from summaries"
	@echo "make seeds      print mean +/- sample SD per configuration"
	@echo "make confusion  print the locked-test pixel confusion matrix"
	@echo "make initloss   check epoch-1 loss against the class-balance references (E9)"
	@echo "make stability  epoch-to-epoch F1 spread and threshold gain per run (FM3)"
	@echo "make check      test + verify"

test:
	$(PY) -m pytest -q

verify:
	$(PY) scripts/verify_reported_metrics.py

aggregate:
	PYTHONPATH=src $(PY) scripts/run_plan.py --aggregate-only

seeds:
	$(PY) scripts/summarize_seeds.py

confusion:
	$(PY) scripts/locked_test_confusion_matrix.py

initloss:
	$(PY) scripts/initial_loss_check.py

stability:
	$(PY) scripts/selection_stability.py

check: test verify
