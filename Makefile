# Shortcuts for the common checks. None of these retrain models or touch the test set.
PY ?= python3

.PHONY: help test verify aggregate seeds confusion initloss stability check demo figures

help:
	@echo "make test       run the unit/smoke tests"
	@echo "make verify     check reported metrics against saved artifacts"
	@echo "make aggregate  rebuild results/comparison_table.md from summaries"
	@echo "make seeds      print mean +/- sample SD per configuration"
	@echo "make confusion  print the locked-test pixel confusion matrix"
	@echo "make initloss   check epoch-1 loss against the class-balance references (E9)"
	@echo "make stability  epoch-to-epoch F1 spread and threshold gain per run (FM3)"
	@echo "make check      test + verify"
	@echo "make figures    rebuild the report bar charts from results/"
	@echo "make demo CKPT=path/to/best_model.pt   build the in-browser demo page"

test:
	$(PY) -m pytest -q

figures:
	$(PY) scripts/make_report_figures.py

demo:
ifndef CKPT
	$(error set CKPT, e.g. make demo CKPT=~/best_model.pt - a page built without one holds random weights)
endif
	$(PY) demo/build_demo.py $(CKPT)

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
