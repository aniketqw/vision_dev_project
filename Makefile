.PHONY: test reproduce-small figures
test:
	python -m pytest -q
# CPU-only check of the whole code path (about 5 minutes; a demo, not a result)
reproduce-small: test
	visiondev demo --model examples/cifar10_simplecnn.py:SimpleCNN --quick --yes --no-open --cifar-root ./data
# rebuild every table and chart of the paper from results/
figures:
	python scripts/make_figures.py
