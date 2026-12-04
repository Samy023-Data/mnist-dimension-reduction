.PHONY: benchmark test

benchmark:
	python3 -m src.benchmark --epochs 160

test:
	python3 -m unittest discover -s tests -v
