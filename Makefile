.PHONY: test fmt
test:
	python test_main.py

fmt:
	black *.py