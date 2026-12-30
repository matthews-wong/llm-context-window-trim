.PHONY: test validate

test:
	python3 -m unittest discover -s tests -v

validate: test
	@echo "All 40 tests passed. No external dependencies required."
