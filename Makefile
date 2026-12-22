UV ?= uv
VENV ?= .venv

.PHONY: build clean

build:
	$(UV) sync --locked

clean:
	rm -rf $(VENV) build dist *.egg-info src/*.egg-info
