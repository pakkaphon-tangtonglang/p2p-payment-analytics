# One-command checks. CI (Linux) runs `make check`; on Windows use `.\check.ps1`.
# Tool rules live in pyproject.toml / .sqlfluff (written by the user, Layer 2).

ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= python
endif

.PHONY: check lint types sql imports test hooks install

check: lint types sql imports test hooks

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

types:
	$(PY) -m pyright src

sql:
	$(PY) -m sqlfluff lint sql

imports:
	$(PY) -c "from importlinter.cli import lint_imports_command as c; c()"

test:
	$(PY) -m pytest -q

hooks:
	$(PY) -m pre_commit run --all-files

install:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt -e .
