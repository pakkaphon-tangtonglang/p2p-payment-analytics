"""The Docker image holds only the serving code and requirements-api.txt: every import of
that code must be in the image, or the container builds but fails at start."""

import ast
import re
import sys
from pathlib import Path

SERVING_FILES = [Path("src/p2p/ml/serving.py"), *sorted(Path("api").glob("*.py"))]
PROJECT_MODULES_IN_IMAGE = {"p2p.ml.serving"}


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.add(node.module)
    return names


def requirement_names() -> set[str]:
    lines = Path("requirements-api.txt").read_text(encoding="utf-8").splitlines()
    return {
        re.split(r"[=<>]", line)[0].strip().lower()
        for line in lines
        if line.strip() and not line.startswith("#")
    }


def test_serving_code_imports_only_what_the_image_has() -> None:
    installed = requirement_names()
    missing: list[str] = []
    for path in SERVING_FILES:
        for module in imported_modules(path):
            top = module.split(".")[0]
            if top in sys.stdlib_module_names or top == "api":
                continue
            if top == "p2p":
                if module not in PROJECT_MODULES_IN_IMAGE:
                    missing.append(f"{path}: {module} (not copied into the image)")
            elif top not in installed:
                missing.append(f"{path}: {module} (not in requirements-api.txt)")
    assert missing == []


def test_dockerfile_copies_the_serving_code_and_bundle() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    for needed in ["src/p2p/ml/serving.py", "api/", "models/serving_bundle.json"]:
        assert needed in dockerfile
    assert "uvicorn" in requirement_names()


def test_api_requirements_match_the_lock() -> None:
    lock = Path("requirements-lock.txt").read_text(encoding="utf-8").lower().splitlines()
    for line in Path("requirements-api.txt").read_text(encoding="utf-8").lower().splitlines():
        if line.strip() and not line.startswith("#"):
            assert line.strip() in lock, f"{line} differs from requirements-lock.txt"
