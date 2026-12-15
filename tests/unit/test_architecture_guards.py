"""Architecture guard tests for package dependency direction."""

from __future__ import annotations

import ast
from pathlib import Path


def test_core_does_not_import_execution() -> None:
    """Ensure no module under src/cua/core imports from cua.execution."""
    core_dir = Path(__file__).resolve().parents[2] / "src" / "cua" / "core"
    violations: list[str] = []

    for py_file in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "cua.execution" or alias.name.startswith("cua.execution."):
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "cua.execution" or node.module.startswith("cua.execution."))
            ):
                violations.append(f"{py_file.name}:{node.lineno}: from {node.module}")

    assert not violations, f"Forbidden cua.execution imports in cua.core: {violations}"
