"""Every module, class and function of the package has a docstring.

The linter checks public names; this also covers private and nested ones.
"""

from __future__ import annotations

import ast

from conftest import ROOT


def _undocumented(tree: ast.Module, path: str) -> list[str]:
    """List the definitions of a module that lack a docstring."""
    missing = [] if ast.get_docstring(tree) else [f"{path}: module"]
    for node in ast.walk(tree):
        if isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ) and not ast.get_docstring(node):
            missing.append(f"{path}:{node.lineno} {node.name}")
    return missing


def test_everything_has_a_docstring():
    """No module, class, method or function is left undocumented."""
    missing = []
    for path in sorted((ROOT / "src" / "lorenzderby").rglob("*.py")):
        missing += _undocumented(ast.parse(path.read_text()), str(path.relative_to(ROOT)))
    assert not missing, "\n".join(missing)
