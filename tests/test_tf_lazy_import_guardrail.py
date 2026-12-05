"""Guardrails preventing import-time SystemExit and eager TF/Keras imports.

`src/models/vectorized_nn_sim_v2.py` previously imported `tensorflow` and
`keras` at module scope and raised `SystemExit` on ImportError, crashing
`pytest` collection in CPU/non-TF environments even though both
`tests/test_simulator_v2_extras.py` and `tests/test_simulator_v3.py` only
exercise pure-NumPy helpers.
"""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
LAZY_SIMULATOR_MODULES = (
    REPO_ROOT / "src/models/vectorized_nn_sim_v2.py",
    REPO_ROOT / "src/models/vectorized_nn_sim_v3.py",
)


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    ):
        return True
    return False


def _iter_module_level_stmts(stmts: list[ast.stmt]):
    """Yield statements executed at import time (excluding defs, classes, __main__)."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.If) and _is_main_guard(stmt):
            continue
        yield stmt
        for attr in ("body", "orelse", "finalbody"):
            sub = getattr(stmt, attr, None)
            if isinstance(sub, list):
                yield from _iter_module_level_stmts(sub)
        if isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                yield from _iter_module_level_stmts(handler.body)


def test_no_import_time_system_exit_in_src() -> None:
    """Library modules in src/ must never raise SystemExit or call sys.exit at import time."""
    offenders: list[str] = []
    for path in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for stmt in _iter_module_level_stmts(tree.body):
            if isinstance(stmt, ast.Raise) and stmt.exc is not None:
                exc = stmt.exc
                is_sysexit = (
                    (isinstance(exc, ast.Name) and exc.id == "SystemExit")
                    or (
                        isinstance(exc, ast.Call)
                        and isinstance(exc.func, ast.Name)
                        and exc.func.id == "SystemExit"
                    )
                )
                if is_sysexit:
                    offenders.append(f"{rel}:{stmt.lineno} raises SystemExit at import time")
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                func = stmt.value.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "sys"
                    and func.attr == "exit"
                ):
                    offenders.append(f"{rel}:{stmt.lineno} calls sys.exit() at import time")

    assert not offenders, (
        "Library modules must not exit the interpreter at import time (breaks pytest "
        "collection and non-GPU callers). Raise ImportError lazily when the optional "
        "dependency is actually invoked:\n  " + "\n  ".join(offenders)
    )


def test_no_top_level_tf_or_keras_import_in_v2_v3_simulators() -> None:
    """v2/v3 simulator modules must lazy-load tensorflow/keras inside inference helpers."""
    offenders: list[str] = []
    for path in LAZY_SIMULATOR_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT)
        for stmt in _iter_module_level_stmts(tree.body):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    root = alias.name.split(".")[0]
                    if root in {"tensorflow", "keras"}:
                        offenders.append(f"{rel}:{stmt.lineno} imports {alias.name} at module scope")
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                root = stmt.module.split(".")[0]
                if root in {"tensorflow", "keras"}:
                    offenders.append(f"{rel}:{stmt.lineno} imports from {stmt.module} at module scope")

    assert not offenders, (
        "Lazy-load tensorflow/keras via _import_tf_keras() on first model load/inference "
        "so pure-NumPy helpers and CI test suites run without TensorFlow installed:\n  "
        + "\n  ".join(offenders)
    )


def test_v2_ensure_model_loaded_raises_import_error_when_tf_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When TF is unavailable and a model file exists, raise ImportError (not SystemExit)."""
    from src.models.vectorized_nn_sim_v2 import V2Simulator, V2SimulatorConfig

    fake_model = tmp_path / "dummy.keras"
    fake_model.write_bytes(b"placeholder")
    sim = V2Simulator(
        V2SimulatorConfig(format_type="T20", gender="male", model_path=str(fake_model))
    )

    real_import = builtins.__import__

    def _block_tf(name, *args, **kwargs):
        if name.split(".")[0] in {"tensorflow", "keras"}:
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tf)
    with pytest.raises(ImportError, match="tensorflow"):
        sim._ensure_model_loaded()
