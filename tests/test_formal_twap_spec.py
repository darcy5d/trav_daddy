"""Guardrails and TLC runner for the TWAP TLA+ formal specification."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = REPO_ROOT / "formal" / "twap"
SPEC_PATH = FORMAL_DIR / "TwapStateMachine.tla"
FIXED_CFG = FORMAL_DIR / "TwapFixed.cfg"
BUG_CFGS = {
    "TwapBug68319de.cfg": "LedgerStatusCheck",
    "TwapBug3e3e18b.cfg": "NoUntrackedOpenClobOrders",
    "TwapBugB9ddb22.cfg": "NoOvercountedOpenStake",
}


def _find_tla2tools_jar() -> Path | None:
    candidates = []
    env_jar = os.environ.get("TLA2TOOLS_JAR")
    if env_jar:
        candidates.append(Path(env_jar))
    candidates.append(Path("/tmp/tla2tools.jar"))
    for path in candidates:
        if path.is_file():
            return path
    return None


def _run_tlc(jar: Path, cfg_path: Path, metadir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-deadlock",
            "-noGenerateSpecTE",
            "-cleanup",
            "-workers",
            "1",
            "-metadir",
            str(metadir),
            "-config",
            str(cfg_path),
            str(SPEC_PATH),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_formal_twap_files_present_and_bounded():
    """The TLA+ spec, configs, and README must exist and stay concise."""
    assert SPEC_PATH.is_file(), f"Missing {SPEC_PATH}"
    assert (FORMAL_DIR / "README.md").is_file()
    assert FIXED_CFG.is_file()
    for cfg_name in BUG_CFGS:
        assert (FORMAL_DIR / cfg_name).is_file(), f"Missing {cfg_name}"

    line_count = len(SPEC_PATH.read_text(encoding="utf-8").splitlines())
    assert 120 <= line_count <= 260, (
        f"TwapStateMachine.tla has {line_count} lines; keep the model concise (~150-250 lines)."
    )


def test_tlc_fixed_config_passes_and_bug_configs_violate_invariants(tmp_path: Path):
    """Run TLC when Java + tla2tools.jar are available to verify fixed passes and bugs fail."""
    java_bin = shutil.which("java")
    jar = _find_tla2tools_jar()
    if not java_bin or jar is None:
        pytest.skip("Java or tla2tools.jar not installed (set TLA2TOOLS_JAR to run TLC)")

    fixed = _run_tlc(jar, FIXED_CFG, tmp_path / "meta-fixed")
    assert fixed.returncode == 0, (
        f"Expected TwapFixed.cfg to pass TLC, got exit {fixed.returncode}:\n"
        f"{fixed.stdout}\n{fixed.stderr}"
    )
    assert "Model checking completed. No error has been found." in fixed.stdout

    for cfg_name, expected_invariant in BUG_CFGS.items():
        res = _run_tlc(jar, FORMAL_DIR / cfg_name, tmp_path / f"meta-{cfg_name}")
        assert res.returncode != 0, (
            f"Expected {cfg_name} to FAIL TLC by violating {expected_invariant}, "
            f"but TLC exited 0:\n{res.stdout}"
        )
        assert f"Invariant {expected_invariant} is violated." in res.stdout, (
            f"Expected {cfg_name} to violate {expected_invariant}, got:\n{res.stdout}"
        )
