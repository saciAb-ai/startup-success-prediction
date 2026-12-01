"""Non-régression des compteurs de tests annoncés dans le README et le rapport."""

from __future__ import annotations

import importlib.util
from pathlib import Path

CHECKER = Path(__file__).resolve().parents[1] / "docs" / "rapport" / "check_test_count.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_test_count", CHECKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readme_and_latex_test_counts_agree() -> None:
    """Les deux compteurs déclarés doivent rester identiques."""
    counts = _load_checker().declared_counts()
    assert counts["README.md"] == counts["rapport_projet.tex"] > 0
