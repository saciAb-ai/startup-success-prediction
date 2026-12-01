"""Relecture RSD16 : les sections 8 et 9 du rapport doivent refléter les JSON.

Le vérificateur est exécutable seul (``python docs/rapport/check_sections_8_9.py``)
et ici intégré à la suite pytest pour éviter toute dérive future des chiffres.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "docs" / "rapport" / "check_sections_8_9.py"

_spec = importlib.util.spec_from_file_location("check_sections_8_9", CHECKER)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)


def test_sections_8_and_9_match_the_versioned_results() -> None:
    assert checker.check(ROOT) == []
