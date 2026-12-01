"""Vérifie que les compteurs de tests du README et du rapport sont à jour.

Usage (depuis la racine du dépôt) ::

    python docs/rapport/check_test_count.py

La commande collecte les tests avec pytest (sans les exécuter), puis compare le
résultat avec ``\\NbTests`` dans ``docs/rapport/rapport_projet.tex`` et avec le
commentaire de la ligne ``pytest -q`` du ``README.md``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
LATEX = ROOT / "docs" / "rapport" / "rapport_projet.tex"

COLLECTED_RE = re.compile(r"(\d+) tests? collected")
README_RE = re.compile(r"python -m pytest -q[^\n]*?#\s*(\d+)\s+tests")
LATEX_RE = re.compile(r"\\newcommand\{\\NbTests\}\{(\d+)\}")


def collected_test_count() -> int:
    """Nombre de tests collectés par pytest, sans les exécuter."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    match = COLLECTED_RE.search(result.stdout)
    if match is None:
        raise RuntimeError(f"Impossible de lire le nombre de tests collectés :\n{result.stdout[-500:]}")
    return int(match.group(1))


def declared_counts() -> dict[str, int]:
    """Compteurs déclarés dans le README et la source LaTeX."""
    readme_text = README.read_text(encoding="utf-8")
    latex_text = LATEX.read_text(encoding="utf-8")
    readme_match = README_RE.search(readme_text)
    latex_match = LATEX_RE.search(latex_text)
    if readme_match is None:
        raise RuntimeError("Compteur de tests introuvable dans README.md (ligne `pytest -q`).")
    if latex_match is None:
        raise RuntimeError("Compteur \\NbTests introuvable dans rapport_projet.tex.")
    return {"README.md": int(readme_match.group(1)), "rapport_projet.tex": int(latex_match.group(1))}


def main() -> int:
    actual = collected_test_count()
    declared = declared_counts()
    mismatches = {name: value for name, value in declared.items() if value != actual}
    if mismatches:
        details = ", ".join(f"{name}: {value}" for name, value in mismatches.items())
        print(f"Compteurs de tests obsolètes (pytest collecte {actual} tests) : {details}")
        print("Mettre à jour README.md et \\NbTests dans docs/rapport/rapport_projet.tex.")
        return 1
    print(f"Compteurs de tests cohérents : {actual} tests collectés, README et LaTeX alignés.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
