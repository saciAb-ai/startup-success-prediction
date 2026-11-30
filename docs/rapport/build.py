"""Reconstruit le rapport : figures, tableaux, compilation LaTeX, copie dans docs/Rapport_Projet.pdf.

Usage (depuis la racine du dépôt) ::

    python docs/rapport/build.py            # tout
    python docs/rapport/build.py --latex    # compilation seule (figures et tableaux déjà à jour)

Nécessite pdflatex (TeX Live) avec les paquets babel, tikz, booktabs, adjustbox.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
TEX = "rapport_projet.tex"
OUTPUT = DOCS / "Rapport_Projet.pdf"


def run(command: list[str], cwd: Path) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    if "--latex" not in sys.argv:
        run([sys.executable, str(HERE / "make_figures.py")], DOCS.parent)
        run([sys.executable, str(HERE / "make_tables.py")], DOCS.parent)
    for _ in range(2):  # deux passes : table des matières et renvois
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", TEX], cwd=HERE, check=True,
                       stdout=subprocess.DEVNULL)
    shutil.copyfile(HERE / "rapport_projet.pdf", OUTPUT)
    for suffix in (".aux", ".log", ".out", ".toc", ".pdf"):
        (HERE / f"rapport_projet{suffix}").unlink(missing_ok=True)
    print(f"Rapport : {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
