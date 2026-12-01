"""Contrôle de la copie finale du rapport PDF."""

from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

PDF = Path(__file__).resolve().parents[1] / "docs" / "Rapport_Projet.pdf"


def _pdf_text() -> str:
    reader = PdfReader(str(PDF))
    assert len(reader.pages) == 23, "La copie finale du rapport doit faire 23 pages."
    return re.sub(r"\s+", " ", " ".join(page.extract_text() or "" for page in reader.pages))


def test_final_pdf_has_expected_length_and_key_results() -> None:
    """La copie livrée contient bien la version finale du modèle et ses métriques."""
    text = _pdf_text()
    for expected in (
        "Modèle final : le Stacking",
        "0,7071",  # F1 macro en validation croisée
        "0,7003",  # F1 macro sur le test
        "0,7805",  # ROC-AUC sur le test
        "RSD16",
    ):
        assert expected in text, f"Élément absent du PDF final : {expected}"
