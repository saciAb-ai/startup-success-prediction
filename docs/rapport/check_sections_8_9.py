"""Relecture RSD16 : vérifier les chiffres des sections 8 et 9 du rapport.

Aucune valeur n'est saisie à la main : tout est relu depuis les résultats
versionnés dans ``reports/`` et comparé au source LaTeX. En cas d'écart, le
script lève ``AssertionError`` en listant les tokens attendus absents.

Usage (depuis la racine du dépôt) ::

    python docs/rapport/check_sections_8_9.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _comma(value: float, digits: int = 4) -> str:
    """Format français utilisé par le rapport (virgule décimale)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _load_json(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def check(root: Path = ROOT) -> list[str]:
    """Retourne la liste des incohérences (vide si le rapport est à jour)."""
    tex = (root / "docs" / "rapport" / "rapport_projet.tex").read_text(
        encoding="utf-8"
    )
    # Les tableaux sont inclus par \tablesrc : ils font partie du rapport.
    for table in sorted((root / "docs" / "rapport" / "tables").glob("*.tex")):
        tex += "\n" + table.read_text(encoding="utf-8")
    # LaTeX écrit la virgule décimale « 0{,}098 » ; on la ramène à « 0,098 ».
    tex = tex.replace("{,}", ",")
    comparison = _load_json(root, "reports/models_comparison.json")
    stacking = comparison["models"]["stacking"]
    significance = _load_json(root, "reports/significance.json")
    stacking_report = _load_json(root, "reports/stacking_results.json")["models"][
        "stacking"
    ]
    advanced_robustness = _load_json(root, "reports/robustness.json")["models"]
    facts = _load_json(root, "docs/rapport/figures/chiffres.json")

    errors: list[str] = []

    def require(token: str, origin: str) -> None:
        if token not in tex:
            errors.append(f"{token!r} attendu dans le rapport (source : {origin})")

    # Section 8 : benchmark, erreurs, stabilité, significativité.
    require("\\section{Résultats}", "section 8")
    require("onze modèles", "models_comparison.json")
    require("2\\,626", "dataset (2 626 lignes de test)")
    for key in ("cv_f1_macro", "cv_f1_std"):
        require(_comma(stacking[key]), f"stacking.{key}")
    for key in ("f1_macro", "balanced_accuracy", "roc_auc", "f1_fermeture"):
        require(_comma(stacking["test"][key]), f"stacking.test.{key}")
    require(_comma(comparison["models"]["zero_r"]["test"]["f1_macro"], 3), "Zero-R")
    require(
        _comma(advanced_robustness["random_forest"]["overall_mean"], 4),
        "robustesse Random Forest",
    )
    require(
        _comma(advanced_robustness["svm"]["overall_mean"], 4),
        "robustesse SVM",
    )
    robustness = stacking_report["robustness"]
    require(_comma(robustness["overall_mean"], 4), "robustesse Stacking")
    require(_comma(robustness["overall_std"], 4), "robustesse Stacking")
    p_values = [
        entry["vs_final_ttest"]["p"]
        for key, entry in significance["models"].items()
        if key != "stacking" and "vs_final_ttest" in entry
    ]
    require(_comma(min(p_values), 2), "p-value minimale du t-test corrigé")
    require(_comma(max(p_values), 2), "p-value maximale du t-test corrigé")

    # Section 9 : modèle final, métriques, calibration, sur-apprentissage.
    require("\\section{Modèle final : le Stacking}", "section 9")
    require("\\texttt{models/final\\_pipeline.joblib}", "fichier exporté")
    for name, coefficient in stacking_report["meta_coefficients"].items():
        require(_comma(coefficient, 2), f"méta-coefficient {name}")
    matrix = facts["confusion"]
    recall_success = matrix[1][1] / sum(matrix[1])
    recall_closure = matrix[0][0] / sum(matrix[0])
    precision_closure = matrix[0][0] / (matrix[0][0] + matrix[1][0])
    for value, origin in (
        (recall_success, "rappel succès"),
        (recall_closure, "rappel fermeture"),
        (precision_closure, "précision fermeture"),
    ):
        require(f"{_comma(100 * value, 1)}~\\%", origin)
    require(_comma(significance["models"]["stacking"]["brier"], 3), "Brier Stacking")
    require(_comma(facts["f1_train"], 3), "F1 macro sur le train")
    curve = significance["learning_curve"]["valid_mean"]
    require(_comma(curve[0], 3), "courbe d'apprentissage (20 % du train)")
    require(_comma(curve[-1], 3), "courbe d'apprentissage (train complet)")
    # Seules ces trois valeurs sont citées dans le texte (les autres sont dans la figure).
    for feature in ("Année de création", "Secteur principal", "Pays (code)"):
        require(
            _comma(facts["permutation"][feature], 3),
            f"importance par permutation ({feature})",
        )

    return errors


def main() -> int:
    errors = check()
    if errors:
        print("Relecture RSD16 : incohérences détectées")
        for error in errors:
            print(f" - {error}")
        return 1
    print("Relecture RSD16 : sections 8 et 9 cohérentes avec les résultats versionnés")
    return 0


if __name__ == "__main__":
    sys.exit(main())
