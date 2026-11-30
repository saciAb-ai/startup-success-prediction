"""Construit le tableau comparatif unique des six modeles.

Projet : Prediction du succes ou de l'echec des startups a partir de leurs
caracteristiques initiales (mini-projet Data Mining).

Role de ce module
-----------------
Lire les fichiers de resultats deja produits par l'equipe :

- ``reports/cs23_classical_results.json`` : Zero-R, KNN, Decision Tree,
  Gaussian Naive Bayes (module ``train_classical.py``) ;
- ``reports/advanced_models_results.json`` : Random Forest, SVM (module
  ``train_advanced.py``) ;
- ``reports/cs23_ensemble_results.json`` (facultatif) : XGBoost, AdaBoost
  (module ``train_ensemble.py``), modeles complementaires aux six imposes.

Puis produire une comparaison homogene :

- ``reports/models_comparison.json`` : donnees structurées et reproductibles ;
- ``reports/models_comparison.md`` : tableau lisible pour le rapport.

Le script ne reentraine aucun modele et ne lit pas le jeu de test. Il verifie
que les sources decrivent le meme protocole (CSV, variables, split, critere CV),
signale les ecarts, puis classe les modeles selon le critere unique fixe a
l'avance : le F1 macro de validation croisee (jamais le score de test).

Usage
-----
::

    python src/compare_models.py
    python src/compare_models.py --json reports/models_comparison.json --md reports/models_comparison.md

Statut
------
Le classement est calcule ; la decision finale de l'equipe et sa justification
sont ecrites dans ``docs/final_model_decision.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSICAL = PROJECT_ROOT / "reports" / "cs23_classical_results.json"
DEFAULT_ADVANCED = PROJECT_ROOT / "reports" / "advanced_models_results.json"
DEFAULT_ENSEMBLE = PROJECT_ROOT / "reports" / "cs23_ensemble_results.json"
DEFAULT_STACKING = PROJECT_ROOT / "reports" / "stacking_results.json"
DEFAULT_JSON_OUTPUT = PROJECT_ROOT / "reports" / "models_comparison.json"
DEFAULT_MD_OUTPUT = PROJECT_ROOT / "reports" / "models_comparison.md"

COMPARISON_STATUS = "ranked_by_cv_f1_macro"
DECISION_DOCUMENT = "docs/final_model_decision.md"

# Ordre du protocole commun (docs/methodology.md).
MODEL_ORDER: tuple[str, ...] = (
    "zero_r",
    "knn",
    "decision_tree",
    "naive_bayes",
    "random_forest",
    "svm",
)

# Modeles complementaires (facultatifs) : presents si leur source est fournie.
OPTIONAL_MODEL_ORDER: tuple[str, ...] = (
    "xgboost",
    "adaboost",
    "lightgbm",
    "logreg_elasticnet",
    "stacking",
)

MODEL_NAMES: dict[str, str] = {
    "zero_r": "Zero-R",
    "knn": "KNN",
    "decision_tree": "Decision Tree",
    "naive_bayes": "Gaussian Naive Bayes",
    "random_forest": "Random Forest",
    "svm": "SVM",
    "xgboost": "XGBoost",
    "adaboost": "AdaBoost",
    "lightgbm": "LightGBM",
    "logreg_elasticnet": "Reg. logistique ElasticNet",
    "stacking": "Stacking (RF + LightGBM + ElasticNet)",
}

MODEL_GROUPS: dict[str, str] = {
    "zero_r": "classiques",
    "knn": "classiques",
    "decision_tree": "classiques",
    "naive_bayes": "classiques",
    "random_forest": "avances",
    "svm": "avances",
    "xgboost": "ensemblistes",
    "adaboost": "ensemblistes",
    "lightgbm": "ensemblistes",
    "logreg_elasticnet": "lineaires",
    "stacking": "stacking",
}

# Effectifs attendus du CSV de reference sans ISR (consigne SA).
EXPECTED_DATASET = {
    "raw_rows": 65403,
    "kept_rows": 13129,
    "train_rows": 10503,
    "test_rows": 2626,
}

METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "roc_auc",
    "precision_fermeture",
    "recall_fermeture",
    "f1_fermeture",
)


def load_source(path: str | Path) -> dict[str, Any]:
    """Charge un fichier de resultats JSON.

    Leve
    ----
    FileNotFoundError
        Si le fichier est absent.
    ValueError
        Si la structure ne contient pas de section ``models`` exploitable.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de resultats introuvable : {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("models"), dict) or not payload["models"]:
        raise ValueError(f"Aucun modele exploitable dans : {path}")
    return payload


def normalize_path(value: object) -> str:
    """Normalise un chemin pour comparer des sources ecrites sous Windows/Linux."""
    if value is None:
        return ""
    return str(value).replace("\\", "/").strip().lstrip("./")


def _normalise_model(key: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """Extrait les champs comparables d'un modele, sans inventer de valeur."""
    test = dict(entry.get("test") or {})
    confusion = test.pop("confusion_matrix", None)
    metrics = {
        key_metric: test.get(key_metric)
        for key_metric in METRIC_KEYS
    }
    return {
        "display_name": MODEL_NAMES.get(key, key),
        "group": MODEL_GROUPS.get(key, "autre"),
        "best_params": dict(entry.get("best_params") or {}),
        "cv_f1_macro": entry.get("cv_score", entry.get("best_cv_score")),
        "cv_f1_std": entry.get("cv_std"),
        "cv_balanced_accuracy": entry.get("cv_balanced_accuracy"),
        "cv_balanced_std": entry.get("cv_balanced_std"),
        "test": metrics,
        "confusion_matrix": confusion,
        "n_train": entry.get("n_train"),
        "n_test": entry.get("n_test"),
    }


def collect_models(sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fusionne les modeles des sources, dans l'ordre du protocole.

    Leve
    ----
    ValueError
        Si un modele attendu manque ou si des cles inconnues apparaissent.
    """
    merged: dict[str, Any] = {}
    for source in sources:
        for key, entry in source.get("models", {}).items():
            if key in merged:
                raise ValueError(f"Modele en double : {key}")
            merged[key] = _normalise_model(key, entry)

    known = MODEL_ORDER + OPTIONAL_MODEL_ORDER
    missing = [key for key in MODEL_ORDER if key not in merged]
    unexpected = sorted(set(merged) - set(known))
    if missing:
        raise ValueError(f"Modeles manquants : {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"Modeles inattendus : {', '.join(unexpected)}")
    return {key: merged[key] for key in known if key in merged}


def rank_models(models: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Classe les modeles par F1 macro de validation croisee (critere unique).

    Le score de test n'intervient pas dans le classement : il sert seulement a
    confirmer, une fois, la generalisation du modele retenu. Zero-R (sans CV)
    est exclu du classement. ``gap_to_second`` permet de juger si l'ecart est
    plus grand que la variabilite entre folds (``cv_f1_std``).
    """
    ranked = sorted(
        (
            (key, float(model["cv_f1_macro"]))
            for key, model in models.items()
            if model.get("cv_f1_macro") is not None
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return {"criterion": "cv_f1_macro", "ranking": [], "best": None}
    gap = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
    return {
        "criterion": "cv_f1_macro",
        "ranking": [key for key, _ in ranked],
        "best": ranked[0][0],
        "best_cv_f1_macro": ranked[0][1],
        "gap_to_second": gap,
    }


def _check(name: str, expected: Any, values: Sequence[Any]) -> dict[str, Any]:
    """Construit un controle de coherence lisible."""
    normalised = [value if not isinstance(value, str) else normalize_path(value) for value in values]
    expected_norm = expected if not isinstance(expected, str) else normalize_path(expected)
    ok = all(value == expected_norm for value in normalised)
    return {
        "name": name,
        "expected": expected_norm,
        "values": normalised,
        "ok": ok,
    }


def protocol_checks(
    classical: Mapping[str, Any],
    advanced: Mapping[str, Any],
    *extra: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Verifie que toutes les sources decrivent le meme protocole."""
    sources = (classical, advanced, *extra)
    protos = [dict(source.get("protocol") or {}) for source in sources]
    datas = [dict(source.get("dataset") or {}) for source in sources]
    a_proto = protos[1]

    checks = [
        _check(
            "chemin_donnees",
            "data/raw/startup_data.csv",
            [proto.get("data_path") for proto in protos],
        ),
        _check(
            "variables",
            list(a_proto.get("features") or []),
            [proto.get("features") for proto in protos],
        ),
        _check(
            "exclues",
            ["founding_month"],
            [proto.get("excluded") for proto in protos],
        ),
        _check(
            "critere_cv",
            "f1_macro",
            [proto.get("scoring") for proto in protos],
        ),
        _check("folds", 5, [proto.get("cv_folds") for proto in protos]),
        _check(
            "graine",
            42,
            [proto.get("random_state") for proto in protos],
        ),
    ]

    for name, expected in EXPECTED_DATASET.items():
        checks.append(
            _check(
                f"effectif_{name}",
                expected,
                [data.get(name) for data in datas],
            )
        )

    return checks


def _display_path(path: str | Path) -> str:
    """Chemin relatif au depot quand c'est possible (rapports portables)."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_comparison(
    classical_path: str | Path = DEFAULT_CLASSICAL,
    advanced_path: str | Path = DEFAULT_ADVANCED,
    ensemble_path: str | Path | None = None,
    stacking_path: str | Path | None = None,
) -> dict[str, Any]:
    """Charge les sources et construit la comparaison complete.

    ``ensemble_path`` est facultatif : sans lui, seuls les six modeles imposes
    sont compares.
    """
    classical = load_source(classical_path)
    advanced = load_source(advanced_path)
    ensemble = load_source(ensemble_path) if ensemble_path is not None else None
    stacking = load_source(stacking_path) if stacking_path is not None else None
    extra = tuple(source for source in (ensemble, stacking) if source is not None)

    classical_versions = dict(classical.get("versions") or {})
    advanced_versions = dict(advanced.get("versions") or {})
    ensemble_versions = dict(ensemble.get("versions") or {}) if ensemble else {}
    stacking_versions = dict(stacking.get("versions") or {}) if stacking else {}
    compared_versions = [classical_versions, advanced_versions]
    if ensemble is not None:
        compared_versions.append(ensemble_versions)
    if stacking is not None:
        compared_versions.append(stacking_versions)

    checks = protocol_checks(classical, advanced, *extra)
    models = collect_models([classical, advanced, *extra])
    return {
        "comparison_status": COMPARISON_STATUS,
        "decision_document": DECISION_DOCUMENT,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "src/compare_models.py",
        "source_files": {
            "classical": _display_path(classical_path),
            "advanced": _display_path(advanced_path),
            "ensemble": _display_path(ensemble_path) if ensemble_path is not None else None,
            "stacking": _display_path(stacking_path) if stacking_path is not None else None,
        },
        "protocol": {
            "data_path": "data/raw/startup_data.csv",
            "features": list((advanced.get("protocol") or {}).get("features") or []),
            "excluded": ["founding_month"],
            "scoring": "f1_macro",
            "cv_folds": 5,
            "random_state": 42,
        },
        "dataset": {
            key: value
            for key, value in {
                **EXPECTED_DATASET,
                "positive_share_train": (classical.get("dataset") or {}).get(
                    "positive_share_train"
                ),
            }.items()
        },
        "protocol_checks": checks,
        "protocol_ok": all(check["ok"] for check in checks),
        "versions": {
            "classical": classical_versions,
            "advanced": advanced_versions,
            "ensemble": ensemble_versions,
            "stacking": stacking_versions,
            "versions_comparable": bool(
                all(compared_versions)
                and all(
                    versions.get(key) == classical_versions.get(key)
                    for versions in compared_versions
                    for key in ("scikit-learn", "joblib", "pandas", "numpy", "python")
                )
            ),
        },
        "models": models,
        "selection": rank_models(models),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    """Formate un nombre pour le Markdown (virgule decimale, tiret si absent)."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(value)


def _versions_row(versions: Mapping[str, Any], key: str) -> str:
    return str(versions.get(key, "—"))


def format_markdown(comparison: Mapping[str, Any]) -> str:
    """Rend la comparaison en Markdown pret a coller dans le rapport."""
    lines: list[str] = []
    add = lines.append

    n_models = len(comparison["models"])
    add(f"# Comparaison des {n_models} modeles — protocole commun")
    add("")
    add(
        "> **Classement selon le critere unique du protocole : F1 macro en "
        "validation croisee (5 folds, train seulement).** Le score de test ne "
        "sert pas a choisir. Decision finale et justification : "
        f"`{comparison.get('decision_document', DECISION_DOCUMENT)}`."
    )
    add("")
    add(f"> Genere par `src/compare_models.py` le {comparison['generated_at']}.")
    add("")

    add("## 1. Protocole")
    add("")
    add("| Element | Valeur |")
    add("|---|---|")
    proto = comparison["protocol"]
    add(f"| CSV | `{proto['data_path']}` |")
    add(f"| Variables | {', '.join(proto['features'])} |")
    add(f"| Exclues | {', '.join(proto['excluded'])} |")
    add(f"| Critere CV | `{proto['scoring']}` |")
    add(f"| Folds | {proto['cv_folds']} |")
    add(f"| Graine | {proto['random_state']} |")
    add("")

    dataset = comparison["dataset"]
    add("| Effectif | Valeur |")
    add("|---|---|")
    add(f"| Lignes brutes | {dataset.get('raw_rows')} |")
    add(f"| Lignes retenues | {dataset.get('kept_rows')} |")
    add(f"| Train / test | {dataset.get('train_rows')} / {dataset.get('test_rows')} |")
    if dataset.get("positive_share_train") is not None:
        add(f"| Part classe 1 (train) | {_fmt(dataset['positive_share_train'])} |")
    add("")

    checks = comparison["protocol_checks"]
    if not all(check["ok"] for check in checks):
        add("### Controles de coherence")
        add("")
        add("| Controle | Attendu | Valeurs | Statut |")
        add("|---|---|---|---|")
        for check in checks:
            status = "OK" if check["ok"] else "ECART"
            values = ", ".join(str(value) for value in check["values"])
            add(f"| {check['name']} | {check['expected']} | {values} | {status} |")
        add("")

    add("## 2. Performances")
    add("")
    add(
        "| Modele | Famille | F1 macro CV | F1 macro test | ROC-AUC | Accuracy | "
        "Accuracy equilibree | Precision macro | Rappel macro |"
    )
    add("|---|---|---|---|---|---|---|---|---|")
    for key, model in comparison["models"].items():
        test = model["test"]
        add(
            f"| {model['display_name']} | {model['group']} | "
            f"{_fmt(model['cv_f1_macro'])} | {_fmt(test.get('f1_macro'))} | "
            f"{_fmt(test.get('roc_auc'))} | {_fmt(test.get('accuracy'))} | "
            f"{_fmt(test.get('balanced_accuracy'))} | "
            f"{_fmt(test.get('precision_macro'))} | "
            f"{_fmt(test.get('recall_macro'))} |"
        )
    add("")

    add("### Metriques de la classe 0 (fermeture)")
    add("")
    add("| Modele | Precision | Rappel | F1 |")
    add("|---|---|---|---|")
    for model in comparison["models"].values():
        test = model["test"]
        add(
            f"| {model['display_name']} | {_fmt(test.get('precision_fermeture'))} | "
            f"{_fmt(test.get('recall_fermeture'))} | {_fmt(test.get('f1_fermeture'))} |"
        )
    add("")

    add("### Matrices de confusion (lignes = reel, colonnes = predit)")
    add("")
    add("| Modele | 0 / 0 | 0 / 1 | 1 / 0 | 1 / 1 |")
    add("|---|---|---|---|---|")
    for model in comparison["models"].values():
        matrix = model.get("confusion_matrix") or [[None] * 2] * 2
        flat = [matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]]
        add(f"| {model['display_name']} | " + " | ".join(_fmt(v, 0) for v in flat) + " |")
    add("")

    add("## 3. Versions")
    add("")
    sources = [("Classiques", "classical"), ("Avances", "advanced")]
    files = comparison.get("source_files", {})
    sources += [(title, key) for title, key in (("Ensemblistes", "ensemble"), ("Stacking", "stacking")) if files.get(key)]
    add("| Bibliotheque | " + " | ".join(title for title, _ in sources) + " |")
    add("|---|" + "---|" * len(sources))
    libraries = ["python", "numpy", "pandas", "scikit-learn", "joblib"]
    libraries += [name for name, key in (("xgboost", "ensemble"), ("lightgbm", "stacking")) if files.get(key)]
    for library in libraries:
        cells = [_versions_row(comparison["versions"].get(key) or {}, library) for _, key in sources]
        add(f"| {library} | " + " | ".join(cells) + " |")
    add("")
    if not comparison["versions"]["versions_comparable"]:
        add(
            "> ⚠️ Les sources n'ont pas ete produites avec les memes versions "
            "de bibliotheques (ou certaines versions ne sont pas enregistrees). "
            "Pour une comparaison stricte, rejouer les deux modules dans le meme "
            "environnement avant la decision finale."
        )
        add("")

    add("## 4. Classement (critere unique : F1 macro CV)")
    add("")
    selection = comparison.get("selection") or {}
    ranking = selection.get("ranking") or []
    if ranking:
        add("| Rang | Modele | F1 macro CV | Ecart-type CV |")
        add("|---|---|---|---|")
        for rank, key in enumerate(ranking, start=1):
            model = comparison["models"][key]
            add(
                f"| {rank} | {model['display_name']} | "
                f"{_fmt(model['cv_f1_macro'])} | {_fmt(model.get('cv_f1_std'))} |"
            )
        add("")
        best = comparison["models"][selection["best"]]
        add(
            f"Meilleur modele selon le critere : **{best['display_name']}** "
            f"(F1 macro CV {_fmt(selection['best_cv_f1_macro'])}, ecart avec le "
            f"deuxieme {_fmt(selection.get('gap_to_second'))})."
        )
        add("")
    add(
        "Les ecarts entre les meilleurs modeles sont faibles (de l'ordre de "
        "l'ecart-type entre folds) : le classement est un critere de decision "
        "fixe a l'avance, pas une preuve de superiorite significative."
    )
    add("")
    add("Regeneration :")
    add("")
    add("```bash")
    add("python src/compare_models.py")
    add("```")
    add("")
    return "\n".join(lines)


def write_reports(
    comparison: Mapping[str, Any],
    json_path: str | Path = DEFAULT_JSON_OUTPUT,
    md_path: str | Path = DEFAULT_MD_OUTPUT,
) -> tuple[Path, Path]:
    """Ecrit le JSON et le Markdown, puis retourne les deux chemins."""
    json_path = Path(json_path)
    md_path = Path(md_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(format_markdown(comparison), encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entree en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--classical",
        default=str(DEFAULT_CLASSICAL),
        help="JSON des modeles classiques (CS23)",
    )
    parser.add_argument(
        "--advanced",
        default=str(DEFAULT_ADVANCED),
        help="JSON des modeles avances",
    )
    parser.add_argument(
        "--ensemble",
        default=str(DEFAULT_ENSEMBLE),
        help="JSON des modeles ensemblistes (facultatif ; ignore s'il est absent)",
    )
    parser.add_argument(
        "--stacking",
        default=str(DEFAULT_STACKING),
        help="JSON du Stacking, de LightGBM et d'ElasticNet (facultatif ; ignore s'il est absent)",
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="comparer uniquement les six modeles imposes",
    )
    parser.add_argument(
        "--json", default=str(DEFAULT_JSON_OUTPUT), help="sortie JSON"
    )
    parser.add_argument("--md", default=str(DEFAULT_MD_OUTPUT), help="sortie Markdown")
    args = parser.parse_args(list(argv) if argv is not None else None)

    ensemble = None
    if not args.no_ensemble and Path(args.ensemble).is_file():
        ensemble = args.ensemble
    stacking = None
    if not args.no_ensemble and Path(args.stacking).is_file():
        stacking = args.stacking
    comparison = build_comparison(args.classical, args.advanced, ensemble, stacking)
    json_path, md_path = write_reports(comparison, args.json, args.md)

    models = comparison["models"]
    print(f"Modeles compares : {len(models)}")
    for key, model in models.items():
        print(
            f"  {model['display_name']:<22} "
            f"F1 macro test={_fmt(model['test'].get('f1_macro'))}"
        )
    print(f"Protocole coherent : {'oui' if comparison['protocol_ok'] else 'NON'}")
    print(f"Versions comparables : {'oui' if comparison['versions']['versions_comparable'] else 'NON'}")
    print(f"JSON : {json_path}")
    print(f"Markdown : {md_path}")
    best = comparison["selection"].get("best")
    if best:
        print(f"Meilleur selon F1 macro CV : {models[best]['display_name']}")
    print(f"Decision finale : {DECISION_DOCUMENT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
