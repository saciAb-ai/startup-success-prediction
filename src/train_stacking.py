"""Méta-modèle Stacking : Random Forest + LightGBM + régression logistique ElasticNet.

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales (mini-projet Data Mining).

Rôle de ce module
-----------------
Répondre à la recommandation « Méta-modèle Stacking » de l'évaluation : combiner
trois modèles de familles différentes, puis laisser une régression logistique
(le méta-modèle) apprendre comment pondérer leurs probabilités.

Protocole (identique aux autres scripts)
----------------------------------------
- mêmes données (``data/raw/startup_data.csv``), mêmes 6 variables, même
  découpage 80/20 stratifié (graine 42) ;
- chaque modèle de base contient son propre prétraitement
  (``preprocessing.build_pipeline``) : imputation et encodage sont appris dans
  chaque fold, jamais sur le test ;
- LightGBM et la régression logistique ElasticNet sont réglés par
  ``GridSearchCV`` (5 folds, ``f1_macro``) sur le train seulement ; le Random
  Forest reprend les hyperparamètres déjà choisis par ``train_advanced.py`` ;
- le ``StackingClassifier`` construit ses prédictions de niveau 1 par une
  validation croisée interne (5 folds) : le méta-modèle n'apprend jamais sur des
  prédictions faites sur les lignes vues par les modèles de base ;
- le score de sélection du Stacking est un F1 macro en validation croisée
  externe (5 folds, graine 42), comme pour les autres modèles ; le test n'est
  utilisé qu'une fois, à la fin.

Usage
-----
::

    python src/train_stacking.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, StackingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score  # noqa: E402

import preprocessing  # noqa: E402
import splitting  # noqa: E402
import train_ensemble as te  # noqa: E402
from evaluation import evaluate_classifier  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "startup_data.csv"
ADVANCED_RESULTS_PATH = PROJECT_ROOT / "reports" / "advanced_models_results.json"
RESULTS_PATH = PROJECT_ROOT / "reports" / "stacking_results.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "stacking_report.md"

RANDOM_STATE = 42
CV_FOLDS = 5
CV_SCORING = "f1_macro"
MAX_YEAR = 2026

LIGHTGBM_PARAM_GRID = {
    "model__n_estimators": [200, 400],
    "model__learning_rate": [0.03, 0.1],
    "model__num_leaves": [15, 31],
    "model__min_child_samples": [20, 50],
}
ELASTICNET_PARAM_GRID = {
    "model__C": [0.1, 1.0],
    "model__l1_ratio": [0.2, 0.5, 0.8],
}
DEFAULT_RF_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2}

MODEL_NAMES = {
    "lightgbm": "LightGBM",
    "logreg_elasticnet": "Régression logistique ElasticNet",
    "stacking": "Stacking (RF + LightGBM + ElasticNet)",
}


def cv_splitter(seed: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


# ---------------------------------------------------------------- modèles
def build_lightgbm(**params: Any):
    """Pipeline commun + LightGBM (arbres : pas de standardisation)."""
    from lightgbm import LGBMClassifier

    # Les valeurs du protocole sont des defauts surchargeables, pas des
    # arguments dupliques : un best_params contenant random_state/n_jobs
    # ne doit pas lever TypeError.
    settings = {"random_state": RANDOM_STATE, "n_jobs": 1, "verbose": -1}
    settings.update(params)
    model = LGBMClassifier(**settings)
    return preprocessing.build_pipeline(model, scale=False)


def build_elasticnet(**params: Any):
    """Pipeline commun + régression logistique pénalisée ElasticNet (standardisée)."""
    defaults = {"C": 1.0, "l1_ratio": 0.5}
    defaults.update(params)
    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        max_iter=3000,
        random_state=RANDOM_STATE,
        **defaults,
    )
    return preprocessing.build_pipeline(model, scale=True)


def build_random_forest(**params: Any):
    """Pipeline commun + Random Forest (hyperparamètres de train_advanced.py)."""
    settings = {
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
        "class_weight": "balanced",
        **DEFAULT_RF_PARAMS,
    }
    settings.update(params)
    model = RandomForestClassifier(**settings)
    return preprocessing.build_pipeline(model, scale=False)


def _strip(params: Mapping[str, Any]) -> dict[str, Any]:
    return {key.replace("model__", ""): value for key, value in params.items()}


def build_stacking(
    rf_params: Mapping[str, Any] | None = None,
    lightgbm_params: Mapping[str, Any] | None = None,
    elasticnet_params: Mapping[str, Any] | None = None,
    n_jobs: int = 1,
) -> StackingClassifier:
    """Stacking des trois pipelines ; méta-modèle : régression logistique.

    ``stack_method="predict_proba"`` : le méta-modèle reçoit la probabilité de
    succès donnée par chaque modèle de base, calculée par validation croisée
    interne (``cv`` = 5 folds stratifiés).
    """
    return StackingClassifier(
        estimators=[
            ("random_forest", build_random_forest(**_strip(rf_params or {}))),
            ("lightgbm", build_lightgbm(**_strip(lightgbm_params or {}))),
            ("elasticnet", build_elasticnet(**_strip(elasticnet_params or {}))),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=cv_splitter(),
        stack_method="predict_proba",
        n_jobs=n_jobs,
    )


def recorded_rf_params(path: Path = ADVANCED_RESULTS_PATH) -> dict[str, Any]:
    """Hyperparamètres du Random Forest choisis par train_advanced.py."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return _strip(payload["models"]["random_forest"]["best_params"])
    except (OSError, KeyError, ValueError):
        return dict(DEFAULT_RF_PARAMS)


# ------------------------------------------------------------ expérience
def _evaluate(model, X_train, y_train, X_test, y_test) -> dict[str, Any]:
    metrics = evaluate_classifier(model, X_test, y_test)
    return {
        "train_score": float(balanced_accuracy_score(y_train, model.predict(X_train))),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test": metrics,
    }


def tune(builder, grid, X_train, y_train) -> GridSearchCV:
    search = GridSearchCV(builder(), grid, scoring=CV_SCORING, cv=cv_splitter(), n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    return search


def run(data, rf_params: Mapping[str, Any] | None = None, log=print) -> dict[str, Any]:
    """Règle LightGBM et ElasticNet, évalue le Stacking, puis le test (une fois)."""
    X_train, X_test, y_train, y_test = splitting.split_dataset(data, random_state=RANDOM_STATE)
    te._check_protocol(X_train)
    te._check_protocol(X_test)
    rf_params = dict(rf_params if rf_params is not None else recorded_rf_params())
    models: dict[str, Any] = {}

    tuned = {}
    for key, builder, grid in (
        ("lightgbm", build_lightgbm, LIGHTGBM_PARAM_GRID),
        ("logreg_elasticnet", build_elasticnet, ELASTICNET_PARAM_GRID),
    ):
        started = time.perf_counter()
        search = tune(builder, grid, X_train, y_train)
        best = int(search.best_index_)
        tuned[key] = _strip(search.best_params_)
        models[key] = {
            "best_params": tuned[key],
            "cv_score": float(search.best_score_),
            "cv_std": float(search.cv_results_["std_test_score"][best]),
            "n_configurations": int(len(search.cv_results_["params"])),
            "tune_seconds": float(time.perf_counter() - started),
            **_evaluate(search.best_estimator_, X_train, y_train, X_test, y_test),
        }
        log(f"[{key}] CV f1_macro={search.best_score_:.4f} params={tuned[key]}")

    started = time.perf_counter()
    stacking = build_stacking(rf_params, tuned["lightgbm"], tuned["logreg_elasticnet"])
    scores = cross_val_score(stacking, X_train, y_train, cv=cv_splitter(), scoring=CV_SCORING, n_jobs=-1)
    stacking.fit(X_train, y_train)
    meta = stacking.final_estimator_
    models["stacking"] = {
        "best_params": {
            "random_forest": rf_params,
            "lightgbm": tuned["lightgbm"],
            "logreg_elasticnet": tuned["logreg_elasticnet"],
        },
        "cv_score": float(scores.mean()),
        "cv_std": float(scores.std()),
        "meta_coefficients": {
            name: float(coef)
            for name, coef in zip(("random_forest", "lightgbm", "elasticnet"), np.ravel(meta.coef_))
        },
        "tune_seconds": float(time.perf_counter() - started),
        **_evaluate(stacking, X_train, y_train, X_test, y_test),
    }
    log(f"[stacking] CV f1_macro={scores.mean():.4f} +/- {scores.std():.4f}")
    return {"models": models, "n_train": int(len(X_train)), "positive_share_train": float(y_train.mean())}


def library_versions() -> dict[str, str]:
    import joblib
    import lightgbm
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "lightgbm": lightgbm.__version__,
    }


def build_payload(results: Mapping[str, Any], data, raw_rows: int) -> dict[str, Any]:
    reference = results["models"]["stacking"]
    return {
        "generated_by": "RSD17",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "data_path": "data/raw/startup_data.csv",
            "features": list(splitting.INITIAL_FEATURES),
            "excluded": ["founding_month"],
            "scoring": CV_SCORING,
            "cv_folds": CV_FOLDS,
            "test_size": 0.20,
            "random_state": RANDOM_STATE,
            "max_year": MAX_YEAR,
            "stacking": {
                "base_models": ["random_forest", "lightgbm", "logreg_elasticnet"],
                "meta_model": "LogisticRegression",
                "stack_method": "predict_proba",
                "inner_cv_folds": CV_FOLDS,
            },
            "tuning_on_train_only": True,
            "test_used_once": True,
        },
        "dataset": {
            "raw_rows": int(raw_rows),
            "kept_rows": int(len(data)),
            "train_rows": int(reference["n_train"]),
            "test_rows": int(reference["n_test"]),
            "positive_share_train": results["positive_share_train"],
        },
        "versions": library_versions(),
        "models": results["models"],
    }


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def format_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Resultats - Stacking (Random Forest + LightGBM + regression logistique ElasticNet)",
        "",
        "## Protocole",
        "",
        "- Memes donnees, memes 6 variables, meme decoupage 80/20 (graine 42) que les autres modeles.",
        "- LightGBM et ElasticNet : `GridSearchCV` 5 folds, critere `f1_macro`, train seulement.",
        "- Random Forest : hyperparametres de `train_advanced.py`.",
        "- Stacking : predictions de niveau 1 par CV interne (5 folds), meta-modele regression logistique ;",
        "  score de selection = F1 macro en CV externe (5 folds, graine 42). Test utilise une seule fois.",
        "",
        "## Resultats",
        "",
        "| Modele | F1 macro (CV) | F1 macro (test) | Bal. acc. (test) | ROC-AUC (test) | Bal. acc. (train) |",
        "|---|---|---|---|---|---|",
    ]
    for key, entry in payload["models"].items():
        test = entry["test"]
        lines.append(
            f"| {MODEL_NAMES[key]} | {_fmt(entry['cv_score'])} +/- {_fmt(entry['cv_std'])} | "
            f"{_fmt(test['f1_macro'])} | {_fmt(test['balanced_accuracy'])} | {_fmt(test['roc_auc'])} | "
            f"{_fmt(entry['train_score'])} |"
        )
    lines += ["", "## Hyperparametres retenus", ""]
    for key, entry in payload["models"].items():
        lines.append(f"- {MODEL_NAMES[key]} : `{json.dumps(entry['best_params'], ensure_ascii=False)}`")
    coefs = payload["models"]["stacking"].get("meta_coefficients", {})
    if coefs:
        lines += [
            "",
            "## Poids du meta-modele",
            "",
            "Coefficients de la regression logistique de niveau 2 (sur la probabilite de succes de chaque modele) :",
            "",
        ]
        lines += [f"- {name} : {value:.3f}" for name, value in coefs.items()]
    lines += ["", "## Versions", ""]
    lines += [f"- {name} : {value}" for name, value in payload["versions"].items()]
    lines.append("")
    return "\n".join(lines)


def export_results(payload, path: Path = RESULTS_PATH, markdown_path: Path = MARKDOWN_PATH) -> Path:
    path, markdown_path = Path(path), Path(markdown_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    markdown_path.write_text(format_markdown(payload), encoding="utf-8")
    return path


def main() -> int:
    if not DATASET_PATH.is_file():
        print(f"Dataset introuvable : {DATASET_PATH}")
        return 1
    import data_loader

    raw_rows = len(data_loader.load_raw(DATASET_PATH))
    data = te.load_prepared_data(DATASET_PATH)
    print(f"Lignes retenues : {len(data)}", flush=True)
    results = run(data, log=lambda message: print(message, flush=True))
    path = export_results(build_payload(results, data, raw_rows))
    print(f"Rapport JSON : {path}")
    print(f"Rapport Markdown : {MARKDOWN_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
