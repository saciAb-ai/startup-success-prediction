"""Expérience complémentaire : toutes les catégories de ``category_list`` améliorent-elles le score ?

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales (mini-projet Data Mining).

Le protocole n'utilise que la **première** catégorie (``primary_category``).
Or ``category_list`` en contient souvent plusieurs (« Software|Analytics|Mobile »),
toutes connues dès la création. Cette expérience mesure ce qu'apporte la liste
complète, codée en indicateurs 0/1 (une colonne par catégorie fréquente).

Garanties :

- mêmes données, même découpage 80/20 (graine 42), mêmes 5 plis de validation
  croisée, même critère (F1 macro) et même modèle (LightGBM, hyperparamètres de
  ``reports/stacking_results.json``) : seule l'entrée change ;
- le vocabulaire des catégories est appris **dans chaque pli, sur le train du
  pli** (``CategoryListEncoder`` dans le ``Pipeline``) : aucune fuite ;
- il s'agit d'une **analyse exploratoire** : le modèle final n'est pas modifié,
  car le protocole (6 variables) a été fixé avant les résultats.

Usage ::

    python src/experiment_categories.py
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import compare_significance as cs  # noqa: E402
import preprocessing  # noqa: E402
import splitting  # noqa: E402
import train_ensemble as te  # noqa: E402
import train_stacking as ts  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
RESULTS_PATH = PROJECT_ROOT / "reports" / "experiment_categories.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "experiment_categories.md"
RANDOM_STATE = 42
MIN_COUNT = 30


class CategoryListEncoder(BaseEstimator, TransformerMixin):
    """« a|b|c » → indicateurs 0/1 des catégories vues au moins ``min_count`` fois à l'entraînement."""

    def __init__(self, min_count: int = MIN_COUNT):
        self.min_count = min_count

    @staticmethod
    def _split(values) -> list[list[str]]:
        series = pd.Series(np.asarray(values).ravel(), dtype="object")
        return [
            sorted({part.strip() for part in str(value).split("|") if part.strip()}) if isinstance(value, str) else []
            for value in series
        ]

    def fit(self, X, y=None):
        counts = pd.Series([c for row in self._split(X) for c in row], dtype="object").value_counts()
        self.categories_ = sorted(counts[counts >= self.min_count].index)
        self.index_ = {name: i for i, name in enumerate(self.categories_)}
        return self

    def transform(self, X):
        rows, cols = [], []
        split = self._split(X)
        for i, categories in enumerate(split):
            for name in categories:
                j = self.index_.get(name)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        data = np.ones(len(rows), dtype=float)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(split), len(self.categories_)))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"cat_{name}" for name in self.categories_], dtype=object)


def build_pipeline(with_all_categories: bool, lightgbm_params: dict):
    """LightGBM du Stacking ; avec ou sans la liste complète des catégories."""
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, **lightgbm_params)
    if not with_all_categories:
        return preprocessing.build_pipeline(model, scale=False)
    features = list(splitting.INITIAL_FEATURES)
    columns = ColumnTransformer(
        [
            ("protocole", preprocessing.build_preprocessor(scale=False), features),
            ("categories", CategoryListEncoder(MIN_COUNT), "category_list"),
        ]
    )
    return Pipeline([("preprocessor", columns), ("model", model)])


def run(log=print) -> dict:
    warnings.filterwarnings("ignore")
    data = te.load_prepared_data()
    features = list(splitting.INITIAL_FEATURES)
    X_train, X_test, y_train, y_test = splitting.split_dataset(data, features=features + ["category_list"], random_state=RANDOM_STATE)
    params = json.loads(ts.RESULTS_PATH.read_text(encoding="utf-8"))["models"]["lightgbm"]["best_params"]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train))
    results = {}
    for name, with_all in (("protocole_6_variables", False), ("avec_toutes_les_categories", True)):
        pipeline = build_pipeline(with_all, params)
        columns = features + (["category_list"] if with_all else [])
        scores = []
        for fit_index, valid_index in folds:
            model = clone(pipeline).fit(X_train.iloc[fit_index][columns], y_train.iloc[fit_index])
            scores.append(float(f1_score(y_train.iloc[valid_index], model.predict(X_train.iloc[valid_index][columns]), average="macro")))
        fitted = clone(pipeline).fit(X_train[columns], y_train)
        prediction = fitted.predict(X_test[columns])
        entry = {
            "fold_f1_macro": scores,
            "cv_mean": float(np.mean(scores)),
            "test_f1_macro": float(f1_score(y_test, prediction, average="macro")),
            "test_roc_auc": float(roc_auc_score(y_test, fitted.predict_proba(X_test[columns])[:, 1])),
        }
        if with_all:
            entry["n_categories"] = int(len(fitted.named_steps["preprocessor"].named_transformers_["categories"].categories_))
        results[name] = entry
        log(f"[{name}] CV {entry['cv_mean']:.4f} test F1 {entry['test_f1_macro']:.4f} AUC {entry['test_roc_auc']:.4f}")
    n_valid = int(np.mean([len(v) for _, v in folds]))
    results["comparaison"] = cs.corrected_resampled_ttest(
        results["avec_toutes_les_categories"]["fold_f1_macro"], results["protocole_6_variables"]["fold_f1_macro"],
        len(X_train) - n_valid, n_valid,
    )
    results["parametres"] = {"modele": "LightGBM", "hyperparametres": params, "min_count": MIN_COUNT}
    results["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return results


def format_markdown(results: dict) -> str:
    base, extended, test = results["protocole_6_variables"], results["avec_toutes_les_categories"], results["comparaison"]
    fr = lambda v, d=4: f"{v:.{d}f}".replace(".", ",")  # noqa: E731
    return "\n".join([
        "# Experience complementaire : toute la liste des categories",
        "",
        "LightGBM (hyperparametres du Stacking), memes plis, meme critere ; seule l'entree change.",
        f"Categories retenues : celles vues au moins {MIN_COUNT} fois dans le train de chaque pli "
        f"({extended['n_categories']} sur le train complet).",
        "",
        "| Entree | F1 macro CV | F1 macro test | ROC-AUC test |",
        "|---|---|---|---|",
        f"| Protocole (6 variables) | {fr(base['cv_mean'])} | {fr(base['test_f1_macro'])} | {fr(base['test_roc_auc'])} |",
        f"| + toutes les categories | {fr(extended['cv_mean'])} | {fr(extended['test_f1_macro'])} | {fr(extended['test_roc_auc'])} |",
        "",
        f"Ecart en CV : {fr(test['mean_diff'])} (t-test corrige de Nadeau-Bengio : t = {fr(test['t'], 2)}, p = {fr(test['p'], 3)}).",
        "",
        "Analyse exploratoire : le modele final n'est pas modifie (protocole fixe avant les resultats).",
        "",
    ])


def main() -> int:
    results = run(log=lambda message: print(message, flush=True))
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(format_markdown(results), encoding="utf-8")
    print(f"JSON : {RESULTS_PATH}\nMarkdown : {MARKDOWN_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
