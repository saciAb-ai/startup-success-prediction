"""Le modèle final est-il significativement meilleur ? Incertitude, calibration, courbe d'apprentissage.

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales (mini-projet Data Mining).

Analyses complémentaires au tableau comparatif (``compare_models.py``), sur les
cinq meilleurs modèles, avec exactement le protocole commun (mêmes données,
mêmes 6 variables, découpage 80/20 graine 42, hyperparamètres déjà choisis par
validation croisée : rien n'est réglé ici) :

1. **Validation croisée appariée** (5 plis, graine 42) : F1 macro de chaque
   modèle sur les *mêmes* plis, puis **t-test corrigé de Nadeau et Bengio**
   (2003) contre le modèle final. Le t-test naïf sur des plis de validation
   croisée est trop optimiste, car les jeux d'entraînement se recouvrent ; la
   correction multiplie la variance par ``1/k + n_test/n_train``.
2. **Test de McNemar** sur le jeu de test : les deux modèles se trompent-ils sur
   les mêmes startups ? (test exact binomial sur les désaccords).
3. **Intervalles de confiance par bootstrap** (2 000 rééchantillonnages du jeu
   de test, percentiles 2,5 % et 97,5 %) pour le F1 macro et le ROC-AUC.
4. **Calibration** : score de Brier et courbe de fiabilité (10 classes de score).
5. **Courbe d'apprentissage** du modèle final : F1 macro en validation croisée
   pour 20 % à 100 % du train.

Le jeu de test est utilisé pour décrire l'incertitude, jamais pour choisir.

Usage ::

    python src/compare_significance.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, learning_curve  # noqa: E402

import export_final_model as efm  # noqa: E402
import train_advanced as ta  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
COMPARISON_PATH = PROJECT_ROOT / "reports" / "models_comparison.json"
RESULTS_PATH = PROJECT_ROOT / "reports" / "significance.json"
MARKDOWN_PATH = PROJECT_ROOT / "reports" / "significance.md"
RANDOM_STATE = 42
N_BOOTSTRAP = 2000
TOP_N = 5
LEARNING_SIZES = (0.2, 0.4, 0.6, 0.8, 1.0)


# ------------------------------------------------------------ statistiques
def corrected_resampled_ttest(scores_a, scores_b, n_train: int, n_test: int) -> dict[str, float]:
    """t-test de Nadeau-Bengio sur des scores de validation croisée appariés.

    t = moyenne(d) / sqrt((1/k + n_test/n_train) * var(d)), ddl = k - 1.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = diff.size
    if k < 2:
        raise ValueError("Il faut au moins deux plis.")
    variance = diff.var(ddof=1)
    mean = float(diff.mean())
    if variance == 0:
        return {"mean_diff": mean, "t": float("inf") if mean else 0.0, "p": 0.0 if mean else 1.0, "ddl": k - 1}
    t = mean / np.sqrt((1 / k + n_test / n_train) * variance)
    return {"mean_diff": mean, "t": float(t), "p": float(2 * stats.t.sf(abs(t), k - 1)), "ddl": k - 1}


def mcnemar_exact(y_true, pred_a, pred_b) -> dict[str, float]:
    """Test exact de McNemar : b = A juste et B faux, c = A faux et B juste."""
    y_true, pred_a, pred_b = (np.asarray(v) for v in (y_true, pred_a, pred_b))
    right_a, right_b = pred_a == y_true, pred_b == y_true
    b = int((right_a & ~right_b).sum())
    c = int((~right_a & right_b).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"a_only": b, "b_only": c, "p": p}


def bootstrap_ci(y_true, scores, predictions, n: int = N_BOOTSTRAP, seed: int = RANDOM_STATE) -> dict[str, list[float]]:
    """IC à 95 % (percentiles) du F1 macro et du ROC-AUC par rééchantillonnage du test."""
    y_true, scores, predictions = (np.asarray(v) for v in (y_true, scores, predictions))
    rng = np.random.default_rng(seed)
    f1s, aucs = [], []
    for _ in range(n):
        index = rng.integers(0, y_true.size, y_true.size)
        if np.unique(y_true[index]).size < 2:
            continue
        f1s.append(f1_score(y_true[index], predictions[index], average="macro"))
        aucs.append(roc_auc_score(y_true[index], scores[index]))
    return {
        "f1_macro": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "roc_auc": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
    }


def positive_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# ------------------------------------------------------------ expérience
def top_models(comparison: Mapping[str, Any], top_n: int = TOP_N) -> list[str]:
    ranking = comparison["selection"]["ranking"]
    return [key for key in ranking if key in efm.MODEL_NAMES][:top_n]


def _params(key: str) -> dict[str, Any]:
    recorded = efm.load_recorded_results(PROJECT_ROOT / efm.default_results_path(key))
    entry = recorded[key]
    return dict(entry.get("best_params", {}))


def run(log: Callable[[str], None] = print) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    keys = top_models(comparison)
    final = comparison["selection"]["best"]
    X_train, X_test, y_train, y_test, _ = ta.load_dataset(path=PROJECT_ROOT / "data" / "raw" / "startup_data.csv")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train))
    n_fold_test = int(np.mean([len(test) for _, test in folds]))
    n_fold_train = len(X_train) - n_fold_test

    results: dict[str, Any] = {"models": {}, "final": final}
    for key in keys:
        started = time.perf_counter()
        pipeline = efm.build_untrained_pipeline(key, _params(key))
        fold_scores = []
        for train_index, test_index in folds:
            model = clone(pipeline).fit(X_train.iloc[train_index], y_train.iloc[train_index])
            fold_scores.append(float(f1_score(y_train.iloc[test_index], model.predict(X_train.iloc[test_index]), average="macro")))
        fitted = clone(pipeline).fit(X_train, y_train)
        predictions = np.asarray(fitted.predict(X_test)).astype(int)
        scores = positive_scores(fitted, X_test)
        entry = {
            "display_name": comparison["models"][key]["display_name"],
            "fold_f1_macro": fold_scores,
            "cv_mean": float(np.mean(fold_scores)),
            "test_f1_macro": float(f1_score(y_test, predictions, average="macro")),
            "test_roc_auc": float(roc_auc_score(y_test, scores)),
            "bootstrap_95": bootstrap_ci(y_test, scores, predictions),
            "predictions": predictions.tolist(),
        }
        if hasattr(fitted, "predict_proba"):
            prob_true, prob_pred = calibration_curve(y_test, scores, n_bins=10, strategy="quantile")
            entry["brier"] = float(brier_score_loss(y_test, scores))
            entry["calibration"] = {"predicted": prob_pred.tolist(), "observed": prob_true.tolist()}
        results["models"][key] = entry
        log(f"[{key}] plis={np.round(fold_scores, 4).tolist()} test F1={entry['test_f1_macro']:.4f} "
            f"({time.perf_counter() - started:.0f} s)")

    reference = results["models"][final]
    for key, entry in results["models"].items():
        if key == final:
            continue
        entry["vs_final_ttest"] = corrected_resampled_ttest(reference["fold_f1_macro"], entry["fold_f1_macro"], n_fold_train, n_fold_test)
        entry["vs_final_mcnemar"] = mcnemar_exact(y_test, reference["predictions"], entry["predictions"])

    started = time.perf_counter()
    final_pipeline = efm.build_untrained_pipeline(final, _params(final))
    sizes, train_scores, valid_scores = learning_curve(
        final_pipeline, X_train, y_train, train_sizes=list(LEARNING_SIZES),
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), scoring="f1_macro", n_jobs=-1,
    )
    results["learning_curve"] = {
        "train_sizes": sizes.tolist(),
        "train_mean": train_scores.mean(axis=1).tolist(),
        "valid_mean": valid_scores.mean(axis=1).tolist(),
        "valid_std": valid_scores.std(axis=1).tolist(),
    }
    log(f"[courbe d'apprentissage] {np.round(valid_scores.mean(axis=1), 4).tolist()} ({time.perf_counter() - started:.0f} s)")
    for entry in results["models"].values():
        entry.pop("predictions")
    results["protocol"] = {
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42) sur le train, plis identiques pour tous les modeles",
        "ttest": "Nadeau et Bengio (2003), correction 1/k + n_test/n_train",
        "mcnemar": "exact (binomial) sur le jeu de test",
        "bootstrap": f"{N_BOOTSTRAP} reechantillonnages du test, percentiles 2,5 et 97,5",
        "fold_train_rows": n_fold_train,
        "fold_test_rows": n_fold_test,
    }
    results["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return results


def _fr(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def format_markdown(results: Mapping[str, Any]) -> str:
    final = results["final"]
    name = results["models"][final]["display_name"]
    lines = [
        "# Significativite des ecarts, incertitude et calibration",
        "",
        f"Modele final : **{name}**. Memes plis de validation croisee (5, graine 42) pour tous les modeles ;",
        "le test (2 626 lignes) sert a decrire l'incertitude, jamais a choisir.",
        "",
        "## Comparaison au modele final",
        "",
        "| Modele | F1 CV (memes plis) | F1 test [IC 95 % bootstrap] | ROC-AUC test [IC 95 %] | Ecart CV vs final | p (t-test corrige) | p (McNemar) | Brier |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, e in results["models"].items():
        ci_f1, ci_auc = e["bootstrap_95"]["f1_macro"], e["bootstrap_95"]["roc_auc"]
        diff = "—" if key == final else _fr(-e["vs_final_ttest"]["mean_diff"])
        p_t = "—" if key == final else _fr(e["vs_final_ttest"]["p"], 3)
        p_m = "—" if key == final else _fr(e["vs_final_mcnemar"]["p"], 3)
        brier = _fr(e["brier"]) if "brier" in e else "—"
        lines.append(
            f"| {e['display_name']} | {_fr(e['cv_mean'])} | {_fr(e['test_f1_macro'])} [{_fr(ci_f1[0])} ; {_fr(ci_f1[1])}] | "
            f"{_fr(e['test_roc_auc'])} [{_fr(ci_auc[0])} ; {_fr(ci_auc[1])}] | {diff} | {p_t} | {p_m} | {brier} |"
        )
    curve = results["learning_curve"]
    lines += [
        "",
        "Ecart CV vs final : F1 du modele moins F1 du modele final, en moyenne sur les memes plis.",
        "",
        "## Courbe d'apprentissage du modele final",
        "",
        "| Lignes d'entrainement | F1 train | F1 validation (moyenne +/- ecart-type) |",
        "|---|---|---|",
    ]
    for size, tr, va, sd in zip(curve["train_sizes"], curve["train_mean"], curve["valid_mean"], curve["valid_std"]):
        lines.append(f"| {size} | {_fr(tr)} | {_fr(va)} +/- {_fr(sd)} |")
    lines += ["", f"Genere par `src/compare_significance.py` le {results['generated_at']}.", ""]
    return "\n".join(lines)


def main() -> int:
    results = run(log=lambda message: print(message, flush=True))
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(format_markdown(results), encoding="utf-8")
    print(f"JSON : {RESULTS_PATH}\nMarkdown : {MARKDOWN_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
