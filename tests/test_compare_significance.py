"""Tests des outils de comparaison statistique des modèles (sans réentraînement)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import compare_significance as cs  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_corrected_ttest_inflates_the_variance() -> None:
    a = np.array([0.71, 0.70, 0.72, 0.69, 0.70])
    b = np.array([0.70, 0.69, 0.70, 0.69, 0.69])
    result = cs.corrected_resampled_ttest(a, b, n_train=8000, n_test=2000)
    diff = a - b
    expected_t = diff.mean() / np.sqrt((1 / 5 + 2000 / 8000) * diff.var(ddof=1))
    assert result["t"] == pytest.approx(expected_t)
    assert result["p"] == pytest.approx(2 * stats.t.sf(abs(expected_t), 4))
    naive = stats.ttest_rel(a, b)
    assert result["p"] > naive.pvalue  # la correction rend le test plus prudent


def test_corrected_ttest_edge_cases() -> None:
    assert cs.corrected_resampled_ttest([0.7, 0.7], [0.7, 0.7], 10, 5)["p"] == 1.0
    with pytest.raises(ValueError):
        cs.corrected_resampled_ttest([0.7], [0.6], 10, 5)


def test_mcnemar_counts_disagreements() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    a = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    b = np.array([0, 0, 1, 0, 1, 0, 1, 0])
    result = cs.mcnemar_exact(y, a, b)
    # A seul juste : lignes 0, 1, 4 ; B seul juste : lignes 6, 7.
    assert (result["a_only"], result["b_only"]) == (3, 2)
    assert result["p"] == pytest.approx(stats.binomtest(2, 5, 0.5).pvalue)
    assert cs.mcnemar_exact(y, a, a)["p"] == 1.0


def test_bootstrap_interval_contains_the_point_estimate() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    scores = np.clip(y * 0.3 + rng.uniform(0, 0.7, 400), 0, 1)
    predictions = (scores >= 0.5).astype(int)
    ci = cs.bootstrap_ci(y, scores, predictions, n=300)
    from sklearn.metrics import f1_score, roc_auc_score

    assert ci["f1_macro"][0] <= f1_score(y, predictions, average="macro") <= ci["f1_macro"][1]
    assert ci["roc_auc"][0] <= roc_auc_score(y, scores) <= ci["roc_auc"][1]


def test_top_models_follow_the_ranking_and_skip_non_exportable() -> None:
    comparison = {"selection": {"ranking": ["stacking", "knn", "lightgbm", "svm"]}}
    assert cs.top_models(comparison, top_n=3) == ["stacking", "lightgbm", "svm"]


def test_versioned_significance_report_is_consistent() -> None:
    path = REPORTS / "significance.json"
    if not path.is_file():
        pytest.skip("rapport de significativité absent")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["final"] == "stacking"
    for key, entry in payload["models"].items():
        assert len(entry["fold_f1_macro"]) == 5
        low, high = entry["bootstrap_95"]["f1_macro"]
        assert low <= entry["test_f1_macro"] <= high
        if key != payload["final"]:
            assert 0 <= entry["vs_final_ttest"]["p"] <= 1
    assert len(payload["learning_curve"]["valid_mean"]) == len(cs.LEARNING_SIZES)
