"""Tests des modeles classiques et ensemblistes de CS23 (sans donnees Kaggle).

Les donnees viennent de ``tests/conftest.py`` (faux CSV synthetique). Les
grilles d'hyperparametres sont remplacees par des grilles minuscules pour que
les tests restent rapides : on verifie le protocole (split, variables, CV sur le
train seulement, format des resultats), pas la qualite des modeles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import features  # noqa: E402
import splitting  # noqa: E402
import targets  # noqa: E402
import train_classical as tc  # noqa: E402
import train_ensemble as te  # noqa: E402
from conftest import make_raw_frame  # noqa: E402


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """Jeu labellise synthetique, et CSV brut correspondant pour les rapports."""
    raw = make_raw_frame(n_rows=600, seed=3)
    csv = tmp_path / "startup_data.csv"
    raw.to_csv(csv, index=False)
    monkeypatch.setattr(tc, "DATASET_PATH", csv)
    monkeypatch.setattr(te, "DATASET_PATH", csv)
    return targets.prepare_target(features.build_features(raw, max_year=tc.MAX_YEAR))


@pytest.fixture
def tiny_grids(monkeypatch):
    monkeypatch.setattr(tc, "KNN_PARAM_GRID", {"model__n_neighbors": [5, 11]})
    monkeypatch.setattr(tc, "DECISION_TREE_PARAM_GRID", {"model__max_depth": [3, 5]})
    monkeypatch.setattr(tc, "NAIVE_BAYES_PARAM_GRID", {"model__var_smoothing": [1e-9]})
    monkeypatch.setattr(
        te, "XGBOOST_PARAM_GRID", {"model__n_estimators": [10], "model__max_depth": [2]}
    )
    monkeypatch.setattr(te, "ADABOOST_PARAM_GRID", {"model__n_estimators": [5]})


def test_cv_protocol_is_shared_by_both_modules() -> None:
    for module in (tc, te):
        splitter = module._cv_splitter()
        assert splitter.n_splits == 5
        assert splitter.random_state == 42
        assert splitter.shuffle is True
        assert module.CV_SCORING == "f1_macro"
        assert module.MAX_YEAR == 2026


@pytest.mark.parametrize("module", [tc, te])
def test_check_protocol_rejects_other_columns(module, prepared) -> None:
    X_train, _, _, _ = splitting.split_dataset(prepared, random_state=42)
    module._check_protocol(X_train)
    with pytest.raises(ValueError):
        module._check_protocol(X_train.assign(funding_total_usd=1.0))
    with pytest.raises(ValueError):
        module._check_protocol(X_train.drop(columns=["city"]))


def test_zero_r_predicts_the_train_majority(prepared) -> None:
    results = tc.run_zero_r(prepared)

    assert results["predicted_classes"] == [results["majority_train"]]
    assert results["n_train"] + results["n_test"] == len(prepared)
    assert results["metrics"]["roc_auc"] == pytest.approx(0.5)


def test_classical_models_tune_on_train_and_export_json(prepared, tiny_grids, tmp_path) -> None:
    results = {
        "zero_r": tc.run_zero_r(prepared),
        "knn": tc.run_knn(prepared),
        "decision_tree": tc.run_decision_tree(prepared),
        "naive_bayes": tc.run_naive_bayes(prepared),
    }
    n_train = results["zero_r"]["n_train"]
    for name in ("knn", "decision_tree", "naive_bayes"):
        entry = results[name]
        assert entry["n_train"] == n_train
        assert 0.0 <= entry["cv_score"] <= 1.0
        assert not any(key.startswith("model__") for key in entry["best_params"])
        assert set(entry["metrics"]) >= {"f1_macro", "roc_auc", "confusion_matrix"}

    path = tc.export_results_json(results, prepared, tmp_path / "classical.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert list(payload["models"]) == ["zero_r", "knn", "decision_tree", "naive_bayes"]
    assert payload["protocol"]["scoring"] == "f1_macro"
    assert payload["protocol"]["features"] == list(splitting.INITIAL_FEATURES)
    assert payload["dataset"]["kept_rows"] == len(prepared)
    assert payload["generated_by"] == "CS23"
    assert "scikit-learn" in payload["versions"]


def test_ensemble_models_report_json_and_markdown(prepared, tiny_grids, tmp_path) -> None:
    pytest.importorskip("xgboost")
    models = {"xgboost": te.run_xgboost(prepared), "adaboost": te.run_adaboost(prepared)}

    payload = te.build_payload(models, prepared)
    json_path = te.export_results(payload, tmp_path / "ens.json", tmp_path / "ens.md")

    reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(reloaded["models"]) == {"xgboost", "adaboost"}
    assert reloaded["protocol"]["tuning_on_train_only"] is True
    assert reloaded["comparison"]["best_ensemble_by_cv"] in {"xgboost", "adaboost"}
    assert reloaded["models"]["xgboost"]["best_params"] == {"max_depth": 2, "n_estimators": 10}
    markdown = (tmp_path / "ens.md").read_text(encoding="utf-8")
    assert "xgboost" in markdown and "adaboost" in markdown
