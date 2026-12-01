"""Tests du Stacking (RF + LightGBM + ElasticNet) sur données synthétiques."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

pytest.importorskip("lightgbm")

import features  # noqa: E402
import targets  # noqa: E402
import train_stacking as ts  # noqa: E402
from conftest import make_raw_frame  # noqa: E402


@pytest.fixture
def prepared():
    raw = make_raw_frame(n_rows=500, seed=8)
    return targets.prepare_target(features.build_features(raw, max_year=ts.MAX_YEAR))


def test_stacking_structure_uses_the_three_requested_models() -> None:
    model = ts.build_stacking()
    assert [name for name, _ in model.estimators] == ["random_forest", "lightgbm", "elasticnet"]
    assert model.stack_method == "predict_proba"
    assert model.cv.n_splits == 5
    elastic = model.estimators[2][1].named_steps["model"]
    assert elastic.penalty == "elasticnet" and elastic.solver == "saga"


def test_run_tunes_on_train_and_reports_every_model(prepared, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ts, "LIGHTGBM_PARAM_GRID", {"model__n_estimators": [20]})
    monkeypatch.setattr(ts, "ELASTICNET_PARAM_GRID", {"model__C": [1.0]})
    results = ts.run(prepared, rf_params={"n_estimators": 10}, log=lambda _: None)

    assert set(results["models"]) == {"lightgbm", "logreg_elasticnet", "stacking"}
    stacking = results["models"]["stacking"]
    assert 0 <= stacking["cv_score"] <= 1
    assert set(stacking["meta_coefficients"]) == {"random_forest", "lightgbm", "elasticnet"}
    assert stacking["n_train"] + stacking["n_test"] == len(prepared)

    payload = ts.build_payload(results, prepared, raw_rows=600)
    path = ts.export_results(payload, tmp_path / "stacking.json", tmp_path / "stacking.md")
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["protocol"]["scoring"] == "f1_macro"
    assert reloaded["protocol"]["test_used_once"] is True
    assert "lightgbm" in reloaded["versions"]
    assert "Stacking" in (tmp_path / "stacking.md").read_text(encoding="utf-8")


def test_recorded_rf_params_fall_back_to_defaults(tmp_path) -> None:
    assert ts.recorded_rf_params(tmp_path / "absent.json") == ts.DEFAULT_RF_PARAMS


def test_builders_allow_overriding_protocol_defaults() -> None:
    """Relecture RSD16 : un best_params peut surcharger graines et parallelisme."""
    lightgbm = ts.build_lightgbm(random_state=7, n_jobs=2)
    forest = ts.build_random_forest(class_weight=None, n_jobs=2, n_estimators=10)

    assert lightgbm.named_steps["model"].random_state == 7
    assert lightgbm.named_steps["model"].n_jobs == 2
    assert forest.named_steps["model"].class_weight is None
    assert forest.named_steps["model"].n_jobs == 2
    assert forest.named_steps["model"].n_estimators == 10
