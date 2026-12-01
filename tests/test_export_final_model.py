"""Tests de l'export du modele final (sans donnees Kaggle).

Les donnees synthetiques viennent de ``tests/conftest.py``. Les tests verifient
les metadonnees, l'ecriture du couple ``.joblib`` / ``.json`` et le rechargement
reel par l'API de l'application (``src/models.py``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import export_final_model as efm  # noqa: E402
import models  # noqa: E402
import train_advanced as ta  # noqa: E402
from conftest import make_training_data  # noqa: E402


DATASET = {
    "raw_rows": 10,
    "kept_rows": 8,
    "train_rows": 6,
    "test_rows": 2,
    "positive_share": 0.5,
}


def _fitted_forest():
    X, y = make_training_data(n_rows=300, seed=4)
    pipeline = ta.build_random_forest_pipeline(n_estimators=10)
    pipeline.fit(X, y)
    return pipeline


def _metadata(model_name: str = "random_forest") -> dict:
    return efm.build_metadata(
        model_name,
        {"model__n_estimators": 200},
        {"f1_macro": 0.7, "confusion_matrix": [[1, 2], [3, 4]]},
        DATASET,
        trained_by="test",
    )


def test_build_metadata_contains_the_contract_keys() -> None:
    metadata = _metadata()

    assert metadata["model_key"] == "random_forest"
    assert metadata["model_name"] == "Random Forest"
    assert metadata["export_status"] == efm.EXPORT_STATUS == "candidate_not_validated"
    assert "6 modeles" in metadata["validation_required"]
    assert metadata["features"] == list(ta.FEATURE_COLUMNS)
    assert metadata["best_params"] == {"n_estimators": 200}
    assert metadata["test_metrics"] == {"f1_macro": 0.7}
    assert metadata["sklearn_version"]
    assert metadata["trained_by"] == "test"
    assert metadata["dataset"]["train_rows"] == 6
    assert metadata["exported_at"]


def test_build_metadata_rejects_an_unknown_model() -> None:
    with pytest.raises(ValueError):
        efm.build_metadata("knn", {}, {}, DATASET)


def test_build_metadata_defaults_to_the_official_student_code() -> None:
    """Relecture RSD16 : pas de pseudonyme GitHub dans les métadonnées livrées."""
    metadata = efm.build_metadata("random_forest", {}, {}, DATASET)

    assert efm.DEFAULT_TRAINED_BY == "RSD16"
    assert metadata["trained_by"] == "RSD16"


def test_export_pipeline_writes_both_files_and_reloads(tmp_path: Path) -> None:
    output = tmp_path / "final_pipeline.joblib"
    written = efm.export_pipeline(_fitted_forest(), output, _metadata())

    assert written == output
    assert output.is_file()
    metadata_file = tmp_path / "final_pipeline.json"
    assert metadata_file.is_file()
    assert json.loads(metadata_file.read_text(encoding="utf-8"))["model_name"] == (
        "Random Forest"
    )

    loaded = models.load_model(output)
    assert loaded.name == "Random Forest"
    prediction = models.predict_profile(
        loaded,
        models.make_input_frame({"city": "Paris", "founding_year": 2015}),
    )
    assert prediction.predicted_class in (0, 1)
    assert prediction.score_kind == "probability"


def test_export_pipeline_keeps_the_svm_decision_contract(tmp_path: Path) -> None:
    X, y = make_training_data(n_rows=300, seed=5)
    pipeline = ta.build_svm_pipeline(kernel="linear")
    pipeline.fit(X, y)

    output = efm.export_pipeline(
        pipeline,
        tmp_path / "svm.joblib",
        _metadata("svm"),
    )
    loaded = models.load_model(output)
    prediction = models.predict_profile(
        loaded,
        models.make_input_frame({"city": "Paris", "founding_year": 2015}),
    )

    assert loaded.name == "SVM"
    assert prediction.score_kind == "decision"


def test_export_pipeline_rejects_an_untrained_pipeline(tmp_path: Path) -> None:
    with pytest.raises(models.ModelContractError):
        efm.export_pipeline(
            ta.build_random_forest_pipeline(),
            tmp_path / "untrained.joblib",
            {},
        )


def test_load_recorded_results_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        efm.load_recorded_results(tmp_path / "absent.json")


def test_load_recorded_results_reads_the_models_section(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps({"models": {"svm": {"best_params": {}, "test": {}}}}),
        encoding="utf-8",
    )

    assert set(efm.load_recorded_results(path)) == {"svm"}


def test_build_metadata_final_status_points_to_the_decision() -> None:
    metadata = efm.build_metadata(
        "xgboost", {"max_depth": 3}, {"f1_macro": 0.7}, DATASET, final=True
    )

    assert metadata["export_status"] == efm.FINAL_STATUS == "final_team_model"
    assert metadata["decision_document"] == "docs/final_model_decision.md"
    assert "validation_required" not in metadata
    assert metadata["model_name"] == "XGBoost"


def test_default_results_path_depends_on_the_model() -> None:
    assert efm.default_results_path("xgboost") == Path(efm.DEFAULT_ENSEMBLE_RESULTS)
    assert efm.default_results_path("adaboost") == Path(efm.DEFAULT_ENSEMBLE_RESULTS)
    assert efm.default_results_path("svm") == Path(ta.DEFAULT_RESULTS_PATH)


def test_final_status_is_reserved_to_the_team_decision() -> None:
    """Relecture RSD16 : --final ne doit pas promouvoir un simple candidat."""
    assert efm.FINAL_MODEL_KEY == "stacking"
    with pytest.raises(ValueError, match="reserve a 'stacking'"):
        efm.run_export("xgboost", final=True)


def test_run_export_accepts_final_status_for_stacking(monkeypatch, tmp_path: Path) -> None:
    class DummyPipeline:
        def fit(self, X, y):
            return self

    monkeypatch.setattr(
        efm,
        "load_recorded_results",
        lambda _path: {
            "stacking": {"best_params": {}, "test": {"f1_macro": 0.7}, "cv_score": 0.7}
        },
    )
    monkeypatch.setattr(
        efm.ta,
        "load_dataset",
        lambda **_kwargs: ("X_train", "X_test", "y_train", "y_test", DATASET),
    )
    monkeypatch.setattr(efm, "build_untrained_pipeline", lambda *_args: DummyPipeline())
    monkeypatch.setattr(
        efm,
        "export_pipeline",
        lambda _pipeline, output, _metadata: Path(output),
    )

    exported = efm.run_export("stacking", final=True, output=tmp_path / "model.joblib")

    assert exported["metadata"]["export_status"] == efm.FINAL_STATUS
    assert exported["metadata"]["model_key"] == "stacking"


@pytest.mark.parametrize("model_name", ["xgboost", "adaboost"])
def test_ensemble_pipeline_uses_recorded_params_and_respects_the_contract(
    tmp_path: Path, model_name: str
) -> None:
    pytest.importorskip("xgboost")
    params = (
        {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1}
        if model_name == "xgboost"
        else {"n_estimators": 5, "estimator__max_depth": 2}
    )
    pipeline = efm.build_untrained_pipeline(model_name, params)
    model = pipeline.named_steps["model"]
    assert model.get_params()["n_estimators"] == params["n_estimators"]

    X, y = make_training_data(n_rows=300, seed=5)
    pipeline.fit(X, y)
    output = efm.export_pipeline(
        pipeline,
        tmp_path / "final_pipeline.joblib",
        efm.build_metadata(model_name, params, {}, DATASET, final=True),
    )

    loaded = models.load_model(output)
    prediction = models.predict_profile(loaded, models.make_input_frame({"founding_year": 2010}))
    assert prediction.score_kind == "probability"
    assert 0.0 <= prediction.score <= 1.0


def test_stacking_pipeline_from_recorded_params_respects_the_contract(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    params = {
        "random_forest": {"n_estimators": 10, "min_samples_leaf": 2},
        "lightgbm": {"n_estimators": 10, "num_leaves": 7},
        "logreg_elasticnet": {"C": 0.5, "l1_ratio": 0.5},
    }
    assert efm.default_results_path("stacking") == Path(efm.DEFAULT_STACKING_RESULTS)
    pipeline = efm.build_untrained_pipeline("stacking", params)
    X, y = make_training_data(n_rows=300, seed=6)
    pipeline.fit(X, y)
    output = efm.export_pipeline(
        pipeline,
        tmp_path / "final_pipeline.joblib",
        efm.build_metadata("stacking", params, {}, DATASET, final=True, cv_f1_macro=0.7),
    )
    loaded = models.load_model(output)
    assert loaded.metadata["cv_f1_macro"] == 0.7
    prediction = models.predict_profile(loaded, models.make_input_frame({"founding_year": 2010}))
    assert prediction.score_kind == "probability"
