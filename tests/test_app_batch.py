"""Tests de la prédiction par lot (lecture CSV, deux formats, export, évaluation)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app_batch as ab  # noqa: E402
import features  # noqa: E402


def test_template_round_trip() -> None:
    frame = ab.read_csv(ab.template_csv())
    X, mode = ab.prepare_batch(frame)
    assert mode == "modèle"
    assert list(X.columns) == list(features.FEATURE_COLUMNS)
    assert X.loc[2, "country_code"] is np.nan or pd.isna(X.loc[2, "country_code"])
    assert X["founding_year"].dtype == "float64" and pd.isna(X.loc[2, "founding_year"])


def test_semicolon_and_bom_are_supported() -> None:
    content = "﻿country_code;state_code;region;city;primary_category;founding_year\nUSA;CA;SF;SF;Apps;2010\n"
    X, _ = ab.prepare_batch(ab.read_csv(content.encode("utf-8")))
    assert X.loc[0, "country_code"] == "USA" and X.loc[0, "founding_year"] == 2010.0


def test_raw_crunchbase_format_uses_the_feature_pipeline(raw_frame) -> None:
    source = raw_frame.astype(object).where(raw_frame.notna(), "").astype(str)
    X, mode = ab.prepare_batch(source)
    expected = features.build_features(raw_frame, max_year=2026)
    assert mode == "Crunchbase brut"
    assert X["primary_category"].fillna("?").tolist() == expected["primary_category"].astype("object").fillna("?").tolist()


@pytest.mark.parametrize("content", [b"", b"a,b\n", b"col\n1\n"])
def test_unusable_files_raise_a_readable_error(content) -> None:
    with pytest.raises(ab.BatchError):
        ab.prepare_batch(ab.read_csv(content))


def test_predict_batch_and_evaluation(dummy_pipeline, raw_frame) -> None:
    source = raw_frame.astype(object).where(raw_frame.notna(), "").astype(str)
    X, _ = ab.prepare_batch(source)
    predictions = ab.predict_batch(dummy_pipeline, X, source)
    assert len(predictions) == len(source)
    assert set(predictions["classe_prédite"]) <= {0, 1}
    assert predictions["score_succès"].between(0, 1).all()
    assert {"classe_prédite", "prédiction", "champs_inconnus"} <= set(predictions.columns)
    assert ab.to_csv(predictions).startswith(b"permalink") or b"classe_pr" in ab.to_csv(predictions)

    target = ab.true_target(source)
    assert target is not None
    metrics = ab.evaluate_batch(dummy_pipeline, X, target)
    assert metrics is not None and metrics["n"] == int(target.notna().sum())


def test_true_target_ignores_operating_and_missing_column() -> None:
    frame = pd.DataFrame({"status": ["ipo", "closed", "operating", "acquired"]})
    assert ab.true_target(frame).tolist()[:2] == [1, 0]
    assert pd.isna(ab.true_target(frame).iloc[2])
    assert ab.true_target(pd.DataFrame({"x": [1]})) is None


def test_pandas_na_becomes_numpy_nan_for_scikit_learn() -> None:
    """Régression : sous pandas 2, les colonnes « string » portent pd.NA, que scikit-learn refuse."""
    frame = pd.DataFrame({column: pd.array(["x", pd.NA], dtype="string") for column in features.CATEGORICAL_FEATURES})
    frame["founding_year"] = ["2010", ""]
    X = ab._clean(frame)
    for column in features.CATEGORICAL_FEATURES:
        value = X[column].iloc[1]
        assert value is not pd.NA and isinstance(value, float) and np.isnan(value)
        assert X[column].dtype == object
