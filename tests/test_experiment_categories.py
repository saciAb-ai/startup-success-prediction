"""Tests de l'encodeur de liste de catégories (expérience complémentaire)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from experiment_categories import CategoryListEncoder  # noqa: E402


def test_encoder_learns_frequent_categories_on_fit_only() -> None:
    train = pd.Series(["Software|Mobile", "Software", "Mobile|Games", "Software|Analytics", None])
    encoder = CategoryListEncoder(min_count=2).fit(train)
    assert encoder.categories_ == ["Mobile", "Software"]
    matrix = encoder.transform(pd.Series(["Games|Software", "Mobile", "Unknown", np.nan])).toarray()
    assert matrix.tolist() == [[0, 1], [1, 0], [0, 0], [0, 0]]
    assert list(encoder.get_feature_names_out()) == ["cat_Mobile", "cat_Software"]


def test_encoder_handles_duplicates_and_spaces() -> None:
    encoder = CategoryListEncoder(min_count=1).fit(pd.Series([" A | A |B"]))
    assert encoder.categories_ == ["A", "B"]
    assert encoder.transform(pd.Series(["A|A"])).toarray().tolist() == [[1, 0]]
