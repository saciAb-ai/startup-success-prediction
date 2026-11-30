"""Tests de la Phase 2 EDA : intervalles de Wilson et manquants selon l'issue.

Formules vérifiées à la main, cas limites, puis reproduction des valeurs de
référence de ZM (notebook 01_eda §15.4-15.7) sur le CSV réel s'il est présent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app_outcomes as ao  # noqa: E402

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "startup_data.csv"


def test_wilson_matches_the_closed_form() -> None:
    low, high = ao.wilson_interval(50, 100)
    # p = 0,5, n = 100 : centre 0,5, demi-largeur 1,96 * sqrt(0,25/100 + 1,96²/40000) / (1 + 1,96²/100)
    half = 1.96 * np.sqrt(0.0025 + 1.96**2 / 40000) / (1 + 1.96**2 / 100)
    assert low == pytest.approx(0.5 - half)
    assert high == pytest.approx(0.5 + half)


def test_wilson_stays_inside_zero_one_for_extreme_rates() -> None:
    low, high = ao.wilson_interval(np.array([0, 10]), np.array([10, 10]))
    assert low[0] == pytest.approx(0.0, abs=1e-12) and 0 < high[0] < 0.35
    assert 0.65 < low[1] < 1 and high[1] == pytest.approx(1.0)


@pytest.mark.parametrize(("successes", "total"), [(1, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_impossible_counts(successes, total) -> None:
    with pytest.raises(ValueError):
        ao.wilson_interval(successes, total)


def _scope() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country_code": ["USA"] * 120 + ["FRA"] * 40 + [None] * 10,
            "founding_year": [2000.0] * 100 + [np.nan] * 20 + [2010.0] * 30 + [np.nan] * 20,
            "target": [1] * 90 + [0] * 30 + [1] * 10 + [0] * 30 + [1] * 5 + [0] * 5,
        }
    )


def test_outcome_by_category_keeps_large_levels_with_intervals() -> None:
    table = ao.outcome_by_category(_scope(), "country_code", min_rows=100)

    assert list(table.index) == ["USA"]
    row = table.loc["USA"]
    assert row["startups"] == 120 and row["succès"] == 90
    assert row["taux_%"] == pytest.approx(75.0)
    assert row["ic_bas_%"] < 75 < row["ic_haut_%"]
    assert ao.coverage(_scope(), "country_code", table) == pytest.approx(120 / 160)


def test_outcome_by_category_returns_an_empty_table_when_no_level_is_large() -> None:
    table = ao.outcome_by_category(_scope(), "country_code", min_rows=500)
    assert table.empty and list(table.columns) == list(ao.RATE_COLUMNS)


def test_missing_by_outcome_compares_shares_by_issue() -> None:
    table = ao.missing_by_outcome(_scope(), ["country_code", "founding_year", "absent"]).set_index("variable")

    assert set(table.index) == {"country_code", "founding_year"}
    # Succès : 105 lignes, échecs : 65 lignes.
    year = table.loc["founding_year"]
    assert year["manquants_succès"] == 5 and year["manquants_échecs"] == 35
    assert year["%_succès"] == pytest.approx(100 * 5 / 105)
    assert year["écart_points"] == pytest.approx(100 * 35 / 65 - 100 * 5 / 105)
    assert year["p_value"] < 1e-6


def test_missing_by_outcome_needs_both_issues() -> None:
    only_success = _scope().assign(target=1)
    assert ao.missing_by_outcome(only_success).empty


def test_missing_test_is_nan_when_nothing_is_missing() -> None:
    frame = pd.DataFrame({"city": ["A"] * 20, "target": [1] * 10 + [0] * 10})
    assert np.isnan(ao.missing_by_outcome(frame, ["city"]).loc[0, "p_value"])


@pytest.fixture(scope="module")
def real_scope():
    if not DATA_PATH.is_file():
        pytest.skip("CSV réel absent")
    import app_data
    import data_loader

    scope = app_data.modeling_rows(app_data.build_eda_frame(data_loader.load_raw(DATA_PATH)))
    if len(scope) != 13129:
        pytest.skip("CSV différent du fichier de référence")
    return scope


def test_reference_country_intervals(real_scope) -> None:
    table = ao.outcome_by_category(real_scope, "country_code")
    reference = ao.REFERENCE_COUNTRY

    assert len(table) == reference["levels"]
    assert ao.coverage(real_scope, "country_code", table) == pytest.approx(reference["coverage"], abs=5e-4)
    for code in ("USA", "RUS"):
        assert table.loc[code, "startups"] == reference[code]["startups"]
        for key in ("taux_%", "ic_bas_%", "ic_haut_%"):
            assert table.loc[code, key] == pytest.approx(reference[code][key], abs=0.05)


def test_reference_category_levels(real_scope) -> None:
    table = ao.outcome_by_category(real_scope, "primary_category")
    assert len(table) == ao.REFERENCE_CATEGORY["levels"]
    assert ao.coverage(real_scope, "primary_category", table) == pytest.approx(
        ao.REFERENCE_CATEGORY["coverage"], abs=5e-4
    )


def test_reference_differential_missingness(real_scope) -> None:
    table = ao.missing_by_outcome(real_scope).set_index("variable")
    for variable, expected in ao.REFERENCE_MISSING.items():
        assert table.loc[variable, "manquants_succès"] == expected["manquants_succès"]
        assert table.loc[variable, "manquants_échecs"] == expected["manquants_échecs"]
        assert table.loc[variable, "%_succès"] == pytest.approx(expected["%_succès"], abs=0.05)
        assert table.loc[variable, "%_échecs"] == pytest.approx(expected["%_échecs"], abs=0.05)
