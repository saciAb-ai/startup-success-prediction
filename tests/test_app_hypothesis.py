"""Tests des tests d'hypothèses complémentaires (Shapiro-Wilk, Kruskal-Wallis, ANOVA, Levene)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app_hypothesis as ah  # noqa: E402

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "startup_data.csv"


def _scope(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    statuses = np.array(["ipo"] * 60 + ["acquired"] * 90 + ["closed"] * 80)
    shift = pd.Series(statuses).map({"ipo": -6.0, "acquired": -2.0, "closed": 2.0}).to_numpy()
    year = np.round(2006 + shift + rng.normal(0, 3, len(statuses)))
    year[::17] = np.nan
    return pd.DataFrame(
        {
            "status": statuses,
            "target": np.where(statuses == "closed", 0, 1),
            "founding_year": year,
            "log10_funding_total_usd": rng.normal(6, 1, len(statuses)),
        }
    )


def test_shapiro_matches_scipy_and_subsamples_large_series() -> None:
    values = pd.Series(np.random.default_rng(1).normal(size=300))
    report = ah.shapiro_report(values)
    assert report["W"] == pytest.approx(stats.shapiro(values).statistic)
    assert report["n_tested"] == 300

    big = pd.Series(np.random.default_rng(2).exponential(size=6000))
    report = ah.shapiro_report(big, max_n=5000)
    assert report["n"] == 6000 and report["n_tested"] == 5000
    assert report["p"] < 0.05  # une loi exponentielle n'est pas normale


@pytest.mark.parametrize("values", [[1.0, 2.0], [3.0] * 10])
def test_shapiro_rejects_degenerate_inputs(values) -> None:
    with pytest.raises(ah.HypothesisError):
        ah.shapiro_report(pd.Series(values))


def test_kruskal_matches_scipy_and_reports_effect_size() -> None:
    scope = _scope()
    report = ah.kruskal_report(scope, "founding_year")
    groups = [scope.loc[scope["status"] == s, "founding_year"].dropna() for s in ah.STATUS_ORDER]
    expected = stats.kruskal(*groups)
    assert report["H"] == pytest.approx(expected.statistic)
    assert report["p"] == pytest.approx(expected.pvalue)
    n = sum(len(g) for g in groups)
    assert report["epsilon2"] == pytest.approx((expected.statistic - 2) / (n - 3))
    assert report["medians"]["ipo"] < report["medians"]["closed"]


def test_anova_eta_squared_and_levene() -> None:
    scope = _scope()
    report = ah.anova_report(scope, "founding_year")
    groups = [scope.loc[scope["status"] == s, "founding_year"].dropna().to_numpy() for s in ah.STATUS_ORDER]
    assert report["F"] == pytest.approx(stats.f_oneway(*groups).statistic)
    pooled = np.concatenate(groups)
    ss_between = sum(len(g) * (g.mean() - pooled.mean()) ** 2 for g in groups)
    assert report["eta2"] == pytest.approx(ss_between / ((pooled - pooled.mean()) ** 2).sum())
    assert report["levene_p"] == pytest.approx(stats.levene(*groups, center="median").pvalue)
    assert report["ddl"] == (2, len(pooled) - 3)


def test_group_tests_need_two_groups() -> None:
    scope = _scope().loc[lambda frame: frame["status"] == "closed"]
    with pytest.raises(ah.HypothesisError):
        ah.kruskal_report(scope, "founding_year")
    results = ah.run_tests(scope)
    assert isinstance(results["kruskal_founding_year"], str)


def test_display_tables_have_one_row_per_test() -> None:
    results = ah.run_tests(_scope())
    assert len(ah.shapiro_display(results["shapiro"])) == 4
    table = ah.group_tests_display(results)
    assert list(table["Test"].unique()) == ["Kruskal-Wallis", "ANOVA à un facteur", "Levene (variances égales)"]
    assert len(ah.medians_display(results)) == 6


def test_real_data_ordering_ipo_acquired_closed() -> None:
    if not DATA_PATH.is_file():
        pytest.skip("CSV réel absent")
    import app_data
    import data_loader

    scope = app_data.modeling_rows(app_data.build_eda_frame(data_loader.load_raw(DATA_PATH)))
    report = ah.kruskal_report(scope, "founding_year")
    medians = report["medians"]
    assert medians["ipo"] < medians["acquired"] < medians["closed"]
    assert report["epsilon2"] == pytest.approx(0.182, abs=0.001)
