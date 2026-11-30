"""Tests de l'analyse de survie (Kaplan-Meier, Greenwood, log-rank).

Petits exemples calculés à la main, puis valeurs de référence sur le CSV réel,
recoupées avec la bibliothèque lifelines 0.30.3 (KaplanMeierFitter,
multivariate_logrank_test) : identiques à 1e-6 près.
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

import app_survival as sv  # noqa: E402

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "startup_data.csv"


def test_kaplan_meier_by_hand() -> None:
    # Durées 1, 2+, 3, 3, 4+ (+ = censure). S(1) = 4/5 ; S(3) = 4/5 * (1 - 2/3) = 4/15.
    curve = sv.kaplan_meier([1, 2, 3, 3, 4], [1, 0, 1, 1, 0])
    assert list(curve["time"]) == [0.0, 1.0, 3.0]
    assert list(curve["at_risk"]) == [5, 5, 3]
    assert curve["survival"].tolist() == pytest.approx([1.0, 0.8, 4 / 15])
    # Greenwood en t = 1 : var(log S) = 1 / (5 * 4) ; IC log(-log) autour de 0,8.
    se = np.sqrt(1 / 20) / abs(np.log(0.8))
    assert curve.loc[1, "ci_low"] == pytest.approx(0.8 ** np.exp(1.96 * se))
    assert curve.loc[1, "ci_high"] == pytest.approx(0.8 ** np.exp(-1.96 * se))
    assert sv.survival_at(curve, 2.5) == pytest.approx(0.8)
    assert sv.median_survival(curve) == pytest.approx(3.0)


def test_kaplan_meier_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        sv.kaplan_meier([], [])
    with pytest.raises(ValueError):
        sv.kaplan_meier([1, 2], [1])


def test_logrank_two_groups_by_hand() -> None:
    # Groupe A : événements en 1 et 2 ; groupe B : événement en 3, censure en 4.
    result = sv.logrank_test([1, 2, 3, 4], [1, 1, 1, 0], ["A", "A", "B", "B"])
    # t=1 : n=4, nA=2 ; t=2 : n=3, nA=1 ; t=3 : n=2, nA=0.
    expected_a = 2 / 4 + 1 / 3
    variance = (2 * 2 / 16) + (1 * 2 / 9)
    assert result["expected"]["A"] == pytest.approx(expected_a)
    assert result["chi2"] == pytest.approx((2 - expected_a) ** 2 / variance)
    assert result["ddl"] == 1


def test_logrank_needs_two_groups() -> None:
    with pytest.raises(ValueError):
        sv.logrank_test([1, 2], [1, 0], ["A", "A"])


def test_survival_frame_builds_durations_events_and_censoring() -> None:
    frame = pd.DataFrame(
        {
            "founded_at": ["2010-01-01", "2010-01-01", "2012-01-01", None, "2014-01-01"],
            "last_funding_at": ["2012-01-01", "2013-01-01", "2013-01-01", "2013-01-01", "2013-01-01"],
            "status": ["closed", "operating", "acquired", "closed", "closed"],
            "funding_total_usd": [1e5, 5e6, 2e7, 1e5, 1e5],
            "founding_year": [2010.0, 2010.0, 2012.0, None, 2014.0],
        }
    )
    data = sv.survival_frame(frame)
    # Ligne 4 : création inconnue ; ligne 5 : durée négative (levée avant création).
    assert len(data) == 3
    assert data["event"].tolist() == [1, 0, 0]
    assert data.iloc[0]["duration"] == pytest.approx(730 / 365.25)
    assert data.iloc[1]["duration"] == pytest.approx((sv.SNAPSHOT - pd.Timestamp("2010-01-01")).days / 365.25)
    assert data["group"].tolist() == [sv.FUNDING_GROUPS[0], sv.FUNDING_GROUPS[2], sv.FUNDING_GROUPS[3]]


def test_reference_values_match_lifelines() -> None:
    if not DATA_PATH.is_file():
        pytest.skip("CSV réel absent")
    import app_data
    import data_loader

    data = sv.survival_frame(app_data.build_eda_frame(data_loader.load_raw(DATA_PATH)))
    if len(data) != 40796:
        pytest.skip("CSV différent du fichier de référence")
    curve = sv.kaplan_meier(data["duration"], data["event"])
    assert [sv.survival_at(curve, t) for t in (1, 3, 5, 10)] == pytest.approx(
        [0.971048, 0.947686, 0.933418, 0.905829], abs=1e-6
    )
    assert curve.loc[200, "ci_low"] == pytest.approx(0.975637, abs=1e-6)
    assert sv.logrank_test(data["duration"], data["event"], data["group"])["chi2"] == pytest.approx(586.0391, abs=1e-3)


def test_by_basis_selects_rows_and_regroups() -> None:
    data = pd.DataFrame(
        {
            "duration": [1.0, 2.0, 3.0, 4.0],
            "event": [1, 0, 1, 0],
            "funding": [100_000.0, 3_000_000.0, 40_000_000.0, 20_000_000.0],
            "rounds": [1, 1, 4, 2],
        }
    )
    initial = sv.by_basis(data, "initial")
    assert list(initial.index) == [0, 1]
    assert initial["group"].tolist() == [sv.FUNDING_GROUPS[0], sv.FUNDING_GROUPS[2]]
    total = sv.by_basis(data, "total")
    assert total.loc[2, "group"] == sv.FUNDING_GROUPS[3]
    per_round = sv.by_basis(data, "per_round")
    # 40 M$ en 4 tours et 20 M$ en 2 tours : 10 M$ par tour, borne incluse dans « 2 – 10 M$ ».
    assert per_round.loc[2, "group"] == sv.FUNDING_GROUPS[2]
    assert per_round.loc[3, "group"] == sv.FUNDING_GROUPS[2]
    with pytest.raises(ValueError):
        sv.by_basis(data, "inconnue")


def test_initial_funding_reference_values() -> None:
    if not DATA_PATH.is_file():
        pytest.skip("CSV réel absent")
    import app_data
    import data_loader

    data = sv.by_basis(sv.survival_frame(app_data.build_eda_frame(data_loader.load_raw(DATA_PATH))), "initial")
    assert len(data) == 21339 and int(data["event"].sum()) == 1963
    assert sv.logrank_test(data["duration"], data["event"], data["group"])["chi2"] == pytest.approx(176.7, abs=0.05)
