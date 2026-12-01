"""Tests du contrôle qualité (doublons, types, dates, valeurs impossibles)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import app_quality as aq  # noqa: E402


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "permalink": ["/a", "/b", "/b", "/c", "/d"],
            "name": ["A", "B", "B", "A", "D"],
            "homepage_url": ["a.com", "b.com", "b.com", "other.com", "d.com"],
            "status": ["closed", "ipo", "ipo", "acquired", "weird"],
            "funding_total_usd": [1e6, 0.0, 0.0, None, 5e5],
            "funding_rounds": [1, 2, 2, 0, 1],
            "founded_at": ["2005-01-01", "2010-03-04", "2010-03-04", "1800-01-01", "pas une date"],
            "first_funding_at": ["2004-06-01", "2011-01-01", "2011-01-01", "2012-01-01", "2013-01-01"],
            "last_funding_at": ["2006-01-01", "2010-12-31", "2010-12-31", "2013-01-01", "2014-01-01"],
        }
    )


def test_duplicates_from_strict_to_loose() -> None:
    table = aq.duplicates_table(_frame()).set_index("contrôle")["lignes_en_double"]
    assert table["Lignes entièrement identiques"] == 1
    assert table["Même identifiant (permalink)"] == 1
    assert table["Même nom et même site web"] == 1
    assert table["Même nom seulement"] == 2


def test_date_checks_find_unreadable_out_of_range_and_inconsistent_dates() -> None:
    table = aq.date_checks(_frame()).set_index("contrôle")["lignes"]
    assert table["founded_at : renseignée mais illisible"] == 1
    assert table["founded_at : année hors [1900 ; 2026]"] == 1
    assert table["Dernier financement avant le premier"] == 2
    assert table["Premier financement avant la création"] == 1


def test_value_checks_and_types() -> None:
    values = aq.value_checks(_frame()).set_index("contrôle")["lignes"]
    assert values["Financement ≤ 0"] == 2
    assert values["Nombre de tours < 1 ou non entier"] == 1
    assert values["Statut inconnu (hors des 4 valeurs)"] == 1
    types = aq.types_table(_frame()).set_index("colonne")
    assert types.loc["permalink", "valeurs distinctes"] == 4
    assert "manquant" in types.loc["funding_total_usd", "traitement"]


def test_out_of_range_dates_are_readable_whatever_the_pandas_version() -> None:
    """Régression : pandas 2 ne représente pas 1015 ou 2914 ; ces dates restent « lisibles, hors plage »."""
    frame = pd.DataFrame(
        {
            "founded_at": ["1015-01-30", "2914-01-01", "2010-02-30", "2010-13-01", "2005-06-15", None],
            "first_funding_at": ["2004-01-01", "2915-01-01", "2011-01-01", "2011-01-01", "2006-01-01", "2006-01-01"],
            "last_funding_at": ["2004-01-01", "2915-01-01", "2011-01-01", "2011-01-01", "2006-01-01", "2006-01-01"],
        }
    )
    table = aq.date_checks(frame).set_index("contrôle")["lignes"]
    assert table["founded_at : renseignée mais illisible"] == 2  # 30 février, mois 13
    assert table["founded_at : année hors [1900 ; 2026]"] == 2  # 1015 et 2914
    assert table["first_funding_at : année hors [1900 ; 2026]"] == 1
    # Comparaisons possibles : 2004 > 1015, 2915 > 2914, 2006 > 2005 : aucun financement avant la création.
    assert table["Premier financement avant la création"] == 0
    parsed = aq.parse_iso_dates(frame["founded_at"])
    assert parsed["year"].tolist()[:2] == [1015, 2914]
