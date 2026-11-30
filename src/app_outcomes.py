"""Taux de succès avec incertitude et manquants selon l'issue (sans Streamlit).

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

Ce module implémente la « Phase 2 » de ``docs/handoff_eda.md`` (§4.3), d'après
``notebooks/01_eda.ipynb`` §15.4 à §15.7 (ZM / CS30) :

- taux de succès par pays et par secteur, avec **intervalle de confiance de
  Wilson à 95 %**, pour les modalités d'au moins 100 lignes labellisées ;
- **manquants différentiels** : part de valeurs manquantes de chaque variable
  parmi les succès et parmi les échecs, avec un test du chi-deux 2 × 2
  (manquant / observé × issue).

Tout est calculé sur le périmètre de modélisation (issue connue). Ce sont des
descriptions : elles ne prouvent aucune causalité, et un écart de manquants
signifie seulement que l'information n'a pas été collectée de la même façon.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

try:  # scipy est déclaré dans requirements.txt
    from scipy.stats import chi2_contingency
except ImportError:  # pragma: no cover - dépend de l'environnement
    chi2_contingency = None

Z_95 = 1.96  # valeur du notebook (§15.4)
WILSON_MIN_ROWS = 100
RATE_COLUMNS = ("startups", "succès", "taux_%", "ic_bas_%", "ic_haut_%")

# Variables comparées : les six entrées du modèle, puis le financement (descriptif).
MISSING_VARIABLES = (
    "country_code",
    "state_code",
    "region",
    "city",
    "primary_category",
    "founding_year",
    "funding_total_usd",
)
MISSING_COLUMNS = (
    "variable",
    "manquants_succès",
    "manquants_échecs",
    "%_succès",
    "%_échecs",
    "écart_points",
    "p_value",
)


def wilson_interval(successes, total, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """Bornes (basse, haute) de l'intervalle de Wilson pour une proportion.

    Contrairement à l'intervalle « p ± 1,96 × erreur type », il reste dans
    [0, 1] et se comporte bien pour les petits effectifs et les taux extrêmes.
    """
    successes = np.asarray(successes, dtype=float)
    total = np.asarray(total, dtype=float)
    if np.any(total <= 0):
        raise ValueError("L'effectif doit être strictement positif.")
    if np.any((successes < 0) | (successes > total)):
        raise ValueError("Le nombre de succès doit être compris entre 0 et l'effectif.")
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return centre - half_width, centre + half_width


def outcome_by_category(scope: pd.DataFrame, column: str, min_rows: int = WILSON_MIN_ROWS) -> pd.DataFrame:
    """Taux de succès (%) et IC de Wilson 95 % par modalité d'au moins ``min_rows`` lignes.

    ``scope`` doit contenir ``column`` et ``target`` (0/1) ; les lignes sans
    issue ou sans modalité sont ignorées. Tri par effectif décroissant.
    """
    frame = scope.loc[scope["target"].notna() & scope[column].notna(), [column, "target"]]
    grouped = frame.groupby(column, observed=True)["target"].agg(startups="count", succès="sum")
    grouped = grouped.loc[grouped["startups"] >= min_rows].sort_values("startups", ascending=False)
    if grouped.empty:
        return pd.DataFrame(columns=list(RATE_COLUMNS)).rename_axis(column)
    grouped = grouped.astype({"startups": int, "succès": int})
    low, high = wilson_interval(grouped["succès"].to_numpy(), grouped["startups"].to_numpy())
    grouped["taux_%"] = 100 * grouped["succès"] / grouped["startups"]
    grouped["ic_bas_%"] = 100 * low
    grouped["ic_haut_%"] = 100 * high
    return grouped.loc[:, list(RATE_COLUMNS)]


def coverage(scope: pd.DataFrame, column: str, table: pd.DataFrame) -> float | None:
    """Part des lignes labellisées (modalité connue) couverte par ``table``."""
    known = int((scope["target"].notna() & scope[column].notna()).sum())
    return None if known == 0 else float(table["startups"].sum()) / known


def _missing_test(missing_success: int, n_success: int, missing_failure: int, n_failure: int) -> float:
    """p-value du chi-deux 2 × 2 (sans correction de Yates), NaN si non applicable."""
    if chi2_contingency is None:
        return float("nan")
    table = np.array(
        [[missing_success, n_success - missing_success], [missing_failure, n_failure - missing_failure]]
    )
    if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        return float("nan")
    _, p_value, _, expected = chi2_contingency(table, correction=False)
    if (expected < 5).any():
        return float("nan")
    return float(p_value)


def missing_by_outcome(scope: pd.DataFrame, variables: Sequence[str] = MISSING_VARIABLES) -> pd.DataFrame:
    """Manquants par issue pour chaque variable présente, triés par écart décroissant.

    ``écart_points`` = % de manquants chez les échecs − % chez les succès.
    ``p_value`` : chi-deux 2 × 2 (NaN si un effectif attendu est < 5).
    """
    labelled = scope.loc[scope["target"].notna()]
    success = labelled.loc[labelled["target"] == 1]
    failure = labelled.loc[labelled["target"] == 0]
    if success.empty or failure.empty:
        return pd.DataFrame(columns=list(MISSING_COLUMNS))
    rows = []
    for variable in variables:
        if variable not in labelled.columns:
            continue
        missing_success = int(success[variable].isna().sum())
        missing_failure = int(failure[variable].isna().sum())
        share_success = 100 * missing_success / len(success)
        share_failure = 100 * missing_failure / len(failure)
        rows.append(
            {
                "variable": variable,
                "manquants_succès": missing_success,
                "manquants_échecs": missing_failure,
                "%_succès": share_success,
                "%_échecs": share_failure,
                "écart_points": share_failure - share_success,
                "p_value": _missing_test(missing_success, len(success), missing_failure, len(failure)),
            }
        )
    table = pd.DataFrame(rows, columns=list(MISSING_COLUMNS))
    return table.sort_values("écart_points", ascending=False, key=lambda s: s.abs()).reset_index(drop=True)


# ------------------------------------------------- valeurs de référence (ZM)
# Notebook §15.4-15.7, ensemble labellisé complet (13 129 lignes, sans filtre).
REFERENCE_COUNTRY = {
    "levels": 8,
    "coverage": 0.894,
    "USA": {"startups": 8172, "taux_%": 64.4, "ic_bas_%": 63.4, "ic_haut_%": 65.5},
    "RUS": {"startups": 183, "taux_%": 7.7, "ic_bas_%": 4.6, "ic_haut_%": 12.4},
}
REFERENCE_CATEGORY = {"levels": 26, "coverage": 0.646}
REFERENCE_MISSING = {
    "founding_year": {"manquants_succès": 1576, "manquants_échecs": 2143, "%_succès": 22.6, "%_échecs": 34.8},
    "funding_total_usd": {"manquants_succès": 857, "manquants_échecs": 1310, "%_succès": 12.3, "%_échecs": 21.3},
}
