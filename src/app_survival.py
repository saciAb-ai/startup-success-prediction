"""Analyse de survie (Kaplan-Meier, log-rank) selon le montant levé (sans Streamlit).

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

Réponse à la recommandation « Analyse de survie » de l'évaluation : estimer la
probabilité qu'une startup soit encore ouverte au bout de *t* années, selon le
montant de ses levées de fonds.

Construction des durées (approximation, à lire avec prudence)
-------------------------------------------------------------
Le fichier Crunchbase ne contient **pas de date de fermeture**. On utilise donc :

- **origine** : la date de création (``founded_at``) ;
- **événement** : la fermeture (``status == "closed"``), datée par la dernière
  levée de fonds (``last_funding_at``), dernier signe d'activité connu : c'est une
  borne inférieure de la vraie date de fermeture ;
- **censure** : une startup encore active (``operating``) est suivie jusqu'à la
  fin des données (31/12/2015) ; une startup acquise ou introduite en bourse
  (``acquired``, ``ipo``) quitte le suivi à sa dernière levée (risque concurrent
  traité comme une censure : courbe « spécifique à la fermeture »).

Toutes les startups du fichier sont utilisées (y compris ``operating``) : c'est
justement l'intérêt de la censure. Les lignes sans date de création, sans montant
levé ou avec une durée négative sont écartées.

Estimateur de Kaplan-Meier avec intervalle de confiance de Greenwood
(transformation log(-log)), test du log-rank à k groupes. Implémentation
directe (numpy/scipy), vérifiée par les tests.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

try:
    from scipy.stats import chi2, norm
except ImportError:  # pragma: no cover
    chi2 = norm = None

SNAPSHOT = pd.Timestamp("2015-12-31")
FUNDING_GROUPS = (
    "Q1 : ≤ 0,33 M$",
    "Q2 : 0,33 – 2 M$",
    "Q3 : 2 – 10 M$",
    "Q4 : > 10 M$",
)
FUNDING_EDGES = (0.0, 325_000.0, 2_000_000.0, 10_000_000.0, float("inf"))


def survival_frame(frame: pd.DataFrame, snapshot: pd.Timestamp = SNAPSHOT) -> pd.DataFrame:
    """Durée (années), événement (1 = fermeture) et groupe de financement par startup."""
    founded = pd.to_datetime(frame["founded_at"], errors="coerce", format="%Y-%m-%d")
    last = pd.to_datetime(frame["last_funding_at"], errors="coerce", format="%Y-%m-%d")
    status = frame["status"].astype("object")
    end = last.where(status.ne("operating"), snapshot)
    end = end.where(end <= snapshot, snapshot)  # dates aberrantes après la fin des données
    duration = (end - founded).dt.days / 365.25
    funding = pd.to_numeric(frame["funding_total_usd"], errors="coerce")
    year = frame["founding_year"] if "founding_year" in frame.columns else founded.dt.year
    keep = founded.notna() & end.notna() & year.notna() & funding.gt(0) & duration.ge(0) & status.notna()
    rounds = pd.to_numeric(frame["funding_rounds"], errors="coerce") if "funding_rounds" in frame.columns else pd.Series(np.nan, index=frame.index)
    result = pd.DataFrame(
        {
            "duration": duration[keep].astype(float),
            "event": status[keep].eq("closed").astype(int),
            "status": status[keep],
            "funding": funding[keep],
            "rounds": rounds[keep],
        }
    )
    result["group"] = funding_group(result["funding"])
    return result


def funding_group(amount: pd.Series) -> pd.Series:
    """Classe de montant (mêmes bornes pour toutes les mesures, pour pouvoir comparer)."""
    return pd.cut(amount, bins=list(FUNDING_EDGES), labels=list(FUNDING_GROUPS), right=True).astype("object")


# Mesure du montant levé utilisée pour former les groupes.
BASES = {
    "initial": "Levée initiale exacte (startups à un seul tour)",
    "total": "Montant total levé (toutes les startups)",
    "per_round": "Montant moyen par tour (toutes les startups)",
}


def by_basis(data: pd.DataFrame, basis: str = "initial") -> pd.DataFrame:
    """Sélectionne les lignes et recalcule les groupes selon la mesure du montant levé.

    - ``initial`` : startups n'ayant levé qu'un seul tour ; leur montant total EST
      leur levée initiale (le fichier ne donne pas le montant de chaque tour) ;
    - ``total`` : montant total levé, toutes les startups ;
    - ``per_round`` : montant total divisé par le nombre de tours (approximation
      du montant d'une levée typique).
    """
    if basis not in BASES:
        raise ValueError(f"Mesure inconnue : {basis!r} (attendu : {', '.join(BASES)}).")
    result = data.copy()
    if basis == "initial":
        result = result.loc[result["rounds"] == 1].copy()
    elif basis == "per_round":
        amount = result["funding"] / result["rounds"].where(result["rounds"] > 0)
        result = result.loc[amount.notna()].copy()
        result["group"] = funding_group(amount.loc[result.index])
        return result
    result["group"] = funding_group(result["funding"])
    return result


def _risk_and_deaths(durations: np.ndarray, events: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Effectif à risque et nombre d'événements à chaque temps de ``times`` (vectorisé)."""
    ordered = np.sort(durations)
    event_times = np.sort(durations[events == 1])
    at_risk = ordered.size - np.searchsorted(ordered, times, side="left")
    deaths = np.searchsorted(event_times, times, side="right") - np.searchsorted(event_times, times, side="left")
    return at_risk.astype(float), deaths.astype(float)


def kaplan_meier(durations: Sequence[float], events: Sequence[int], z: float = 1.96) -> pd.DataFrame:
    """Courbe de Kaplan-Meier aux temps d'événement, avec IC de Greenwood (log(-log)).

    Colonnes : ``time``, ``at_risk``, ``events``, ``survival``, ``ci_low``, ``ci_high``.
    La première ligne (temps 0) vaut 1.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    if durations.size == 0:
        raise ValueError("Aucune durée à analyser.")
    if durations.shape != events.shape:
        raise ValueError("Durées et événements doivent avoir la même taille.")
    times = np.unique(durations[events == 1])
    at_risk, deaths = _risk_and_deaths(durations, events, times)
    survival = np.cumprod(1 - deaths / at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        greenwood = np.cumsum(np.where(at_risk > deaths, deaths / (at_risk * (at_risk - deaths)), 0.0))
        log_s = np.log(survival)
        se = np.sqrt(greenwood) / np.abs(log_s)
        inside = (survival > 0) & (survival < 1)
        low = np.where(inside, survival ** np.exp(z * se), survival)
        high = np.where(inside, survival ** np.exp(-z * se), survival)
    curve = pd.DataFrame(
        {"time": times, "at_risk": at_risk.astype(int), "events": deaths.astype(int),
         "survival": survival, "ci_low": low, "ci_high": high}
    )
    start = pd.DataFrame([{"time": 0.0, "at_risk": int(durations.size), "events": 0,
                           "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0}])
    return pd.concat([start, curve], ignore_index=True)


def survival_at(curve: pd.DataFrame, time: float) -> float:
    """Valeur de la courbe en escalier au temps ``time``."""
    before = curve.loc[curve["time"] <= time, "survival"]
    return float(before.iloc[-1]) if not before.empty else 1.0


def median_survival(curve: pd.DataFrame) -> float:
    """Premier temps où la survie passe sous 0,5 (NaN si jamais atteint)."""
    below = curve.loc[curve["survival"] <= 0.5, "time"]
    return float(below.iloc[0]) if not below.empty else float("nan")


def logrank_test(durations: Sequence[float], events: Sequence[int], groups: Sequence) -> dict:
    """Test du log-rank à k groupes (H0 : même fonction de survie dans tous les groupes)."""
    if chi2 is None:
        raise ValueError("scipy est requis pour le test du log-rank.")
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    groups = np.asarray(groups, dtype=object)
    labels = [label for label in pd.unique(groups) if label is not None and not pd.isna(label)]
    if len(labels) < 2:
        raise ValueError("Il faut au moins deux groupes.")
    k = len(labels)
    times = np.unique(durations[events == 1])
    at_risk_total, deaths_total = _risk_and_deaths(durations, events, times)
    at_risk = np.empty((k, times.size))
    deaths = np.empty((k, times.size))
    for index, label in enumerate(labels):
        mask = groups == label
        at_risk[index], deaths[index] = _risk_and_deaths(durations[mask], events[mask], times)
    observed = deaths.sum(axis=1)
    expected = (deaths_total * at_risk / at_risk_total).sum(axis=1)
    usable = at_risk_total > 1
    factor = np.zeros_like(at_risk_total)
    factor[usable] = (
        deaths_total[usable] * (at_risk_total[usable] - deaths_total[usable])
        / (at_risk_total[usable] ** 2 * (at_risk_total[usable] - 1))
    )
    variance = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            term = (at_risk_total if i == j else 0) * at_risk[i] - at_risk[i] * at_risk[j]
            variance[i, j] = float((factor * term).sum())
    diff = (observed - expected)[:-1]
    statistic = float(diff @ np.linalg.pinv(variance[:-1, :-1]) @ diff)
    return {
        "chi2": statistic,
        "ddl": k - 1,
        "p": float(chi2.sf(statistic, k - 1)),
        "groups": labels,
        "observed": dict(zip(labels, observed.astype(int).tolist())),
        "expected": dict(zip(labels, expected.tolist())),
    }


def group_curves(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Une courbe de Kaplan-Meier par groupe de financement présent."""
    return {
        group: kaplan_meier(sub["duration"], sub["event"])
        for group in FUNDING_GROUPS
        if not (sub := data.loc[data["group"] == group]).empty
    }


def summary_table(data: pd.DataFrame, curves: dict[str, pd.DataFrame], horizons: Sequence[int] = (3, 5, 10)) -> pd.DataFrame:
    """Effectif, fermetures et survie estimée à 3, 5 et 10 ans par groupe."""
    rows = []
    for group, curve in curves.items():
        sub = data.loc[data["group"] == group]
        row = {"groupe": group, "startups": int(len(sub)), "fermetures": int(sub["event"].sum())}
        for horizon in horizons:
            row[f"survie_{horizon}_ans_%"] = 100 * survival_at(curve, horizon)
        rows.append(row)
    return pd.DataFrame(rows)
