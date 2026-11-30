"""Tests d'hypothèses complémentaires du dashboard (aucune dépendance à Streamlit).

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

L'évaluation du projet demande au moins quatre tests d'hypothèses distincts.
``app_inference.py`` fournit le chi-deux et Mann-Whitney ; ce module ajoute :

- **Shapiro-Wilk** : la distribution de l'année de création et du financement
  (en log10) est-elle normale dans chaque groupe ? Si non, les tests non
  paramétriques (Mann-Whitney, Kruskal-Wallis) sont justifiés ;
- **Kruskal-Wallis** : la distribution diffère-t-elle entre les trois issues
  brutes (IPO, acquisition, fermeture) ? Taille d'effet : epsilon² ;
- **ANOVA à un facteur** (et **Levene** pour l'égalité des variances) : la
  version paramétrique du même contraste, avec eta², présentée pour comparaison
  et avec ses conditions vérifiées.

Les tests portent sur les valeurs observées (aucune imputation). Shapiro-Wilk
est calculé sur au plus 5 000 valeurs tirées au hasard (graine 42) : au-delà,
la p-value de scipy n'est plus exacte.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

try:  # scipy est déclaré dans requirements.txt
    from scipy import stats
except ImportError:  # pragma: no cover - dépend de l'environnement
    stats = None

SHAPIRO_MAX_N = 5000
SEED = 42
STATUS_ORDER = ("ipo", "acquired", "closed")
STATUS_LABELS = {"ipo": "IPO", "acquired": "Acquisition", "closed": "Fermeture"}
TEST_VARIABLES = ("founding_year", "log10_funding_total_usd")
VARIABLE_LABELS = {
    "founding_year": "Année de création",
    "log10_funding_total_usd": "Financement total (log10 USD)",
}


class HypothesisError(ValueError):
    """Test impossible sur la sélection courante (message affichable)."""


def _require_scipy() -> None:
    if stats is None:
        raise HypothesisError("Le module scipy est introuvable : pip install -r requirements.txt.")


def _groups(scope: pd.DataFrame, column: str, group_col: str = "status") -> dict[str, np.ndarray]:
    """Valeurs observées de ``column`` par issue brute (au moins 2 valeurs par groupe)."""
    groups = {}
    for status in STATUS_ORDER:
        values = scope.loc[scope[group_col] == status, column].dropna().to_numpy(dtype=float)
        if len(values) >= 2:
            groups[status] = values
    if len(groups) < 2:
        raise HypothesisError("Il faut au moins deux issues avec deux valeurs observées ou plus.")
    if np.ptp(np.concatenate(list(groups.values()))) == 0:
        raise HypothesisError("Toutes les valeurs sont identiques : test sans objet.")
    return groups


# ------------------------------------------------------------ Shapiro-Wilk
def shapiro_report(values: pd.Series, max_n: int = SHAPIRO_MAX_N, seed: int = SEED) -> dict:
    """Shapiro-Wilk sur les valeurs observées (sous-échantillon si > ``max_n``)."""
    _require_scipy()
    observed = pd.Series(values).dropna().to_numpy(dtype=float)
    if len(observed) < 3:
        raise HypothesisError("Shapiro-Wilk demande au moins 3 valeurs observées.")
    if np.ptp(observed) == 0:
        raise HypothesisError("Valeurs toutes identiques : normalité sans objet.")
    tested = observed
    if len(observed) > max_n:
        tested = np.random.default_rng(seed).choice(observed, size=max_n, replace=False)
    statistic, p_value = stats.shapiro(tested)
    return {
        "n": int(len(observed)),
        "n_tested": int(len(tested)),
        "W": float(statistic),
        "p": float(p_value),
        "skewness": float(stats.skew(observed)),
    }


def shapiro_table(scope: pd.DataFrame, variables: Sequence[str] = TEST_VARIABLES) -> pd.DataFrame:
    """Shapiro-Wilk par variable et par classe (succès, échec)."""
    rows = []
    for column in variables:
        if column not in scope.columns:
            continue
        for target, label in ((1, "Succès"), (0, "Échec")):
            row = {"variable": column, "groupe": label}
            try:
                row.update(shapiro_report(scope.loc[scope["target"] == target, column]))
            except HypothesisError as error:
                row["erreur"] = str(error)
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------- Kruskal-Wallis
def kruskal_report(scope: pd.DataFrame, column: str, group_col: str = "status") -> dict:
    """Kruskal-Wallis entre issues brutes, avec epsilon² = (H - k + 1) / (n - k)."""
    _require_scipy()
    groups = _groups(scope, column, group_col)
    statistic, p_value = stats.kruskal(*groups.values())
    n = sum(len(values) for values in groups.values())
    k = len(groups)
    return {
        "H": float(statistic),
        "ddl": k - 1,
        "p": float(p_value),
        "epsilon2": float(max(0.0, (statistic - k + 1) / (n - k))),
        "n": int(n),
        "medians": {status: float(np.median(values)) for status, values in groups.items()},
        "counts": {status: int(len(values)) for status, values in groups.items()},
    }


# --------------------------------------------------------------- ANOVA
def anova_report(scope: pd.DataFrame, column: str, group_col: str = "status") -> dict:
    """ANOVA à un facteur (F, eta²) et test de Levene (centre = médiane)."""
    _require_scipy()
    groups = _groups(scope, column, group_col)
    f_stat, p_value = stats.f_oneway(*groups.values())
    levene_stat, levene_p = stats.levene(*groups.values(), center="median")
    pooled = np.concatenate(list(groups.values()))
    grand_mean = pooled.mean()
    ss_between = sum(len(v) * (v.mean() - grand_mean) ** 2 for v in groups.values())
    ss_total = float(((pooled - grand_mean) ** 2).sum())
    n, k = len(pooled), len(groups)
    return {
        "F": float(f_stat),
        "ddl": (k - 1, n - k),
        "p": float(p_value),
        "eta2": float(ss_between / ss_total) if ss_total > 0 else float("nan"),
        "levene_W": float(levene_stat),
        "levene_p": float(levene_p),
        "means": {status: float(values.mean()) for status, values in groups.items()},
        "n": int(n),
    }


def run_tests(scope: pd.DataFrame, variables: Sequence[str] = TEST_VARIABLES) -> dict:
    """Tous les tests complémentaires ; un test impossible devient un message."""
    _require_scipy()
    results: dict = {"shapiro": shapiro_table(scope, variables)}
    for column in variables:
        for name, function in (("kruskal", kruskal_report), ("anova", anova_report)):
            try:
                results[f"{name}_{column}"] = function(scope, column)
            except (HypothesisError, KeyError) as error:
                results[f"{name}_{column}"] = str(error)
    return results


# ---------------------------------------------------- tableaux affichables
def _fr(value, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}".replace(".", ",")


def _p(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    value = float(value)
    if value < 1e-300:
        return "< 1e-300"
    if value < 1e-4:
        return f"{value:.3e}".replace(".", ",")
    return _fr(value, 4)


def shapiro_display(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in table.iterrows():
        if isinstance(row.get("erreur"), str):
            rows.append({"Variable": VARIABLE_LABELS.get(row["variable"], row["variable"]), "Groupe": row["groupe"],
                         "n testé": "—", "W": "—", "p-value": "—", "Asymétrie": "—", "Normale (5 %) ?": row["erreur"]})
            continue
        rows.append(
            {
                "Variable": VARIABLE_LABELS.get(row["variable"], row["variable"]),
                "Groupe": row["groupe"],
                "n testé": f"{int(row['n_tested'])} / {int(row['n'])}",
                "W": _fr(row["W"]),
                "p-value": _p(row["p"]),
                "Asymétrie": _fr(row["skewness"], 2),
                "Normale (5 %) ?": "non" if row["p"] < 0.05 else "non rejetée",
            }
        )
    return pd.DataFrame(rows)


def group_tests_display(results: dict, variables: Sequence[str] = TEST_VARIABLES) -> pd.DataFrame:
    rows = []
    for column in variables:
        label = VARIABLE_LABELS.get(column, column)
        kw, anova = results.get(f"kruskal_{column}"), results.get(f"anova_{column}")
        if isinstance(kw, dict):
            rows.append({"Variable": label, "Test": "Kruskal-Wallis", "Statistique": f"H = {_fr(kw['H'], 1)}",
                         "ddl": str(kw["ddl"]), "p-value": _p(kw["p"]), "Taille d'effet": f"ε² = {_fr(kw['epsilon2'], 3)}"})
        elif kw is not None:
            rows.append({"Variable": label, "Test": "Kruskal-Wallis", "Statistique": kw, "ddl": "—", "p-value": "—", "Taille d'effet": "—"})
        if isinstance(anova, dict):
            rows.append({"Variable": label, "Test": "ANOVA à un facteur", "Statistique": f"F = {_fr(anova['F'], 1)}",
                         "ddl": f"{anova['ddl'][0]} ; {anova['ddl'][1]}", "p-value": _p(anova["p"]),
                         "Taille d'effet": f"η² = {_fr(anova['eta2'], 3)}"})
            rows.append({"Variable": label, "Test": "Levene (variances égales)", "Statistique": f"W = {_fr(anova['levene_W'], 1)}",
                         "ddl": f"{anova['ddl'][0]} ; {anova['ddl'][1]}", "p-value": _p(anova["levene_p"]), "Taille d'effet": "—"})
    return pd.DataFrame(rows)


def medians_display(results: dict, variables: Sequence[str] = TEST_VARIABLES) -> pd.DataFrame:
    """Effectif et médiane par issue brute, pour lire le sens des différences."""
    rows = []
    for column in variables:
        kw = results.get(f"kruskal_{column}")
        if not isinstance(kw, dict):
            continue
        for status in STATUS_ORDER:
            if status in kw["medians"]:
                median = kw["medians"][status]
                shown = f"{10 ** median:,.0f} USD".replace(",", " ") if column.startswith("log10_") else _fr(median, 0)
                rows.append({"Variable": VARIABLE_LABELS.get(column, column), "Issue": STATUS_LABELS[status],
                             "Valeurs observées": kw["counts"][status], "Médiane": shown})
    return pd.DataFrame(rows)
