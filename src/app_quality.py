"""Contrôle qualité des données pour le dashboard (aucune dépendance à Streamlit).

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

Premier volet demandé par l'évaluation : détecter les doublons, vérifier les
types et les formats, contrôler la cohérence des dates. Les valeurs manquantes
ont leur propre onglet. Rien n'est corrigé ici : le module décrit seulement ;
les corrections (années hors plage → manquantes, « - » → manquant) sont faites
par ``features.build_features`` et ``app_data.build_eda_frame``.
"""

from __future__ import annotations

import pandas as pd

DATE_COLUMNS = ("founded_at", "first_funding_at", "last_funding_at")

# Type attendu après préparation, et traitement appliqué par la chaîne de l'équipe.
EXPECTED_TYPES = {
    "permalink": ("texte (identifiant)", "clé unique de la startup"),
    "name": ("texte", "aucun"),
    "homepage_url": ("texte (URL)", "aucun"),
    "category_list": ("texte (liste « a|b|c »)", "1re catégorie → primary_category"),
    "funding_total_usd": ("nombre (USD)", "« - » → manquant, puis conversion numérique"),
    "status": ("catégorie (4 valeurs)", "→ cible : ipo/acquired = 1, closed = 0, operating exclu"),
    "country_code": ("catégorie (code ISO-3)", "aucun"),
    "state_code": ("catégorie", "aucun"),
    "region": ("catégorie", "aucun"),
    "city": ("catégorie", "aucun"),
    "funding_rounds": ("entier ≥ 1", "aucun"),
    "founded_at": ("date AAAA-MM-JJ", "→ founding_year ; année < 1900 ou > 2026 → manquante"),
    "first_funding_at": ("date AAAA-MM-JJ", "descriptif seulement (interdit en entrée)"),
    "last_funding_at": ("date AAAA-MM-JJ", "descriptif seulement (interdit en entrée)"),
}


def duplicates_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Nombre de lignes en double selon quatre définitions, de la plus stricte à la plus large."""
    checks = []
    original = [column for column in EXPECTED_TYPES if column in frame.columns]
    if original:
        checks.append(("Lignes entièrement identiques", int(frame.duplicated(subset=original).sum()),
                       "vrai doublon : à supprimer"))
    if "permalink" in frame.columns:
        checks.append(("Même identifiant (permalink)", int(frame["permalink"].dropna().duplicated().sum()),
                       "l'identifiant Crunchbase doit être unique"))
    if {"name", "homepage_url"} <= set(frame.columns):
        checks.append(("Même nom et même site web", int(frame.duplicated(subset=["name", "homepage_url"]).sum()),
                       "doublon probable, à vérifier"))
    if "name" in frame.columns:
        checks.append(("Même nom seulement", int(frame["name"].dropna().duplicated().sum()),
                       "souvent des homonymes : pas un doublon"))
    table = pd.DataFrame(checks, columns=["contrôle", "lignes_en_double", "lecture"])
    table["part_%"] = 100 * table["lignes_en_double"] / max(len(frame), 1)
    return table


def types_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Type stocké, type attendu, nombre de valeurs distinctes et traitement de chaque colonne d'origine."""
    rows = []
    for column, (expected, treatment) in EXPECTED_TYPES.items():
        if column not in frame.columns:
            continue
        series = frame[column]
        example = series.dropna()
        rows.append(
            {
                "colonne": column,
                "type stocké": str(series.dtype),
                "type attendu": expected,
                "valeurs distinctes": int(series.nunique(dropna=True)),
                "exemple": str(example.iloc[0])[:40] if not example.empty else "—",
                "traitement": treatment,
            }
        )
    return pd.DataFrame(rows)


def date_checks(frame: pd.DataFrame, min_year: int = 1900, max_year: int = 2026) -> pd.DataFrame:
    """Dates illisibles, hors plage et incohérentes entre elles."""
    rows = []
    parsed = {}
    for column in DATE_COLUMNS:
        if column not in frame.columns:
            continue
        raw = frame[column]
        dates = pd.to_datetime(raw, errors="coerce", format="%Y-%m-%d")
        parsed[column] = dates
        filled = raw.notna()
        rows.append((f"{column} : renseignée mais illisible", int((filled & dates.isna()).sum())))
        years = dates.dt.year
        rows.append((f"{column} : année hors [{min_year} ; {max_year}]",
                     int(((years < min_year) | (years > max_year)).sum())))
    if {"first_funding_at", "last_funding_at"} <= parsed.keys():
        rows.append(("Dernier financement avant le premier",
                     int((parsed["last_funding_at"] < parsed["first_funding_at"]).sum())))
    if {"founded_at", "first_funding_at"} <= parsed.keys():
        rows.append(("Premier financement avant la création",
                     int((parsed["first_funding_at"] < parsed["founded_at"]).sum())))
    table = pd.DataFrame(rows, columns=["contrôle", "lignes"])
    table["part_%"] = 100 * table["lignes"] / max(len(frame), 1)
    return table


def value_checks(frame: pd.DataFrame) -> pd.DataFrame:
    """Valeurs impossibles sur les colonnes numériques et la cible."""
    rows = []
    if "funding_total_usd" in frame.columns:
        funding = pd.to_numeric(frame["funding_total_usd"], errors="coerce")
        rows.append(("Financement ≤ 0", int((funding <= 0).sum())))
    if "funding_rounds" in frame.columns:
        rounds = pd.to_numeric(frame["funding_rounds"], errors="coerce")
        rows.append(("Nombre de tours < 1 ou non entier", int(((rounds < 1) | (rounds % 1 != 0)).sum())))
    if "status" in frame.columns:
        known = {"operating", "acquired", "closed", "ipo"}
        rows.append(("Statut inconnu (hors des 4 valeurs)", int((~frame["status"].isin(known) & frame["status"].notna()).sum())))
    table = pd.DataFrame(rows, columns=["contrôle", "lignes"])
    table["part_%"] = 100 * table["lignes"] / max(len(frame), 1)
    return table
