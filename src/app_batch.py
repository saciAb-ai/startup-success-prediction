"""Prédiction par lot (import d'un CSV, export des prédictions), sans Streamlit.

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

Deux formats d'entrée sont acceptés :

1. **format modèle** : les six colonnes du protocole
   (``features.FEATURE_COLUMNS``), une startup par ligne ;
2. **format Crunchbase brut** : les colonnes du CSV Kaggle (``category_list``,
   ``founded_at``, ``country_code``…). Les variables sont alors construites par
   ``features.build_features``, exactement comme à l'entraînement.

Si le fichier contient aussi ``status`` (``ipo``/``acquired``/``closed``), les
prédictions sont comparées aux issues réelles (métriques d'évaluation).
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

import features
from evaluation import evaluate_classifier

MAX_ROWS = 100_000
RAW_REQUIRED = ("category_list", "founded_at")
ID_COLUMNS = ("permalink", "name", "id")
LABELS = {1: "Profil proche d'une sortie réussie (IPO / acquisition)", 0: "Profil proche d'une fermeture"}
TEMPLATE_ROWS = (
    {"country_code": "USA", "state_code": "CA", "region": "SF Bay Area", "city": "San Francisco",
     "primary_category": "Enterprise Software", "founding_year": 2004},
    {"country_code": "GBR", "state_code": "", "region": "London", "city": "London",
     "primary_category": "Apps", "founding_year": 2012},
    {"country_code": "", "state_code": "", "region": "", "city": "",
     "primary_category": "Biotechnology", "founding_year": ""},
)


class BatchError(ValueError):
    """Fichier inutilisable (message affichable)."""


def template_csv() -> bytes:
    """Petit CSV d'exemple au format modèle (une ligne avec des champs vides)."""
    return pd.DataFrame(list(TEMPLATE_ROWS), columns=list(features.FEATURE_COLUMNS)).to_csv(index=False).encode("utf-8")


def read_csv(content: bytes) -> pd.DataFrame:
    """Lit un CSV (séparateur virgule ou point-virgule, UTF-8 avec ou sans BOM)."""
    if not content:
        raise BatchError("Le fichier est vide.")
    text = content.decode("utf-8-sig", errors="replace")
    sample = text[:2000]
    separator = ";" if sample.count(";") > sample.count(",") else ","
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, ValueError) as error:
        raise BatchError(f"CSV illisible : {error}") from error
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise BatchError("Le fichier ne contient aucune ligne.")
    if len(frame) > MAX_ROWS:
        raise BatchError(f"Trop de lignes ({len(frame)}) : {MAX_ROWS} au maximum.")
    return frame


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Même nettoyage que le formulaire : textes vides → manquants, année → nombre."""
    X = pd.DataFrame(index=frame.index)
    for column in features.CATEGORICAL_FEATURES:
        values = frame[column].astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
        values = values.replace({"": np.nan, "-": np.nan}).astype("object")
        # pd.NA (colonnes « string » de pandas 2) -> np.nan, seule valeur manquante comprise par scikit-learn.
        X[column] = values.where(values.notna(), np.nan)
    for column in features.NUMERIC_FEATURES:
        X[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return X.loc[:, list(features.FEATURE_COLUMNS)]


def prepare_batch(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Matrice d'entrée du modèle et format détecté (« modèle » ou « Crunchbase brut »)."""
    columns = set(frame.columns)
    if set(features.FEATURE_COLUMNS) <= columns:
        return _clean(frame), "modèle"
    if set(RAW_REQUIRED) <= columns:
        raw = frame.copy()
        for column in ("country_code", "state_code", "region", "city", "status", "funding_total_usd"):
            if column not in raw.columns:
                raw[column] = ""
        raw = raw.replace({"": np.nan})
        built = features.build_features(raw, max_year=2026)
        return _clean(built), "Crunchbase brut"
    missing = sorted(set(features.FEATURE_COLUMNS) - columns)
    raise BatchError(
        "Colonnes manquantes : " + ", ".join(missing) + ". Utilise le modèle de CSV (six colonnes) "
        "ou un extrait du CSV Crunchbase (avec category_list et founded_at)."
    )


def predict_batch(pipeline: Any, X: pd.DataFrame, source: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prédictions ligne par ligne : classe, libellé, score de succès (si disponible)."""
    predicted = np.asarray(pipeline.predict(X)).astype(int)
    result = pd.DataFrame(index=X.index)
    if source is not None:
        for column in ID_COLUMNS:
            if column in source.columns:
                result[column] = source[column]
    result = result.join(X)
    if hasattr(pipeline, "predict_proba"):
        result["score_succès"] = np.round(pipeline.predict_proba(X)[:, 1], 4)
    result["classe_prédite"] = predicted
    result["prédiction"] = [LABELS[value] for value in predicted]
    result["champs_inconnus"] = X.isna().sum(axis=1).astype(int)
    return result.reset_index(drop=True)


def true_target(source: pd.DataFrame) -> pd.Series | None:
    """Issue réelle (1/0) si le fichier contient ``status`` ou ``target`` ; sinon None."""
    if "target" in source.columns:
        values = pd.to_numeric(source["target"], errors="coerce")
    elif "status" in source.columns:
        values = source["status"].str.strip().str.lower().map({"ipo": 1, "acquired": 1, "closed": 0})
    else:
        return None
    return values if values.notna().any() else None


def evaluate_batch(pipeline: Any, X: pd.DataFrame, target: pd.Series) -> dict | None:
    """Métriques sur les lignes dont l'issue est connue (au moins une de chaque classe)."""
    known = target.notna().to_numpy()
    y = target[known].astype(int)
    if y.nunique() < 2:
        return None
    return {**evaluate_classifier(pipeline, X.loc[known], y), "n": int(known.sum())}


def to_csv(predictions: pd.DataFrame) -> bytes:
    return predictions.to_csv(index=False).encode("utf-8")
