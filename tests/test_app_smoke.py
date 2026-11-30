"""Tests de fumée de l'application Streamlit (AppTest), sur données synthétiques.

Ils exécutent réellement src/app.py : chaque page doit s'afficher sans
exception, avec et sans modèle final.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "app.py"
PAGE_PREDICTION = "Analyse de profil"


@pytest.fixture
def dataset_csv(tmp_path, raw_frame, monkeypatch):
    """Faux CSV Kaggle, transmis à l'application par STARTUP_DATA_PATH."""
    path = tmp_path / "startups.csv"
    raw_frame.to_csv(path, index=False)
    monkeypatch.setenv("STARTUP_DATA_PATH", str(path))
    return path


def _run_app(page: str | None = None) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    if page is not None:
        # Navigation par l'état de session (clé du menu) : fonctionne avec toutes les
        # versions de Streamlit ; ``radio.set_value`` échoue avec AppTest 1.45.
        app.session_state["nav_page"] = page
    app.run()
    return app


def test_eda_dashboard(dataset_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = _run_app()
    assert not app.exception
    assert any("EDA" in title.value for title in app.title)
    assert any("Tests statistiques" in tab.label for tab in app.tabs)
    assert any("Qualité des données" in tab.label for tab in app.tabs)
    assert any("Survie" in tab.label for tab in app.tabs)
    assert any("Périmètre :" in caption.value for caption in app.caption)
    markdown = " ".join(element.value for element in app.markdown)
    assert "Manquants selon l'issue" in markdown
    assert "intervalles de confiance" in markdown


def test_eda_wilson_section_by_sector(dataset_csv, tmp_path, monkeypatch):
    """Phase 2 : bascule sur le secteur, avec un seuil bas pour les petites données."""
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    app.session_state["eda_wilson_by"] = "Secteur principal"
    app.session_state["eda_wilson_min"] = 30
    app.run()
    assert not app.exception
    assert any("IC 95 % (Wilson)" in str(frame.value.columns.tolist()) for frame in app.dataframe)


def test_eda_statistical_tests_empty_selection(dataset_csv, tmp_path, monkeypatch):
    """Une sélection sans issue connue affiche un message, pas de test ni d'exception."""
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    app.session_state["eda_issues"] = ["Exclu (operating)"]
    app.run()
    assert not app.exception
    assert any("Aucune startup avec une issue connue" in info.value for info in app.info)


def test_profile_page_without_model(dataset_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = _run_app(PAGE_PREDICTION)
    assert not app.exception
    assert any("Aucun modèle final" in warning.value for warning in app.warning)


def test_profile_page_with_model(dataset_csv, tmp_path, monkeypatch, dummy_pipeline):
    model_file = tmp_path / "final_pipeline.joblib"
    joblib.dump(dummy_pipeline, model_file)
    model_file.with_suffix(".json").write_text(json.dumps({"model_name": "Pipeline de test"}), encoding="utf-8")
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(model_file))

    app = _run_app(PAGE_PREDICTION)
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric) >= 2


@pytest.mark.parametrize(
    ("status", "expected"),
    [("final_team_model", "Modèle final retenu"), ("candidate_not_validated", "candidat")],
)
def test_profile_page_shows_the_model_status(dataset_csv, tmp_path, monkeypatch, dummy_pipeline, status, expected):
    model_file = tmp_path / "final_pipeline.joblib"
    joblib.dump(dummy_pipeline, model_file)
    model_file.with_suffix(".json").write_text(
        json.dumps({"model_name": "Pipeline de test", "export_status": status}), encoding="utf-8"
    )
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(model_file))

    app = _run_app(PAGE_PREDICTION)
    assert not app.exception
    texts = [element.value for element in (*app.caption, *app.warning)]
    assert any(expected in text for text in texts)


def test_about_page_shows_results_and_team(dataset_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = _run_app("À propos")
    assert not app.exception
    columns = [frame.value.columns.tolist() for frame in app.dataframe]
    assert ["Code étudiant", "Rôle"] in columns
    assert any("F1 macro (CV)" in cols for cols in columns)


def test_eda_shows_complementary_hypothesis_tests(dataset_csv, tmp_path, monkeypatch):
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(tmp_path / "absent.joblib"))
    app = _run_app()
    assert not app.exception
    markdown = " ".join(element.value for element in app.markdown)
    assert "Kruskal-Wallis" in markdown and "Shapiro-Wilk" in markdown


def test_models_page_benchmark_and_batch_template(dataset_csv, tmp_path, monkeypatch, dummy_pipeline):
    model_file = tmp_path / "final_pipeline.joblib"
    joblib.dump(dummy_pipeline, model_file)
    monkeypatch.setenv("STARTUP_MODEL_PATH", str(model_file))
    app = _run_app("Modèles et prédictions par lot")
    assert not app.exception
    assert any("Benchmark" in tab.label for tab in app.tabs)
    assert any("F1 macro (CV)" in frame.value.columns.tolist() for frame in app.dataframe)
