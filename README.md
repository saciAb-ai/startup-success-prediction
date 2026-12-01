# Prédiction du succès des startups

Mini-projet de **Data Mining** (classification supervisée) : prédire si une startup aura un **succès** (`ipo` ou `acquired`) ou un **échec** (`closed`) à partir de caractéristiques disponibles au moment de sa création.

## Objectif

Construire, comparer et évaluer plusieurs modèles de classification selon un protocole commun, puis intégrer le modèle retenu dans une application Streamlit.

## Données

- **Jeu de données de référence (équipe)** : `data/raw/startup_data.csv`
- **Variables d’entrée (protocole)** : `country_code`, `state_code`, `region`, `city`, `primary_category`, `founding_year`
- **Cible** : `success` (1 = `ipo`/`acquired`, 0 = `closed` ; `operating` exclu)
- Ne pas ajouter d’autres fichiers CSV volumineux dans `data/raw/` (voir `.gitignore`).

Les choix de préparation, le découpage des données et le critère d’évaluation sont décrits dans [`docs/methodology.md`](docs/methodology.md).

## Installation

Testé avec **Python 3.11** (scikit-learn 1.9.1, pandas 3.1.1, numpy 2.4.6, XGBoost 3.2.0, LightGBM 4.7.0) et **Python 3.14** (pandas 3.1.0, numpy 2.5.4, XGBoost 3.4.1) : **279 tests collectés, 276 réussis et 3 ignorés** avec les dépendances complètes, modèle final rechargé avec des métriques identiques. Sans XGBoost/LightGBM, les tests du module Stacking et certains tests d'export sont automatiquement sautés. Les versions qui ont produit `models/final_pipeline.joblib` sont épinglées dans `requirements.txt`.

```bash
pip install -r requirements.txt
```

Optionnel (développement/tests) :

```bash
pip install -r requirements-dev.txt
```

## Lancer l’application Streamlit

Depuis la racine du projet, avec `src` accessible dans le `PYTHONPATH` :

**PowerShell**
```powershell
$env:PYTHONPATH = "src"
streamlit run src/app.py
```

**Bash**
```bash
export PYTHONPATH=src
streamlit run src/app.py
```

### Variables d’environnement utiles

| Variable | Rôle |
|---|---|
| `STARTUP_DATA_PATH` | Chemin explicite vers le CSV à utiliser (optionnel) |
| `STARTUP_MODEL_PATH` | Chemin vers le pipeline final à charger (optionnel) |

## Résultats et modèle final

Onze modèles ont été entraînés avec le même protocole (mêmes données, mêmes 6 variables, découpage 80/20 stratifié, graine 42, `GridSearchCV` 5 folds sur le train) et rejoués dans le même environnement. Le modèle final est choisi selon le critère fixé à l'avance : le **F1 macro en validation croisée**. La liste des candidats, elle, a été élargie en cours de projet (XGBoost/AdaBoost, puis LightGBM/ElasticNet/Stacking) ; le critère de classement n'a pas changé.

| Modèle | F1 macro CV | F1 macro test | ROC-AUC test |
|---|---:|---:|---:|
| **Stacking : RF + LightGBM + ElasticNet (modèle final)** | **0,7071** | 0,7003 | **0,7805** |
| LightGBM | 0,7031 | 0,6921 | 0,7799 |
| XGBoost | 0,7023 | 0,6993 | 0,7790 |
| Régression logistique ElasticNet | 0,7007 | 0,6958 | 0,7684 |
| SVM | 0,6997 | 0,7012 | 0,7632 |
| Random Forest | 0,6984 | 0,6984 | 0,7764 |
| AdaBoost | 0,6937 | 0,6798 | 0,7704 |
| Arbre de décision | 0,6861 | 0,6872 | 0,7548 |
| KNN | 0,6844 | 0,6720 | 0,7492 |
| Naive Bayes gaussien | 0,6496 | 0,6372 | 0,6756 |
| Zero-R (plancher) | — | 0,3468 | 0,5000 |

Le Stacking reste premier avec trois autres découpages des folds (0,7033 ± 0,0008) et a le meilleur ROC-AUC. Les tests de significativité (t-test corrigé de Nadeau-Bengio, McNemar, intervalles de confiance par bootstrap : [`reports/significance.md`](reports/significance.md)) montrent qu'**aucun écart avec les quatre suivants n'est significatif** : la décision applique le critère fixé à l'avance. Le modèle est bien calibré (Brier 0,189) et la courbe d'apprentissage plafonne vers 0,70. Ajouter toute la liste des catégories (et pas seulement la première) n'apporte qu'un gain non significatif ([`reports/experiment_categories.md`](reports/experiment_categories.md)) : le plafond vient des données disponibles à la création. Justification complète : [`docs/final_model_decision.md`](docs/final_model_decision.md) ; analyse détaillée : [`notebooks/03_modeling_evaluation.ipynb`](notebooks/03_modeling_evaluation.ipynb) et rapport [`docs/Rapport_Projet.pdf`](docs/Rapport_Projet.pdf).

Le pipeline final est versionné dans `models/final_pipeline.joblib` (≈ 5,9 Mo, scikit-learn 1.9.1, LightGBM 4.7.0) : l'application fonctionne dès le clonage. Pour le régénérer (par exemple avec d'autres versions de bibliothèques) :

```bash
python src/export_final_model.py --model stacking --final
```

Le contrat d'intégration est décrit dans [`docs/app_integration.md`](docs/app_integration.md).

## Application

`streamlit run src/app.py` ouvre quatre pages :

| Page | Contenu |
|---|---|
| Dashboard EDA | 9 onglets : vue d'ensemble, **qualité des données** (doublons, types, dates), valeurs manquantes (et selon l'issue), distributions, catégories, corrélations, géographie, **tests statistiques** (χ², Mann-Whitney, Holm, Wilson, Shapiro-Wilk, Kruskal-Wallis, ANOVA, Levene), **survie** (Kaplan-Meier selon la levée initiale, le montant total ou par tour, log-rank) ; filtres interactifs |
| Analyse de profil | formulaire, classe prédite, jauge de score, repères historiques |
| Modèles et prédictions par lot | **benchmark** des 11 modèles, matrices de confusion, **import d'un CSV et export des prédictions** |
| À propos | question, cible, limites, résultats, équipe |

### Captures

| Contrôle qualité | Tests complémentaires | Survie (Kaplan-Meier) |
|---|---|---|
| ![Qualité](docs/rapport/captures/eda_qualite.png) | ![Tests](docs/rapport/captures/eda_tests.png) | ![Survie](docs/rapport/captures/eda_survie.png) |
| **Analyse de profil** | **Benchmark des modèles** | **Prédiction par lot** |
| ![Profil](docs/rapport/captures/profil.png) | ![Benchmark](docs/rapport/captures/modeles_benchmark.png) | ![Lot](docs/rapport/captures/modeles_lot.png) |

## Reproduire les résultats

```bash
python -m pytest -q                                   # 279 tests (276 réussis, 3 ignorés)
python docs/rapport/check_sections_8_9.py             # cohérence des sections 8 et 9 du rapport
python docs/rapport/check_test_count.py               # compteurs de tests README/LaTeX à jour
python src/train_classical.py                         # Zero-R, KNN, arbre, Naive Bayes
python src/train_advanced.py --run --output reports/advanced_models_results.json
python src/train_ensemble.py                          # XGBoost, AdaBoost
python src/train_stacking.py                          # LightGBM, ElasticNet, Stacking
python src/compare_models.py                          # tableau des 11 modèles + classement
python src/compare_significance.py                    # significativité, IC bootstrap, calibration, courbe d'apprentissage
python src/experiment_categories.py                   # expérience : toute la liste des catégories
python src/export_final_model.py --model stacking --final
python docs/rapport/build.py                          # figures, tableaux et rapport PDF (pdflatex)
```

## Structure du dépôt

```text
.
├── data/        # Données (référence dans data/raw/)
├── docs/        # Méthodologie, rapport (Rapport_Projet.pdf + source LaTeX), décision du modèle final
├── models/      # Pipeline final (final_pipeline.joblib + .json)
├── notebooks/   # Analyses et expérimentations
├── reports/     # Résultats et rapports générés
├── src/         # Code source (préparation, modèles, application)
├── tests/       # Tests automatisés
├── requirements.txt
└── requirements-dev.txt
```

## Rôles de l'équipe

Chaque membre est désigné par son **code étudiant officiel** (anonymat demandé). Équipe PROJ-IASD23, chef d'équipe IASD23.

| Code | Rôle | Principales contributions |
|---|---|---|
| IASD23 | Chef d'équipe, coordination, protocole | `docs/methodology.md`, cible (`targets.py`), découpage (`splitting.py`), évaluation (`evaluation.py`), alignement du protocole |
| CS28 | Données et prétraitement | `data_loader.py`, `features.py`, `preprocessing.py`, notebook `02_preprocessing_encoding.ipynb`, protection des données |
| CS23 | Modèles classiques et ensemblistes | Zero-R, KNN, arbre de décision, Naive Bayes (`train_classical.py`), XGBoost et AdaBoost (`train_ensemble.py`) |
| RSD16 | Modèles avancés | Random Forest et SVM (`train_advanced.py`), comparaison (`compare_models.py`), export du pipeline (`export_final_model.py`), relecture des sections 8 et 9 et garde sur le modèle final (`docs/rapport/validation_RSD16.md`) |
| CS30 | EDA, tests statistiques, rapport | notebook `01_eda.ipynb`, chi-deux, Mann-Whitney, Holm, `docs/handoff_eda.md`, rapport scientifique |
| RSD17 | Application Streamlit | dashboard EDA (9 onglets dont les tests statistiques), page d'analyse de profil, intégration du modèle final |

## Documentation

- [`docs/methodology.md`](docs/methodology.md) — protocole et choix méthodologiques
- [`docs/app_integration.md`](docs/app_integration.md) — contrat d’intégration du modèle dans l’application
- [`docs/handoff_preprocessing.md`](docs/handoff_preprocessing.md) — notes de passage pour le prétraitement/pipeline
- [`docs/final_model_decision.md`](docs/final_model_decision.md) — choix et justification du modèle final
- [`docs/rapport/validation_RSD16.md`](docs/rapport/validation_RSD16.md) — fiche de relecture des sections 8 et 9
- [`docs/Rapport_Projet.pdf`](docs/Rapport_Projet.pdf) — rapport scientifique LaTeX (source : [`docs/rapport/`](docs/rapport/))
