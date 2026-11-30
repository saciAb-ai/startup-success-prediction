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

Huit modèles ont été entraînés avec le même protocole (mêmes données, mêmes 6 variables, découpage 80/20 stratifié, graine 42, `GridSearchCV` 5 folds sur le train) et rejoués dans le même environnement. Le modèle final est choisi selon le critère fixé à l'avance : le **F1 macro en validation croisée**.

| Modèle | F1 macro CV | F1 macro test | ROC-AUC test |
|---|---:|---:|---:|
| **XGBoost (modèle final)** | **0,7023** | 0,6993 | **0,7790** |
| SVM | 0,6997 | 0,7012 | 0,7632 |
| Random Forest | 0,6984 | 0,6984 | 0,7764 |
| AdaBoost | 0,6937 | 0,6798 | 0,7704 |
| Arbre de décision | 0,6861 | 0,6872 | 0,7548 |
| KNN | 0,6844 | 0,6720 | 0,7492 |
| Naive Bayes gaussien | 0,6496 | 0,6372 | 0,6756 |
| Zero-R (plancher) | — | 0,3468 | 0,5000 |

Les trois premiers sont très proches (écart inférieur à l'écart-type entre folds) : la décision applique la règle fixée d'avance. XGBoost a aussi le meilleur ROC-AUC et donne une probabilité affichée en jauge dans l'application. Justification complète : [`docs/final_model_decision.md`](docs/final_model_decision.md) ; analyse détaillée : [`notebooks/03_modeling_evaluation.ipynb`](notebooks/03_modeling_evaluation.ipynb).

Le pipeline final est versionné dans `models/final_pipeline.joblib` (≈ 290 Ko, scikit-learn 1.9.1, XGBoost 3.4.1) : la page « Analyse de profil » fonctionne dès le clonage. Pour le régénérer (par exemple avec d'autres versions de bibliothèques) :

```bash
python src/export_final_model.py --model xgboost --final
```

Le contrat d'intégration est décrit dans [`docs/app_integration.md`](docs/app_integration.md).

## Reproduire les résultats

```bash
python -m pytest -q                                   # 224 tests
python src/train_classical.py                         # Zero-R, KNN, arbre, Naive Bayes
python src/train_advanced.py --run --output reports/advanced_models_results.json
python src/train_ensemble.py                          # XGBoost, AdaBoost
python src/compare_models.py                          # tableau des 8 modèles + classement
python src/export_final_model.py --model xgboost --final
```

## Structure du dépôt

```text
.
├── data/        # Données (référence dans data/raw/)
├── docs/        # Méthodologie, rapport (Rapport_MiniProject.pdf), décision du modèle final
├── models/      # Pipeline final (final_pipeline.joblib + .json)
├── notebooks/   # Analyses et expérimentations
├── reports/     # Résultats et rapports générés
├── src/         # Code source (préparation, modèles, application)
├── tests/       # Tests automatisés
├── requirements.txt
└── requirements-dev.txt
```

## Rôles de l'équipe

Chaque membre est désigné par son **code étudiant** (anonymat demandé).

| Code | Rôle | Principales contributions |
|---|---|---|
| SA | Coordination, protocole | `docs/methodology.md`, cible (`targets.py`), découpage (`splitting.py`), évaluation (`evaluation.py`), alignement du protocole |
| TAS | Données et prétraitement | `data_loader.py`, `features.py`, `preprocessing.py`, notebook `02_preprocessing_encoding.ipynb`, protection des données |
| CS23 | Modèles classiques et ensemblistes | Zero-R, KNN, arbre de décision, Naive Bayes (`train_classical.py`), XGBoost et AdaBoost (`train_ensemble.py`) |
| BL | Modèles avancés | Random Forest et SVM (`train_advanced.py`), comparaison (`compare_models.py`), export du pipeline (`export_final_model.py`) |
| ZM / CS30 | EDA, tests statistiques, rapport | notebook `01_eda.ipynb`, chi-deux, Mann-Whitney, Holm, `docs/handoff_eda.md`, rapport scientifique |
| RSD17 | Application Streamlit | dashboard EDA (7 onglets dont les tests statistiques), page d'analyse de profil, intégration du modèle final |

## Documentation

- [`docs/methodology.md`](docs/methodology.md) — protocole et choix méthodologiques
- [`docs/app_integration.md`](docs/app_integration.md) — contrat d’intégration du modèle dans l’application
- [`docs/handoff_preprocessing.md`](docs/handoff_preprocessing.md) — notes de passage pour le prétraitement/pipeline
- [`docs/final_model_decision.md`](docs/final_model_decision.md) — choix et justification du modèle final
- [`docs/Rapport_MiniProject.pdf`](docs/Rapport_MiniProject.pdf) — rapport scientifique (source : [`docs/Rapport_Projet.md`](docs/Rapport_Projet.md))
