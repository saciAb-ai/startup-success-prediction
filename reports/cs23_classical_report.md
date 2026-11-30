# Resultats - modeles classiques (Zero-R, KNN, Decision Tree, Naive Bayes)

## Protocole

- Donnees : `data/raw/startup_data.csv` (sans ISR), chemin explicite via `data_loader.load_raw`
- Variables : country_code, state_code, region, city, primary_category, founding_year
- Exclues : founding_month (EDA uniquement) ; aucune variable de financement
- Validation croisee : `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Critere de selection unique : `f1_macro` (aligne sur `train_advanced.py`)
- Critere secondaire (information seulement) : `balanced_accuracy`
- Decoupage : 80 / 20 stratifie, `random_state=42`
- Pipeline partage : `build_pipeline(model, scale=...)` ; `scale=True` pour KNN, `scale=False` pour Zero-R, Decision Tree et Naive Bayes

## Donnees

- Lignes brutes : 65 403
- Lignes retenues : 13 129
- Train / test : 10 503 / 2 626
- Part de classe 1 (train) : 53.1 %

## Resultats

| Modele | Meilleurs parametres | F1 macro (CV) | Bal. acc. (CV) | F1 macro (test) | Bal. acc. (test) | Accuracy (test) | ROC-AUC (test) | Duree (s) |
|---|---|---|---|---|---|---|---|---|
| Zero-R | - (aucun reglage) | - | - | 0.3468 | 0.5000 | 0.5308 | 0.5000 | - |
| KNN | n_neighbors=51, weights=uniform | 0.6844 +/- 0.0135 | 0.6821 +/- 0.0138 | 0.6720 | 0.6736 | 0.6816 | 0.7492 | 18.4 |
| Decision Tree | criterion=gini, max_depth=20, min_samples_split=2, min_samples_leaf=10, class_weight=balanced | 0.6861 +/- 0.0139 | 0.6859 +/- 0.0137 | 0.6872 | 0.6868 | 0.6908 | 0.7548 | 249.1 |
| Naive Bayes | var_smoothing=1e-05 | 0.6496 +/- 0.0104 | 0.6501 +/- 0.0101 | 0.6372 | 0.6376 | 0.6379 | 0.6756 | 3.6 |

## Matrices de confusion (test)

| Modele | TN | FP | FN | TP |
|---|---|---|---|---|
| Zero-R | 0 | 1232 | 0 | 1394 |
| KNN | 670 | 562 | 274 | 1120 |
| Decision Tree | 766 | 466 | 346 | 1048 |
| Naive Bayes | 781 | 451 | 500 | 894 |

## Versions

- Python : 3.14.10
- numpy : 2.5.4
- pandas : 3.1.0
- scikit-learn : 1.9.1
- joblib : 1.6.0

Resultats rejoues le 2026-11-30 dans le meme environnement que les modeles avances et ensemblistes, pour une comparaison stricte. Seul KNN change : avec ces versions, `n_neighbors=51` devance de tres peu `n_neighbors=201` en CV (F1 macro 0.6844 ; ancien passage 0.6847 avec k=201), un ecart bien inferieur a l'ecart-type entre folds (0.0135). Les autres modeles sont identiques au precedent passage (scikit-learn 1.6.1).

## Rappel methodologique

- Relecture CS23 (2026-11-30) : les quatre modeles, leurs hyperparametres et leurs matrices de confusion ci-dessus concordent avec `docs/rapport/tables/benchmark.tex`, `hyperparametres.tex` et `confusions.tex` (KNN : `n_neighbors=51` apres le rejeu dans l'environnement unique).
- Les hyperparametres sont choisis uniquement sur le train, en CV 5 folds.
- Le jeu de test n'est utilise qu'une seule fois, apres la CV, pour l'evaluation finale.
- Le preprocesseur est ajuste dans chaque fold : aucune fuite de donnees.
- Zero-R n'a pas d'hyperparametre : il predit toujours la classe majoritaire du train et sert de plancher de reference.
- Les metriques publiees dans les PR #10 a #12 (13 334 lignes) sont remplacees par celles-ci, calculees sur `data/raw/startup_data.csv` sans ISR.
- Ces scores mesurent la discrimination sur un jeu de donnees historique ; ils ne constituent pas une promesse de succes futur.
