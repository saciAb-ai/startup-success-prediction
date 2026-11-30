# Resultats - modeles ensemble (XGBoost et AdaBoost)

## Protocole

- Donnees : `data/raw/startup_data.csv` (sans ISR), chemin explicite
- Variables : country_code, state_code, region, city, primary_category, founding_year
- Exclue : founding_month (EDA uniquement) ; aucune variable de financement
- Validation croisee : StratifiedKFold(5, shuffle=True, random_state=42)
- Critere de selection unique : `f1_macro`
- Critere secondaire (information seulement) : `balanced_accuracy`
- Decoupage : 80 / 20 stratifie, graine 42
- Pipeline partage : `build_pipeline(model, scale=False)` pour les deux modeles
- Hyperparametres choisis sur le train uniquement ; test utilise une seule fois

## Donnees

- Lignes brutes : 65403
- Lignes retenues : 13129
- Train / test : 10503 / 2626
- Part de classe 1 (train) : 53.1 %

## Resultats

| Modele | Meilleurs parametres | F1 macro (CV) | Bal. acc. (CV) | F1 macro (test) | Bal. acc. (test) | Accuracy (test) | ROC-AUC (test) | Duree (s) |
|---|---|---|---|---|---|---|---|---|
| xgboost | colsample_bytree=1.0, learning_rate=0.05, max_depth=6, n_estimators=400, subsample=0.8 | 0.7023 +/- 0.0133 | 0.7019 +/- 0.0132 | 0.6993 | 0.6991 | 0.7045 | 0.7790 | 62.2 |
| adaboost | estimator__max_depth=3, learning_rate=0.5, n_estimators=200 | 0.6937 +/- 0.0114 | 0.6949 +/- 0.0112 | 0.6798 | 0.6823 | 0.6915 | 0.7704 | 679.5 |

## Comparaison

- Meilleur des deux modeles ensemble implements par CS23 (XGBoost et AdaBoost) en CV (f1_macro) : **xgboost**
- Meilleur des deux modeles ensemble implements par CS23 sur le test (F1 macro) : **xgboost**
- Precision apres relecture (2026-11-30) : ce classement est limite aux deux modeles de CS23. Dans le benchmark general des 11 modeles (`docs/rapport/tables/benchmark.tex`, section 8 du rapport), LightGBM (0,7031) et le Stacking (0,7071) devancent XGBoost (0,7023) en validation croisee ; sur le test, seul le Stacking (0,7003) depasse XGBoost (0,6993). Le modele final retenu pour le projet reste le Stacking (section 9).

### Mise en perspective (modeles classiques de CS23)

| Modele | F1 macro (CV) | F1 macro (test) | ROC-AUC (test) |
|---|---|---|---|
| zero_r | - | 0.3468 | 0.5000 |
| knn | 0.6844 | 0.6720 | 0.7492 |
| decision_tree | 0.6861 | 0.6872 | 0.7548 |
| naive_bayes | 0.6496 | 0.6372 | 0.6756 |

## Versions

- python : 3.14.10
- numpy : 2.5.4
- pandas : 3.1.0
- scikit-learn : 1.9.1
- joblib : 1.6.0
- xgboost : 3.4.1

## Rappel methodologique

- Les hyperparametres sont choisis uniquement sur le train, en CV 5 folds.
- Le jeu de test n'est utilise qu'une seule fois, apres la CV.
- Le preprocesseur est ajuste dans chaque fold : aucune fuite de donnees.
- Ces scores mesurent la discrimination sur un jeu de donnees historique ; ils ne constituent pas une promesse de succes futur.
