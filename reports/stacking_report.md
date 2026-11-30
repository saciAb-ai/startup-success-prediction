# Resultats - Stacking (Random Forest + LightGBM + regression logistique ElasticNet)

## Protocole

- Memes donnees, memes 6 variables, meme decoupage 80/20 (graine 42) que les autres modeles.
- LightGBM et ElasticNet : `GridSearchCV` 5 folds, critere `f1_macro`, train seulement.
- Random Forest : hyperparametres de `train_advanced.py`.
- Stacking : predictions de niveau 1 par CV interne (5 folds), meta-modele regression logistique ;
  score de selection = F1 macro en CV externe (5 folds, graine 42). Test utilise une seule fois.

## Resultats

| Modele | F1 macro (CV) | F1 macro (test) | Bal. acc. (test) | ROC-AUC (test) | Bal. acc. (train) |
|---|---|---|---|---|---|
| LightGBM | 0.7031 +/- 0.0132 | 0.6921 | 0.6919 | 0.7799 | 0.7332 |
| Régression logistique ElasticNet | 0.7007 +/- 0.0132 | 0.6958 | 0.6963 | 0.7684 | 0.7051 |
| Stacking (RF + LightGBM + ElasticNet) | 0.7071 +/- 0.0148 | 0.7003 | 0.7000 | 0.7805 | 0.7392 |

## Hyperparametres retenus

- LightGBM : `{"learning_rate": 0.03, "min_child_samples": 50, "n_estimators": 400, "num_leaves": 31}`
- Régression logistique ElasticNet : `{"C": 0.1, "l1_ratio": 0.5}`
- Stacking (RF + LightGBM + ElasticNet) : `{"random_forest": {"max_depth": null, "min_samples_leaf": 2, "n_estimators": 200}, "lightgbm": {"learning_rate": 0.03, "min_child_samples": 50, "n_estimators": 400, "num_leaves": 31}, "logreg_elasticnet": {"C": 0.1, "l1_ratio": 0.5}}`

## Poids du meta-modele

Coefficients de la regression logistique de niveau 2 (sur la probabilite de succes de chaque modele) :

- random_forest : 1.254
- lightgbm : 1.820
- elasticnet : 2.089

## Stabilite selon la graine des folds

CV 5 folds rejouee avec les graines 0, 1, 2 (train seulement), comme `reports/robustness.md` :
moyenne 0.7033, ecart-type 0.0008, min 0.7025, max 0.7044
(graines : 0.7032, 0.7044, 0.7025).

## Versions

- python : 3.14.10
- numpy : 2.5.4
- pandas : 3.1.0
- scikit-learn : 1.9.1
- joblib : 1.6.0
- lightgbm : 4.7.0
