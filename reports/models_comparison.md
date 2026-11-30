# Comparaison des 11 modeles — protocole commun

> **Classement selon le critere unique du protocole : F1 macro en validation croisee (5 folds, train seulement).** Le score de test ne sert pas a choisir. Decision finale et justification : `docs/final_model_decision.md`.

> Genere par `src/compare_models.py` le 2026-11-30T10:40:26+00:00.

## 1. Protocole

| Element | Valeur |
|---|---|
| CSV | `data/raw/startup_data.csv` |
| Variables | country_code, state_code, region, city, primary_category, founding_year |
| Exclues | founding_month |
| Critere CV | `f1_macro` |
| Folds | 5 |
| Graine | 42 |

| Effectif | Valeur |
|---|---|
| Lignes brutes | 65403 |
| Lignes retenues | 13129 |
| Train / test | 10503 / 2626 |
| Part classe 1 (train) | 0,5307 |

## 2. Performances

| Modele | Famille | F1 macro CV | F1 macro test | ROC-AUC | Accuracy | Accuracy equilibree | Precision macro | Rappel macro |
|---|---|---|---|---|---|---|---|---|
| Zero-R | classiques | — | 0,3468 | 0,5000 | 0,5308 | 0,5000 | 0,2654 | 0,5000 |
| KNN | classiques | 0,6844 | 0,6720 | 0,7492 | 0,6816 | 0,6736 | 0,6878 | 0,6736 |
| Decision Tree | classiques | 0,6861 | 0,6872 | 0,7548 | 0,6908 | 0,6868 | 0,6905 | 0,6868 |
| Gaussian Naive Bayes | classiques | 0,6496 | 0,6372 | 0,6756 | 0,6379 | 0,6376 | 0,6372 | 0,6376 |
| Random Forest | avances | 0,6984 | 0,6984 | 0,7764 | 0,7011 | 0,6979 | 0,7004 | 0,6979 |
| SVM | avances | 0,6997 | 0,7012 | 0,7632 | 0,7049 | 0,7007 | 0,7052 | 0,7007 |
| XGBoost | ensemblistes | 0,7023 | 0,6993 | 0,7790 | 0,7045 | 0,6991 | 0,7066 | 0,6991 |
| AdaBoost | ensemblistes | 0,6937 | 0,6798 | 0,7704 | 0,6915 | 0,6823 | 0,7025 | 0,6823 |
| LightGBM | ensemblistes | 0,7031 | 0,6921 | 0,7799 | 0,6969 | 0,6919 | 0,6980 | 0,6919 |
| Reg. logistique ElasticNet | lineaires | 0,7007 | 0,6958 | 0,7684 | 0,7034 | 0,6963 | 0,7090 | 0,6963 |
| Stacking (RF + LightGBM + ElasticNet) | stacking | 0,7071 | 0,7003 | 0,7805 | 0,7053 | 0,7000 | 0,7071 | 0,7000 |

### Metriques de la classe 0 (fermeture)

| Modele | Precision | Rappel | F1 |
|---|---|---|---|
| Zero-R | 0,0000 | 0,0000 | 0,0000 |
| KNN | 0,7097 | 0,5438 | 0,6158 |
| Decision Tree | 0,6888 | 0,6218 | 0,6536 |
| Gaussian Naive Bayes | 0,6097 | 0,6339 | 0,6216 |
| Random Forest | 0,6949 | 0,6469 | 0,6700 |
| SVM | 0,7075 | 0,6323 | 0,6678 |
| XGBoost | 0,7171 | 0,6112 | 0,6599 |
| AdaBoost | 0,7365 | 0,5333 | 0,6186 |
| LightGBM | 0,7041 | 0,6104 | 0,6539 |
| Reg. logistique ElasticNet | 0,7314 | 0,5812 | 0,6477 |
| Stacking (RF + LightGBM + ElasticNet) | 0,7164 | 0,6153 | 0,6620 |

### Matrices de confusion (lignes = reel, colonnes = predit)

| Modele | 0 / 0 | 0 / 1 | 1 / 0 | 1 / 1 |
|---|---|---|---|---|
| Zero-R | 0 | 1232 | 0 | 1394 |
| KNN | 670 | 562 | 274 | 1120 |
| Decision Tree | 766 | 466 | 346 | 1048 |
| Gaussian Naive Bayes | 781 | 451 | 500 | 894 |
| Random Forest | 797 | 435 | 350 | 1044 |
| SVM | 779 | 453 | 322 | 1072 |
| XGBoost | 753 | 479 | 297 | 1097 |
| AdaBoost | 657 | 575 | 235 | 1159 |
| LightGBM | 752 | 480 | 316 | 1078 |
| Reg. logistique ElasticNet | 716 | 516 | 263 | 1131 |
| Stacking (RF + LightGBM + ElasticNet) | 758 | 474 | 300 | 1094 |

## 3. Versions

| Bibliotheque | Classiques | Avances | Ensemblistes | Stacking |
|---|---|---|---|---|
| python | 3.14.10 | 3.14.10 | 3.14.10 | 3.14.10 |
| numpy | 2.5.4 | 2.5.4 | 2.5.4 | 2.5.4 |
| pandas | 3.1.0 | 3.1.0 | 3.1.0 | 3.1.0 |
| scikit-learn | 1.9.1 | 1.9.1 | 1.9.1 | 1.9.1 |
| joblib | 1.6.0 | 1.6.0 | 1.6.0 | 1.6.0 |
| xgboost | — | — | 3.4.1 | — |
| lightgbm | — | — | — | 4.7.0 |

## 4. Classement (critere unique : F1 macro CV)

| Rang | Modele | F1 macro CV | Ecart-type CV |
|---|---|---|---|
| 1 | Stacking (RF + LightGBM + ElasticNet) | 0,7071 | 0,0148 |
| 2 | LightGBM | 0,7031 | 0,0132 |
| 3 | XGBoost | 0,7023 | 0,0133 |
| 4 | Reg. logistique ElasticNet | 0,7007 | 0,0132 |
| 5 | SVM | 0,6997 | — |
| 6 | Random Forest | 0,6984 | — |
| 7 | AdaBoost | 0,6937 | 0,0114 |
| 8 | Decision Tree | 0,6861 | 0,0139 |
| 9 | KNN | 0,6844 | 0,0135 |
| 10 | Gaussian Naive Bayes | 0,6496 | 0,0104 |

Meilleur modele selon le critere : **Stacking (RF + LightGBM + ElasticNet)** (F1 macro CV 0,7071, ecart avec le deuxieme 0,0040).

Les ecarts entre les meilleurs modeles sont faibles (de l'ordre de l'ecart-type entre folds) : le classement est un critere de decision fixe a l'avance, pas une preuve de superiorite significative.

Regeneration :

```bash
python src/compare_models.py
```
