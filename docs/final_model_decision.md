# Choix du modèle final

> **Décision :** le modèle final de l'équipe est **XGBoost** (pipeline commun de
> prétraitement + `XGBClassifier`), exporté dans `models/final_pipeline.joblib`.
> Décision prise le 2026-11-30 en appliquant le critère fixé à l'avance par le
> protocole, avec l'accord de la coordination (SA).

## 1. Règle de décision (fixée avant les résultats)

| Élément | Valeur |
|---|---|
| Critère unique | **F1 macro moyen en validation croisée** (5 folds stratifiés, graine 42), calculé sur le train seulement |
| Pourquoi le F1 macro | les deux classes comptent autant (fermeture et succès) ; l'accuracy seule est trompeuse avec 53 % de succès |
| Rôle du jeu de test | confirmer **une seule fois** la généralisation du modèle retenu ; il ne sert jamais à choisir |
| Données | `data/raw/startup_data.csv` (sans ISR) : 13 129 lignes labellisées, train 10 503 / test 2 626 |
| Variables | `country_code`, `state_code`, `region`, `city`, `primary_category`, `founding_year` |

Le protocole complet est dans [`methodology.md`](methodology.md). Le choix selon le
critère est calculé automatiquement par `src/compare_models.py` (section
« Classement » de [`reports/models_comparison.md`](../reports/models_comparison.md)).

## 2. Une comparaison stricte : même environnement pour tous les modèles

Les résultats des modèles avaient été produits sur des machines différentes
(scikit-learn 1.6.1 pour certains modèles, version non enregistrée pour d'autres).
Avant de décider, **les huit modèles ont été réentraînés dans le même
environnement** (Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1), avec les scripts
de l'équipe et sans aucune modification de leurs grilles :

```bash
python src/train_advanced.py --run --output reports/advanced_models_results.json
python src/train_classical.py
python src/train_ensemble.py
python src/compare_models.py
```

Random Forest, SVM, l'arbre de décision, Naive Bayes et AdaBoost retrouvent
exactement leurs scores précédents. KNN (meilleur `k` = 51 au lieu de 201) et
XGBoost (`max_depth=6`, `learning_rate=0.05` au lieu de 3 et 0,1) changent très
légèrement, dans la marge de variabilité entre folds. `compare_models.py`
confirme : **protocole cohérent, versions identiques** pour toutes les sources.

## 3. Résultats

| Rang (F1 CV) | Modèle | F1 macro CV | F1 macro test | ROC-AUC test | Accuracy équilibrée test | F1 fermeture test |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **XGBoost** | **0,7023** | 0,6993 | **0,7790** | 0,6991 | 0,6599 |
| 2 | SVM | 0,6997 | 0,7012 | 0,7632 | 0,7007 | 0,6678 |
| 3 | Random Forest | 0,6984 | 0,6984 | 0,7764 | 0,6979 | 0,6700 |
| 4 | AdaBoost | 0,6937 | 0,6798 | 0,7704 | 0,6823 | 0,6186 |
| 5 | Arbre de décision | 0,6861 | 0,6872 | 0,7548 | 0,6868 | 0,6536 |
| 6 | KNN | 0,6844 | 0,6720 | 0,7492 | 0,6736 | 0,6158 |
| 7 | Naive Bayes gaussien | 0,6496 | 0,6372 | 0,6756 | 0,6376 | 0,6216 |
| — | Zero-R (plancher) | — | 0,3468 | 0,5000 | 0,5000 | 0,0000 |

Hyperparamètres retenus pour XGBoost (32 combinaisons testées en CV) :
`n_estimators=400`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`,
`colsample_bytree=1.0`.

## 4. Pourquoi XGBoost

1. **Il est premier selon le critère fixé à l'avance** (F1 macro CV 0,7023).
2. **Il a le meilleur ROC-AUC sur le test (0,779)** : c'est lui qui classe le mieux
   les startups du plus « fermeture » au plus « succès », indépendamment du seuil.
3. **Il donne une vraie probabilité** (`predict_proba`) : l'application peut afficher
   une jauge de score. Le SVM du projet ne donne qu'un score de décision
   (`probability=True` est déprécié dans scikit-learn 1.9).
4. **Sa généralisation est confirmée** : F1 macro 0,7023 en CV, 0,6993 sur le test.
5. **Le classement ne dépend pas du découpage** : avec trois autres graines de folds
   (0, 1, 2), XGBoost obtient en moyenne 0,6998 (écart-type 0,0003), devant le Random
   Forest (0,6980) et le SVM (0,6977) mesurés de la même façon (`reports/robustness.md`).
6. **Le fichier est léger** (≈ 290 Ko) : il peut être versionné, et l'application
   fonctionne dès le clonage du dépôt.

## 5. Ce que la décision ne prouve pas

- **L'écart avec le SVM (0,0026) et le Random Forest (0,0039) est faible**, plus petit
  que l'écart-type entre folds (0,0133 pour XGBoost). Les trois modèles sont
  statistiquement très proches : XGBoost est retenu parce que la règle de décision
  était fixée d'avance, pas parce qu'il serait nettement supérieur.
- Sur le test seul, le SVM a un F1 macro légèrement supérieur (0,7012 contre 0,6993).
  Choisir le SVM pour cette raison serait **utiliser le test pour sélectionner**,
  ce que le protocole interdit.
- Le rappel de la classe fermeture reste le point faible (0,611) : le modèle
  classe plus volontiers les profils ambigus du côté « succès » (479 faux positifs
  contre 297 faux négatifs sur 2 626 startups).
- Le score d'équilibre sur le train (0,749) est un peu au-dessus de la CV (0,702) :
  léger sur-ajustement, sans écart entre CV et test. Le plafond autour de 0,70
  vient surtout du peu d'information contenu dans six variables connues à la création.

## 6. Fichiers livrés

| Fichier | Contenu |
|---|---|
| `models/final_pipeline.joblib` | pipeline entraîné sur le train (prétraitement + XGBoost) |
| `models/final_pipeline.json` | métadonnées : `export_status = final_team_model`, hyperparamètres, métriques de test, effectifs |
| `notebooks/03_modeling_evaluation.ipynb` | comparaison, vérification que le modèle réentraîné redonne exactement les métriques, analyse des erreurs, du seuil et de l'importance des variables |

Régénérer le fichier (même environnement, mêmes scores à 10⁻⁶ près) :

```bash
python src/export_final_model.py --model xgboost --final
```

Le pipeline a été produit avec scikit-learn 1.9.1 et XGBoost 3.4.1. Avec d'autres
versions, l'application affiche un avertissement ; il suffit alors de relancer la
commande ci-dessus.
