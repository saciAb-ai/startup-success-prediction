# Choix du modèle final

> **Décision :** le modèle final de l'équipe est le **méta-modèle Stacking**
> (Random Forest + LightGBM + régression logistique ElasticNet, combinés par une
> régression logistique), exporté dans `models/final_pipeline.joblib`.
> Décision d'équipe du 2026-11-30, appliquant le critère de classement défini par
> le protocole (F1 macro en validation croisée).

## 1. Critère de décision (fixé avant les résultats)

| Élément | Valeur |
|---|---|
| Critère unique | **F1 macro moyen en validation croisée** (5 folds stratifiés, graine 42), calculé sur le train seulement |
| Pourquoi le F1 macro | les deux classes comptent autant (fermeture et succès) ; l'accuracy seule est trompeuse avec 53 % de succès |
| Rôle du jeu de test | confirmer **une seule fois** la généralisation du modèle retenu ; il ne sert jamais à choisir |
| Données | `data/raw/startup_data.csv` (sans ISR) : 13 129 lignes labellisées, train 10 503 / test 2 626 |
| Variables | `country_code`, `state_code`, `region`, `city`, `primary_category`, `founding_year` |
| Liste des candidats | **élargie en cours de projet** : 8 modèles (6 imposés + XGBoost et AdaBoost), puis LightGBM, régression ElasticNet et Stacking. Le **critère de classement**, lui, n'a pas changé. |

Le classement est calculé par `src/compare_models.py` (section « Classement » de
[`reports/models_comparison.md`](../reports/models_comparison.md)).

## 2. Historique : de XGBoost au Stacking

1. **Comparaison stricte (30/11, matin).** Les 8 premiers modèles (6 imposés + XGBoost et AdaBoost) ont été
   rejoués dans un environnement unique ; XGBoost était premier (F1 macro CV 0,7023) et avait été exporté.
2. **Retour du professeur.** Parmi les approfondissements, il suggère d'évaluer l'apport d'un
   `VotingClassifier` ou `StackingClassifier` combinant Random Forest et Gradient Boosting.
   L'équipe a retenu un Stacking **Random Forest + LightGBM + ElasticNet** et l'a ajouté
   (`src/train_stacking.py`) avec **exactement le même protocole** ; LightGBM et la régression
   ElasticNet sont des choix d'équipe, pas une prescription du professeur.
3. **Application du critère.** Le Stacking obtient le meilleur F1 macro en validation croisée : selon le critère fixé
   à l'avance (le critère, pas la liste des candidats), il devient le modèle final. XGBoost reste disponible (`--model xgboost`).

Environnement commun à toutes les sources : Python 3.14, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4,
XGBoost 3.4.1, LightGBM 4.7.0.

## 3. Résultats (11 modèles)

| Rang (F1 CV) | Modèle | F1 macro CV | F1 macro test | ROC-AUC test | Acc. équilibrée test |
|---:|---|---:|---:|---:|---:|
| 1 | **Stacking (RF + LightGBM + ElasticNet)** | **0,7071** | 0,7003 | **0,7805** | 0,7000 |
| 2 | LightGBM | 0,7031 | 0,6921 | 0,7799 | 0,6919 |
| 3 | XGBoost | 0,7023 | 0,6993 | 0,7790 | 0,6991 |
| 4 | Régression logistique ElasticNet | 0,7007 | 0,6958 | 0,7684 | 0,6963 |
| 5 | SVM | 0,6997 | 0,7012 | 0,7632 | 0,7007 |
| 6 | Random Forest | 0,6984 | 0,6984 | 0,7764 | 0,6979 |
| 7 | AdaBoost | 0,6937 | 0,6798 | 0,7704 | 0,6823 |
| 8 | Arbre de décision | 0,6861 | 0,6872 | 0,7548 | 0,6868 |
| 9 | KNN | 0,6844 | 0,6720 | 0,7492 | 0,6736 |
| 10 | Naive Bayes gaussien | 0,6496 | 0,6372 | 0,6756 | 0,6376 |
| — | Zero-R (plancher) | — | 0,3468 | 0,5000 | 0,5000 |

Composition du Stacking : Random Forest (`n_estimators=200`, `min_samples_leaf=2`, réglages de
`train_advanced.py`), LightGBM (`n_estimators=400`, `learning_rate=0.03`, `num_leaves=31`,
`min_child_samples=50`) et régression logistique ElasticNet (`C=0.1`, `l1_ratio=0.5`), réglés par `GridSearchCV`
sur le train ; méta-modèle : régression logistique sur les probabilités des trois modèles, produites par une
validation croisée interne à 5 folds.

## 4. Pourquoi le Stacking

1. **Il est premier selon le critère fixé à l'avance** (F1 macro CV 0,7071).
2. **Le classement ne dépend pas du découpage** : avec trois autres graines de folds (0, 1, 2), il obtient en moyenne
   0,7033 (écart-type 0,0008), devant XGBoost (0,6998), le Random Forest (0,6980) et le SVM (0,6977).
3. **Il a le meilleur ROC-AUC sur le test (0,7805)** : il ordonne le mieux les profils.
4. **Ses trois modèles de base sont complémentaires** : le méta-modèle leur donne un poids positif à tous
   (coefficients 1,25 pour le Random Forest, 1,82 pour LightGBM, 2,09 pour ElasticNet).
5. **Il donne une probabilité** (`predict_proba`) : jauge dans l'application.
6. **Il est reproductible** : rechargé, le fichier exporté redonne exactement les métriques du tableau.

## 5. Ce que la décision ne prouve pas

- **L'écart avec les suivants est faible** (0,0040 avec LightGBM), de l'ordre de l'écart-type entre folds (0,0148).
  Le Stacking est retenu parce que le **critère** était fixé d'avance, pas parce qu'il serait nettement supérieur ;
  la liste des candidats, elle, s'est élargie en cours de projet (§2).
- Sur le test seul, le SVM a un F1 macro légèrement supérieur (0,7012 contre 0,7003). Le choisir pour cette raison
  serait **utiliser le test pour sélectionner**, ce que le protocole interdit.
- Le rappel de la classe fermeture reste le point faible (0,615) : 474 faux positifs contre 300 faux négatifs sur
  2 626 startups.
- F1 macro 0,740 sur le train, 0,707 en CV, 0,700 sur le test : léger sur-ajustement, sans écart entre CV et test.
  Le plafond vers 0,70 vient surtout du peu d'information contenu dans six variables connues à la création.
- Le Stacking est plus lent et plus lourd (5,9 Mo) qu'un modèle seul ; c'est acceptable pour l'application locale.

## 6. Fichiers livrés

| Fichier | Contenu |
|---|---|
| `models/final_pipeline.joblib` | Stacking entraîné sur le train (chaque modèle de base contient son prétraitement) |
| `models/final_pipeline.json` | métadonnées : `export_status = final_team_model`, hyperparamètres, F1 CV, métriques de test |
| `reports/stacking_results.json`, `reports/stacking_report.md` | résultats de LightGBM, ElasticNet et du Stacking, stabilité selon les graines |
| `notebooks/03_modeling_evaluation.ipynb` | comparaison, vérification du modèle exporté, erreurs, seuil, importance par permutation |
| `docs/Rapport_Projet.pdf` | rapport complet (sections 7 à 9) |

Régénérer le fichier (même environnement, mêmes scores) :

```bash
python src/train_stacking.py          # réglage de LightGBM et ElasticNet, évaluation du Stacking
python src/compare_models.py          # classement des 11 modèles
python src/export_final_model.py --model stacking --final
```
