# Rapport de mini-projet Data Mining

## Prediction des issues observees des startups a partir de leurs caracteristiques initiales

| Champ | Valeur |
|---|---|
| Projet | Startup Success Prediction |
| Dataset | Crunchbase / Kaggle, fichier canonique `data/raw/startup_data.csv` |
| Tache | Classification binaire supervisee |
| Equipe (codes etudiants) | SA (coordination), TAS (donnees), CS23 (modeles classiques et ensemblistes), BL (modeles avances), ZM / CS30 (EDA, statistiques, rapport), RSD17 (application) |
| Modele final | XGBoost (F1 macro CV 0,7023 ; F1 macro test 0,6993 ; ROC-AUC test 0,7790) |
| Date | 30 novembre 2026 (premiere version le 10 novembre 2026) |
| Depot | `github.com/saciAb-ai/startup-success-prediction` |

## 1. Problematique et objectif

La question etudiee est la suivante : parmi les startups historiques ayant connu une acquisition, une introduction en bourse ou une fermeture, peut-on distinguer leur issue a partir de caracteristiques disponibles au debut de leur activite ?

L'objectif est de fournir un outil exploratoire de comparaison de profils. Le modele indique si une startup ressemble davantage, dans cet echantillon historique, a une startup acquise ou cotee, ou a une startup fermee. Il ne calcule pas une probabilite garantie de succes futur et ne remplace pas une analyse financiere.

Deux precisions encadrent toute la lecture des resultats. D'une part, le mot "succes" designe ici une convention de classification (acquisition ou IPO), pas une preuve de rentabilite. D'autre part, les startups encore actives sont exclues : les scores sont donc conditionnels a cette selection et ne s'appliquent pas a l'ensemble des startups.

## 2. Dataset et preparation

### 2.1 Source et dimensions

Le fichier canonique de l'equipe contient 65 403 lignes et 14 colonnes brutes. Le chiffre de 66 368 lignes annonce dans la methodologie initiale etait une estimation : la valeur observee et verifiee est 65 403. La chaine officielle de preparation produit successivement :

| Etape | Lignes | Colonnes |
|---|---:|---:|
| Chargement brut (`data_loader.load_raw`) | 65 403 | 14 |
| Caracteristiques (`features.build_features`) | 65 403 | 17 |
| Cible (`targets.prepare_target`) | 13 129 | 18 |

La repartition des statuts bruts est la suivante :

| Statut brut | Lignes | Part |
|---|---:|---:|
| `operating` | 52 274 | 79,9 % |
| `closed` | 6 161 | 9,4 % |
| `acquired` | 5 463 | 8,4 % |
| `ipo` | 1 505 | 2,3 % |
| **Total** | **65 403** | **100 %** |

### 2.2 Definition de la cible

La cible binaire suit la table de la methodologie :

| Statut d'origine | `target` | Classe interpretee |
|---|---:|---|
| `ipo` | 1 | Succes observe (introduction en bourse) |
| `acquired` | 1 | Succes observe (acquisition) |
| `closed` | 0 | Echec observe (fermeture) |
| `operating` | exclu | Issue non determinee |

Le jeu labellise contient donc 13 129 lignes : 6 968 succes (53,07 %) et 6 161 fermetures (46,93 %). La classe 1 est legerement majoritaire, ce qui rend l'accuracy seule trompeuse ; les resultats sont donc commentes avec le F1 macro, l'accuracy equilibree et les metriques par classe.

L'exclusion de `operating` introduit un biais de selection : le modele n'apprend que sur des issues deja tranchees. Il ne repond pas a la question "cette startup va-t-elle reussir ?" pour une startup encore active.

### 2.3 Variables d'entree et exclusions

Le protocole retient six variables, toutes disponibles au debut de l'activite :

| Variable | Origine | Role |
|---|---|---|
| `country_code` | Colonne brute | Pays |
| `state_code` | Colonne brute | Etat ou province |
| `region` | Colonne brute | Region |
| `city` | Colonne brute | Ville |
| `primary_category` | Premiere categorie non vide de `category_list` | Secteur |
| `founding_year` | Annee extraite de `founded_at` | Annee de creation |

Sont exclues des entrees : `status` et `target` (la cible), ainsi que `funding_total_usd`, `funding_rounds`, `first_funding_at`, `last_funding_at` et les variables derivees du financement. Ces variables peuvent contenir une information posterieure a la creation et provoqueraient une fuite de donnees. Le module `splitting.py` refuse explicitement toute variable de la liste `FORBIDDEN_FEATURES`, et les tests ajoutes verifient ce refus pour chaque variable interdite.

`founding_month` est calculee pour l'analyse exploratoire mais volontairement exclue des entrees. La raison est documentee et mesuree : 42,6 % des dates valent exactement le 1er janvier et 56 % des mois valent janvier, car Crunchbase ne connait souvent que l'annee. Cette precision de date est liee a l'epoque du dossier (89,9 % de 01-01 avant 2000 contre 25,7 % apres 2012) et fortement associee a la cible (67,7 % de classe 1 contre 42,5 %). L'utiliser comme variable d'entree reviendrait a exploiter un artefact de saisie.

### 2.4 Valeurs manquantes et dates

Sur le jeu labellise, les manquants des variables du protocole sont les suivants :

| Variable | Manquants | Part |
|---|---:|---:|
| `founding_year` | 3 719 | 28,3 % |
| `state_code` | 2 190 | 16,7 % |
| `region` | 2 133 | 16,2 % |
| `city` | 2 133 | 16,2 % |
| `country_code` | 1 991 | 15,2 % |
| `primary_category` | 1 077 | 8,2 % |

Les dates sont controlees : une annee inferieure a 1900, superieure a l'annee de reference (2026) ou illisible est convertie en valeur manquante. Apres controle, `founding_year` varie de 1901 a 2016, avec une mediane a 2007. Aucune imputation n'est faite dans `features.build_features` : l'imputation et l'encodage sont appris dans les `Pipeline` scikit-learn, sur les seuls jeux d'entrainement, afin d'eviter toute fuite.

## 3. Analyse exploratoire et tests statistiques

Cette section resume la contribution EDA et statistique de CS30, realisee dans `notebooks/01_eda.ipynb` et documentee dans `docs/handoff_eda.md`. Toutes les valeurs ci-dessous sont issues de l'execution du notebook sur le fichier canonique.

### 3.1 Statistiques descriptives

| Variable | n | Manquants | Mediane | Moyenne | Ecart-type | Maximum | Asymetrie |
|---|---:|---:|---:|---:|---:|---:|---:|
| `funding_total_usd` (analyse) | 10 962 | 16,5 % | 5 762 380 | 36 147 146 | 371 764 439 | 30 079 503 000 | 59,84 |
| `funding_rounds` | 13 129 | 0 % | 1 | 1,86 | 1,52 | 18 | 2,81 |
| `founding_year` | 9 410 | 28,3 % | 2 007 | 2 004,80 | 9,22 | 2 016 | -3,67 |

Le financement total est extremement asymetrique : la moyenne est plus de six fois la mediane et l'asymetrie atteint 59,84. La mediane est donc un resume plus honnete que la moyenne. Le nombre de tours de financement est lui aussi fortement etale a droite (median 1, maximum 18). L'annee de creation est au contraire etalee a gauche, avec une masse concentree dans les annees 2000 et le debut des annees 2010. Ces variables de financement restent descriptives : elles ne sont pas des entrees de modele.

### 3.2 Frequences categoriques et cardinalite

| Variable | Niveaux | Niveau principal | Part du principal | Niveaux < 30 lignes | Part des lignes dans ces niveaux |
|---|---:|---|---:|---:|---:|
| `country_code` | 83 | USA | 73,4 % | 62 | 3,5 % |
| `city` | 1 671 | San Francisco | 7,8 % | 1 611 | 44,5 % |
| `primary_category` | 503 | Biotechnology | 9,0 % | 438 | 20,0 % |

La geographie est tres concentree sur les Etats-Unis, tandis que `city` est la variable la plus fragmentee : pres de la moitie des lignes appartiennent a des villes de moins de 30 observations. `primary_category` presente une longue trainee de petits secteurs. Cette cardinalite elevee est le principal risque de sur-apprentissage du projet et justifie le regroupement des modalites rares.

### 3.3 Correlations

Les correlations de rang de Spearman, calculees sur les lignes completes par paire, sont les suivantes :

| Paire | Spearman |
|---|---:|
| `funding_total_usd` vs `target` | 0,457 |
| `funding_rounds` vs `target` | 0,328 |
| `founding_year` vs `target` | -0,399 |

La correlation de Pearson entre `target` et `founding_year` vaut -0,299 sur les 9 410 lignes ou l'annee est observee. C'est la seule paire ou Pearson est defendable ici : la cible est binaire et l'annee est bornee, ce qui correspond a une correlation point-biseriale. Pour le financement, Pearson sous-estimerait fortement la relation (0,060 pour `funding_total_usd`) a cause de l'asymetrie et des valeurs extremes ; le rang de Spearman est plus adapte. Ces associations sont descriptives et ne prouvent aucune causalite.

### 3.4 Test du chi-deux : secteur et issue

Hypotheses : H0 affirme l'independance entre `primary_category` et `target` ; H1 affirme une association. Les modalites de moins de 30 lignes sont regroupees dans "Other", ce qui laisse 66 categories et 12 052 lignes exploitables.

| Indicateur | Valeur |
|---|---:|
| Effectif analyse | 12 052 |
| Categories apres regroupement | 66 |
| Statistique du chi-deux | 715,992 |
| Degres de liberte | 65 |
| p-value | 2,215 x 10^-110 |
| V de Cramer | 0,2437 |
| Effectif theorique minimal | 12,99 |
| Cellules avec effectif theorique < 5 | 0 |

L'hypothese d'independance est rejetee tres largement. Le V de Cramer de 0,244 indique toutefois une association d'intensite faible a moderee, pas une separation nette des classes. Une analyse de sensibilite avec un seuil de regroupement plus strict (moins de 100 lignes dans "Other") donne 27 categories, une statistique de 604,159 (ddl 26), une p-value de 8,078 x 10^-111 et un V de Cramer de 0,2239. La conclusion reste stable.

Les residus de Pearson les plus eleves concernent Biotechnology (+8,17), Enterprise Software (+5,12), Apps (-4,42) et Curated Web (-4,26). Certains secteurs sont donc sur-representes parmi les succes, d'autres parmi les fermetures, mais l'effet reste modeste.

### 3.5 Tests de Mann-Whitney

Le test de Mann-Whitney U compare deux groupes independants sans supposer la normalite. Il est adapte au financement, tres asymetrique, et a l'annee de creation, bornee et discrete. L'alternative est bilaterale.

| Variable | n succes | n fermetures | Mediane succes | Mediane fermeture | U | p-value | r rang-biserial | P(succes > fermeture) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `founding_year` | 5 392 | 4 018 | 2 004 | 2 009 | 5 795 749,5 | < 10^-300 | -0,4650 | 0,2675 |
| `funding_total_usd` | 6 111 | 4 851 | 12 500 000 | 1 240 000 | 22 697 642,5 | < 10^-300 | 0,5313 | 0,7657 |

Parmi les annees observees, les startups acquises ou cotees sont plus anciennes (mediane 2004 contre 2009). Le financement est lui aussi nettement plus eleve parmi les succes, mais cette variable est exclue des entrees pour cause de fuite temporelle. La difference d'annee doit etre lue avec prudence : les startups anciennes ont eu plus de temps pour connaitre une acquisition ou une IPO, et les manquants ne sont pas equilibres entre les classes (34,8 % des fermetures contre 22,6 % des succes n'ont pas d'annee exploitable).

### 3.6 Correction de Holm

Trois tests forment une famille. La correction de Holm controle le risque d'erreur de type I sur l'ensemble de la famille sans supposer l'independance des tests. Les trois p-values brutes sont deja extremement faibles ; apres correction, les trois hypotheses nulles restent rejetees au seuil de 0,05.

### 3.7 Limites de l'inference

Les tests etablissent des associations, pas des causes. Trois limites pesent sur l'interpretation : le biais de selection du a l'exclusion des startups actives ; la duree d'observation variable selon l'annee de creation ; et le desequilibre des valeurs manquantes entre succes et fermetures. Les conclusions restent donc conditionnelles a l'echantillon historique etudie.

### 3.8 Taux de succes avec incertitude et manquants differentiels

Les taux de succes par pays sont donnes avec un intervalle de confiance de Wilson a 95 %, pour les 8 pays d'au moins 100 startups labellisees (89,4 % des lignes dont le pays est connu) :

| Pays | Startups | Taux de succes | IC 95 % (Wilson) |
|---|---:|---:|---:|
| USA | 8 172 | 64,4 % | 63,4 - 65,5 % |
| GBR | 540 | 48,0 % | 43,8 - 52,2 % |
| CAN | 395 | 60,0 % | 55,1 - 64,7 % |
| RUS | 183 | 7,7 % | 4,6 - 12,4 % |
| DEU | 181 | 57,5 % | 50,2 - 64,4 % |
| FRA | 181 | 49,7 % | 42,5 - 56,9 % |
| CHN | 180 | 63,3 % | 56,1 - 70,0 % |
| IND | 129 | 46,5 % | 38,1 - 55,1 % |

Les Etats-Unis et la Russie se distinguent nettement ; pour la plupart des autres pays, les intervalles se chevauchent et la difference n'est pas etablie. Parmi les 26 secteurs d'au moins 100 startups (64,6 % des lignes), le taux varie d'environ 34 % (Apps) a 77 % (Enterprise Software). Le pays et le secteur resument de nombreux facteurs non mesures : aucune lecture causale n'est possible.

Les valeurs manquantes ne sont pas reparties au hasard entre les issues :

| Variable | Manquants parmi les succes | Manquants parmi les echecs | Ecart (points) |
|---|---:|---:|---:|
| `state_code` | 6,0 % | 28,8 % | +22,8 |
| `region`, `city` | 5,6 % | 28,3 % | +22,6 |
| `country_code` | 4,9 % | 26,8 % | +21,9 |
| `primary_category` | 1,9 % | 15,3 % | +13,4 |
| `founding_year` | 22,6 % | 34,8 % | +12,2 |
| `funding_total_usd` | 12,3 % | 21,3 % | +9,0 |

Chaque ecart est significatif (chi-deux 2 x 2, p < 10^-40). Les fiches des startups fermees sont nettement moins completes. Deux consequences : les tests sur valeurs observees (sections 3.4 et 3.5) peuvent etre biaises, et les modeles apprennent en partie que l'absence d'information accompagne la fermeture, ce qui explique le poids des modalites "Inconnu" (sections 5.5 et 5.6). C'est un artefact de collecte de Crunchbase, pas une cause de l'echec.

Ces deux analyses (Phase 2 de la passation EDA) sont recalculees dans l'application sur la selection filtree.

## 4. Protocole de modelisation

### 4.1 Decoupage train/test

Le decoupage est stratifie, avec 80 % pour l'entrainement et 20 % pour le test final, et une graine fixee a 42. Sur le fichier canonique, il produit exactement 10 503 lignes d'entrainement et 2 626 lignes de test :

| Jeu | Lignes | Classe 0 (fermeture) | Classe 1 (succes) |
|---|---:|---:|---:|
| Entrainement | 10 503 | 4 929 | 5 574 |
| Test | 2 626 | 1 232 | 1 394 |

Le jeu de test est conserve hors de toute optimisation. Les hyperparametres sont choisis uniquement sur le train, par validation croisee stratifiee a 5 folds, avec le F1 macro comme critere de selection. Le test n'est utilise qu'une seule fois, apres la validation croisee. Le decoupage est reproductible : les tests ajoutes verifient que deux appels avec `random_state=42` donnent le meme partage, que les classes sont stratifiees, que les index sont disjoints et que les valeurs du test ne sont ni imputees ni transformees.

### 4.2 Pretraitement

Tout traitement qui apprend des parametres est place dans un `Pipeline` scikit-learn : imputation des variables categoriques par la modalite "Inconnu", imputation des variables numeriques par la mediane, encodage one-hot avec `handle_unknown="ignore"` et regroupement des modalites rares a `min_frequency=20`, puis standardisation pour les modeles sensibles a l'echelle (KNN et SVM). Le preprocesseur est re-appris a chaque fold de validation croisee, sur les seules donnees d'entrainement du fold.

### 4.3 Modeles et evaluation

Les six modeles imposes par la methodologie sont entraines : Zero-R (`DummyClassifier`), KNN, arbre de decision, Naive Bayes gaussien, Random Forest et SVM. Deux modeles ensemblistes complementaires, XGBoost (boosting de gradient) et AdaBoost (boosting d'arbres), sont evalues avec exactement le meme protocole. Zero-R sert de plancher de reference : il predit toujours la classe majoritaire et n'a pas d'hyperparametre. Les autres modeles sont regles par recherche sur grille (`GridSearchCV`, 5 folds stratifies, critere `f1_macro`).

Pour que la comparaison soit stricte, les huit modeles ont ete rejoues le 30 novembre 2026 dans le meme environnement (Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1). Random Forest, SVM, arbre de decision, Naive Bayes et AdaBoost retrouvent exactement leurs scores precedents ; KNN (meilleur `k` = 51 au lieu de 201) et XGBoost changent tres legerement, dans la marge de variabilite entre folds. Le script `src/compare_models.py` verifie que toutes les sources partagent le meme CSV, les memes variables, le meme decoupage, le meme critere et les memes versions. Les metriques communes sont l'accuracy, l'accuracy equilibree, la precision, le rappel et le F1 macro, les metriques par classe, la matrice de confusion et le ROC-AUC.

## 5. Resultats experimentaux

Les resultats ci-dessous sont ceux de `reports/models_comparison.md`, produits dans un environnement unique. Le classement suit le critere fixe a l'avance : le F1 macro de validation croisee.

### 5.1 Comparaison globale sur le jeu de test

| Modele | F1 macro (CV) | F1 macro (test) | Accuracy equilibree (test) | Accuracy (test) | ROC-AUC (test) |
|---|---:|---:|---:|---:|---:|
| Zero-R | - | 0,3468 | 0,5000 | 0,5308 | 0,5000 |
| KNN | 0,6844 | 0,6720 | 0,6736 | 0,6816 | 0,7492 |
| Arbre de decision | 0,6861 | 0,6872 | 0,6868 | 0,6908 | 0,7548 |
| Naive Bayes | 0,6496 | 0,6372 | 0,6376 | 0,6379 | 0,6756 |
| Random Forest | 0,6984 | 0,6984 | 0,6979 | 0,7011 | 0,7764 |
| SVM | 0,6997 | 0,7012 | 0,7007 | 0,7049 | 0,7632 |
| AdaBoost | 0,6937 | 0,6798 | 0,6823 | 0,6915 | 0,7704 |
| **XGBoost** | **0,7023** | 0,6993 | 0,6991 | 0,7045 | **0,7790** |

XGBoost, le SVM et le Random Forest forment le groupe de tete. XGBoost a le meilleur F1 macro en validation croisee (0,7023) et le meilleur ROC-AUC sur le test (0,7790) ; le SVM a le meilleur F1 macro sur le test (0,7012). Les ecarts de F1 entre ces trois modeles (moins de 0,004) restent du meme ordre de grandeur que la variabilite entre folds (ecart-type 0,0133 pour XGBoost) et entre graines de validation croisee (0,0010 a 0,0021) : aucun n'est significativement meilleur que les autres. Zero-R confirme que la tache n'est pas triviale (F1 macro 0,3468), mais les scores restent moderes : environ 0,70 de F1 macro, soit une discrimination imparfaite.

### 5.2 Metriques par classe

| Modele | Classe | Precision | Rappel | F1 | Effectif |
|---|---|---:|---:|---:|---:|
| Random Forest | 0 (fermeture) | 0,6949 | 0,6469 | 0,6700 | 1 232 |
| Random Forest | 1 (succes) | 0,7059 | 0,7489 | 0,7268 | 1 394 |
| SVM | 0 (fermeture) | 0,7075 | 0,6323 | 0,6678 | 1 232 |
| SVM | 1 (succes) | 0,7030 | 0,7690 | 0,7345 | 1 394 |
| XGBoost | 0 (fermeture) | 0,7171 | 0,6112 | 0,6599 | 1 232 |
| XGBoost | 1 (succes) | 0,6961 | 0,7869 | 0,7387 | 1 394 |

Les trois modeles reperent mieux les succes que les fermetures : le rappel de la classe 1 atteint 0,7489 pour le Random Forest, 0,7690 pour le SVM et 0,7869 pour XGBoost, contre 0,6469, 0,6323 et 0,6112 pour la classe 0. Ce desequilibre est coherent avec la matrice de confusion et alimente l'analyse des erreurs.

### 5.3 Matrices de confusion

Lignes = classe reelle, colonnes = classe predite. TN = vraie fermeture predite fermeture, FP = fermeture predite succes, FN = succes predit fermeture, TP = succes predit succes.

| Modele | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Zero-R | 0 | 1 232 | 0 | 1 394 |
| KNN | 670 | 562 | 274 | 1 120 |
| Arbre de decision | 766 | 466 | 346 | 1 048 |
| Naive Bayes | 781 | 451 | 500 | 894 |
| Random Forest | 797 | 435 | 350 | 1 044 |
| SVM | 779 | 453 | 322 | 1 072 |
| AdaBoost | 657 | 575 | 235 | 1 159 |
| XGBoost | 753 | 479 | 297 | 1 097 |

### 5.4 Stabilite de la validation croisee

La robustesse a ete mesuree en rejouant la validation croisee sur le train avec trois graines de folds differentes (0, 1 et 2), sans utiliser le test :

| Modele | F1 macro moyen | Ecart-type | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Random Forest | 0,6980 | 0,0021 | 0,6953 | 0,7003 |
| SVM | 0,6977 | 0,0010 | 0,6967 | 0,6991 |
| XGBoost | 0,6998 | 0,0003 | 0,6993 | 0,7002 |

Les scores sont stables : l'ecart-type entre graines est de 0,0021 pour le Random Forest, 0,0010 pour le SVM et 0,0003 pour XGBoost (meme protocole, rejoue pour le modele final dans `notebooks/03_modeling_evaluation.ipynb`). Sur ces trois graines, XGBoost reste en tete (0,6998 contre 0,6980 et 0,6977) : le classement ne depend pas du decoupage choisi. Le F1 de validation croisee et le F1 de test sont presque identiques (0,6984 contre 0,6984 pour le Random Forest ; 0,6997 contre 0,7012 pour le SVM). Il n'y a donc pas de signe de surapprentissage severe au niveau agrege. En revanche, le plateau autour de 0,70 suggere une limite du signal disponible dans les six variables, plutot qu'un modele sur-ajuste.

### 5.5 Importance des variables

L'importance par impurete du Random Forest, agregee par variable d'origine, est la suivante :

| Variable | Importance cumulee |
|---|---:|
| `founding_year` | 0,2696 |
| `primary_category` | 0,2258 |
| `country_code` | 0,1334 |
| `city` | 0,1262 |
| `region` | 0,1244 |
| `state_code` | 0,1206 |

L'annee de creation et le secteur dominent. Les modalites liees a l'information manquante apparaissent aussi parmi les plus importantes (`city_Inconnu`, `country_code_Inconnu`, `region_Inconnu`). Cela signifie que l'absence d'information est elle-meme predictive dans cet echantillon, ce qui est un artefact de collecte et non une relation causale. Ces importances decrivent le modele ; elles ne prouvent pas qu'une variable cause l'issue.

### 5.6 Importance des variables du modele final (permutation)

L'importance interne de XGBoost est calculee par colonne one-hot, ce qui avantage mecaniquement les variables categorielles decoupees en nombreuses colonnes. Pour le modele final, l'importance est donc mesuree par permutation sur le test (10 repetitions), directement sur les six variables d'origine : on melange une variable et on mesure la baisse du ROC-AUC.

| Variable | Baisse du ROC-AUC | Ecart-type |
|---|---:|---:|
| `founding_year` | 0,1109 | 0,0063 |
| `primary_category` | 0,0640 | 0,0053 |
| `country_code` | 0,0364 | 0,0036 |
| `region` | 0,0052 | 0,0015 |
| `city` | 0,0048 | 0,0021 |
| `state_code` | 0,0009 | 0,0019 |

Le classement rejoint celui du Random Forest : l'annee de creation et le secteur portent l'essentiel du signal. Une fois le pays connu, la ville, la region et l'Etat n'ajoutent presque rien : ces variables geographiques sont largement redondantes. Les modalites "Inconnu" portent 8,9 % du gain du modele, ce qui confirme que l'absence d'information est elle-meme predictive (artefact de collecte). L'effet de l'annee reflete en partie la duree d'observation : une startup ancienne a eu plus de temps pour etre rachetee ou introduite en bourse.

## 6. Analyse des faux positifs et faux negatifs

Un faux positif (FP) est une fermeture predite comme succes : le profil est trop optimiste. Un faux negatif (FN) est un succes predit comme fermeture : le modele manque une reussite. Le tableau suivant exprime ces erreurs en part du jeu de test de 2 626 lignes.

| Modele | FP | FP (%) | FN | FN (%) |
|---|---:|---:|---:|---:|
| Zero-R | 1 232 | 46,9 % | 0 | 0,0 % |
| KNN | 562 | 21,4 % | 274 | 10,4 % |
| Arbre de decision | 466 | 17,7 % | 346 | 13,2 % |
| Naive Bayes | 451 | 17,2 % | 500 | 19,0 % |
| Random Forest | 435 | 16,6 % | 350 | 13,3 % |
| SVM | 453 | 17,3 % | 322 | 12,3 % |
| AdaBoost | 575 | 21,9 % | 235 | 8,9 % |
| XGBoost | 479 | 18,2 % | 297 | 11,3 % |

Le Random Forest, le SVM et XGBoost produisent plus de faux positifs que de faux negatifs. Ils ont donc tendance a classer les profils ambigus du cote du succes, ce qui explique leur meilleur rappel sur la classe 1 et leur rappel plus faible sur la classe 0. Le KNN et AdaBoost accentuent ce biais (21,4 % et 21,9 % de FP contre 10,4 % et 8,9 % de FN). Naive Bayes est le seul modele dont les faux negatifs (19,0 %) depassent les faux positifs (17,2 %), ce qui degrade fortement son rappel sur la classe 1.

Sans matrice de couts metier, il n'est pas possible d'affirmer qu'un type d'erreur est plus grave qu'un autre. Un investisseur qui veut eviter les profils trop optimistes preferera un modele avec peu de FP ; un incubateur qui ne veut manquer aucun succes acceptera davantage de FP. Le choix final depend donc de l'usage. L'audit disponible ne permet pas non plus d'attribuer chaque erreur a une variable precise : les matrices de confusion donnent le volume des erreurs, pas leur explication individuelle.

## 7. Risques de sur-apprentissage et regularisation

Le principal risque vient de la cardinalite des variables categoriques. Avec 1 671 villes, 503 secteurs et 83 pays, un encodage one-hot complet produirait plusieurs milliers de colonnes, dont beaucoup ne contiennent que quelques observations. Un modele d'arbre pourrait memoriser ces modalites rares et obtenir un tres bon score sur le train sans generaliser. L'encodage one-hot aggrave aussi la dispersion : chaque ligne devient tres creuse, et les importances de variables deviennent instables.

Plusieurs choix limitent ce risque. Le regroupement `min_frequency=20` ramene l'encodage a environ 300 colonnes analysees dans le rapport d'importance, au lieu de plusieurs milliers. `handle_unknown="ignore"` evite qu'une modalite jamais vue fasse echouer la prediction. L'imputation et l'encodage sont ajustes dans chaque fold, jamais sur le test. Les modeles sont regularises ou volontairement simples : Random Forest avec 200 arbres et `min_samples_leaf=2` ; SVM a noyau RBF avec `C=1.0` et `gamma="scale"` ; arbre de decision limite a `max_depth=20` avec `min_samples_leaf=10` ; KNN avec 51 voisins (meilleur `k` du rejeu du 30 novembre 2026), ce qui lisse fortement les predictions. Les configurations Random Forest, SVM et arbre utilisent aussi `class_weight="balanced"`. XGBoost est regularise par des arbres peu profonds (`max_depth=6`), un taux d'apprentissage faible (`learning_rate=0.05`) et un sous-echantillonnage des lignes (`subsample=0.8`) ; son F1 macro passe de 0,750 sur le train a 0,702 en validation croisee et 0,699 sur le test, soit un leger sur-ajustement sans ecart entre validation croisee et test.

La comparaison train / validation croisee / test ne montre pas d'ecart important : pour le Random Forest, le F1 macro est de 0,6984 en validation croisee et de 0,6984 sur le test ; pour le SVM, il passe de 0,6997 a 0,7012. Un surapprentissage severe produirait au contraire un score de validation croisee nettement superieur au score de test. Ici, le probleme semble plutot etre un plafond de performance du a la faible quantite d'information predictible dans les six variables. La stabilite entre graines de folds (ecart-type inferieur a 0,003) conforte ce diagnostic.

Deux precautions restent necessaires. D'abord, l'importance par impurete favorise les variables a forte cardinalite ; elle ne doit pas etre lue comme une preuve de causalite. Ensuite, le test n'a ete utilise qu'une fois : un seul decoupage ne permet pas de conclure a une stabilite parfaite sur d'autres echantillons. La validation croisee repetee sur le train est la seule mesure de robustesse disponible, et elle ne remplace pas un intervalle de confiance.

## 8. Choix du modele final

Le critere de choix est fixe par le protocole avant les resultats : le F1 macro moyen en validation croisee, calcule sur le train. Le jeu de test ne sert qu'a confirmer, une fois, la generalisation du modele retenu.

| Rang | Modele | F1 macro (CV) |
|---:|---|---:|
| 1 | **XGBoost** | **0,7023** |
| 2 | SVM | 0,6997 |
| 3 | Random Forest | 0,6984 |
| 4 | AdaBoost | 0,6937 |
| 5 | Arbre de decision | 0,6861 |
| 6 | KNN | 0,6844 |
| 7 | Naive Bayes | 0,6496 |

Le modele final est donc **XGBoost** (`n_estimators=400`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=1.0`). Trois arguments confirment ce choix : il a aussi le meilleur ROC-AUC sur le test (0,7790) ; il fournit une vraie probabilite, affichable sous forme de jauge dans l'application, contrairement au SVM du projet qui ne donne qu'un score de decision ; et son fichier est leger (environ 290 Ko). Le SVM a un F1 macro de test legerement superieur (0,7012 contre 0,6993), mais le choisir pour cette raison reviendrait a selectionner le modele sur le test, ce que le protocole interdit. L'ecart entre les trois premiers reste inferieur a l'ecart-type entre folds : la decision applique une regle fixee a l'avance, elle ne pretend pas que XGBoost soit nettement superieur.

Le pipeline final (pretraitement + XGBoost), entraine sur les 10 503 lignes du train, est exporte dans `models/final_pipeline.joblib` par `python src/export_final_model.py --model xgboost --final`. Le notebook `notebooks/03_modeling_evaluation.ipynb` le reentraine et retrouve exactement les metriques du tableau (ecart inferieur a 10^-6). La justification complete est dans `docs/final_model_decision.md`.

## 9. Application Streamlit

L'application locale (`streamlit run src/app.py`) comporte trois pages : **Dashboard EDA**, **Analyse de profil** et **A propos**.

- **Dashboard EDA**, avec filtres interactifs (pays, secteur, annees, issue) et sept onglets : vue d'ensemble (statistiques descriptives), valeurs manquantes, distributions et densites, frequences categorielles, correlations, geographie et tendances, tests statistiques. Les startups filtrees peuvent etre consultees et telechargees. L'onglet des valeurs manquantes compare les manquants entre succes et echecs (section 3.8). L'onglet de tests recalcule sur la selection courante le chi-deux secteur / issue (avec V de Cramer, residus et analyse de sensibilite), les tests de Mann-Whitney et la correction de Holm, affiche les taux de succes par pays ou par secteur avec leur intervalle de Wilson, et rappelle les valeurs de reference de la section 3.
- **Analyse de profil** : un formulaire saisit les six variables du protocole ; le modele final renvoie la classe predite, un score sous forme de jauge, le taux de succes moyen des donnees et celui de startups comparables (meme pays, meme secteur). Des avertissements signalent les profils hors du domaine observe (annee posterieure aux donnees, valeur jamais vue a l'entrainement). L'application rappelle que le score n'est pas une probabilite reelle de reussite future.
- **A propos** : question etudiee, cible, variables, limites, tableau des huit modeles compares (modele final marque) et roles de l'equipe.

L'application est couverte par des tests automatiques (Streamlit `AppTest`) du tableau de bord EDA, de la page A propos et de l'analyse de profil, cette derniere avec et sans modele final.

## 10. Limites et conclusion

Les limites principales sont les suivantes :

- Le dataset est historique : les relations apprises ne representent pas necessairement le marche actuel.
- Les startups `operating` sont exclues, ce qui biaise l'echantillon vers les issues deja tranchees.
- Les dates d'issue ne sont pas disponibles pour toutes les lignes : le modele ne fournit pas une prediction a horizon fixe.
- Les valeurs manquantes sont importantes (28,3 % pour l'annee de creation) et leur distribution differe entre succes et fermetures.
- Les associations statistiques ne sont pas des relations causales.
- Les scores ne sont pas des probabilites de succes futur ; ce sont des mesures de discrimination sur un echantillon donne.

Malgré ces limites, les resultats sont coherents et reproductibles. XGBoost, le SVM et le Random Forest se detachent avec un F1 macro d'environ 0,70 et un ROC-AUC de 0,76 a 0,78, nettement au-dessus du plancher Zero-R (0,3468). Les modeles classiques (KNN, arbre, Naive Bayes) restent entre 0,64 et 0,69 de F1 macro. XGBoost, premier selon le critere fixe a l'avance, est le modele final integre a l'application. Le systeme constitue une aide exploratoire a la comparaison de profils, pas un outil de decision automatique.

## 11. Reproductibilite et contribution

Les notebooks rejouent chaque etape sur le fichier canonique : `notebooks/01_eda.ipynb` (analyse exploratoire, figures et tests statistiques, ZM / CS30), `notebooks/02_preprocessing_encoding.ipynb` (audit, variables et pretraitement, TAS) et `notebooks/03_modeling_evaluation.ipynb` (comparaison des huit modeles, verification du modele final, erreurs, seuil, importance par permutation, RSD17). Le document `docs/handoff_eda.md` decrit la transmission du dashboard.

Les tests automatiques couvrent la construction de la cible et des caracteristiques, le decoupage stratifie 80/20 avec `random_state=42`, l'absence de fuite, les metriques d'evaluation, l'entrainement des huit modeles (sur donnees synthetiques), la comparaison, l'export du modele final et l'application Streamlit. La suite complete compte 224 tests, tous reussis dans l'environnement du projet (30 novembre 2026) ; trois tests sont ignores si XGBoost n'est pas installe.

Commandes de verification :

```
python -m pytest -q
python src/data_loader.py data/raw/startup_data.csv
python src/train_advanced.py --run --output reports/advanced_models_results.json
python src/train_classical.py
python src/train_ensemble.py
python src/compare_models.py
python src/export_final_model.py --model xgboost --final
streamlit run src/app.py
```

Contributions (codes etudiants) : SA a defini le protocole, la cible, le decoupage et l'evaluation ; TAS a construit le chargement des donnees, les variables et le pretraitement ; CS23 a entraine Zero-R, KNN, l'arbre de decision, Naive Bayes, XGBoost et AdaBoost ; BL a entraine le Random Forest et le SVM, et ecrit la comparaison et l'export ; ZM / CS30 a realise l'EDA, l'inference statistique, les tests de protocole et ce rapport ; RSD17 a realise l'application Streamlit, la comparaison homogene des huit modeles et l'integration du modele final.

## Annexe : provenance des chiffres

| Bloc du rapport | Source |
|---|---|
| Dimensions, statuts, cible, manquants, dates | `notebooks/01_eda.ipynb`, sections 1 a 9 |
| Statistiques descriptives, cardinalite, correlations | `notebooks/01_eda.ipynb`, sections 10 a 16 |
| Chi-deux, sensibilite, Mann-Whitney, Holm | `notebooks/01_eda.ipynb`, section 17 |
| Comparaison des huit modeles, classement, matrices | `reports/models_comparison.md` |
| Resultats Random Forest et SVM, metriques par classe | `reports/advanced_models_results.md` |
| Resultats Zero-R, KNN, arbre, Naive Bayes | `reports/cs23_classical_report.md` |
| Resultats XGBoost et AdaBoost | `reports/cs23_ensemble_report.md` |
| Modele final, importance par permutation | `notebooks/03_modeling_evaluation.ipynb`, `docs/final_model_decision.md` |
| Stabilite entre graines de folds | `reports/robustness.md` |
| Importance des variables | `reports/feature_importance.md` |
| Protocole et exigences | `docs/methodology.md` |
