# Experience complementaire : toute la liste des categories

LightGBM (hyperparametres du Stacking), memes plis, meme critere ; seule l'entree change.
Categories retenues : celles vues au moins 30 fois dans le train de chaque pli (129 sur le train complet).

| Entree | F1 macro CV | F1 macro test | ROC-AUC test |
|---|---|---|---|
| Protocole (6 variables) | 0,7031 | 0,6921 | 0,7799 |
| + toutes les categories | 0,7057 | 0,7008 | 0,7894 |

Ecart en CV : 0,0026 (t-test corrige de Nadeau-Bengio : t = 0,40, p = 0,711).

Analyse exploratoire : le modele final n'est pas modifie (protocole fixe avant les resultats).
