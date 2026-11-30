# Significativite des ecarts, incertitude et calibration

Modele final : **Stacking (RF + LightGBM + ElasticNet)**. Memes plis de validation croisee (5, graine 42) pour tous les modeles ;
le test (2 626 lignes) sert a decrire l'incertitude, jamais a choisir.

## Comparaison au modele final

| Modele | F1 CV (memes plis) | F1 test [IC 95 % bootstrap] | ROC-AUC test [IC 95 %] | Ecart CV vs final | p (t-test corrige) | p (McNemar) | Brier |
|---|---|---|---|---|---|---|---|
| Stacking (RF + LightGBM + ElasticNet) | 0,7071 | 0,7003 [0,6823 ; 0,7176] | 0,7805 [0,7628 ; 0,7977] | — | — | — | 0,1887 |
| LightGBM | 0,7031 | 0,6921 [0,6743 ; 0,7092] | 0,7799 [0,7628 ; 0,7968] | -0,0040 | 0,305 | 0,059 | 0,1886 |
| XGBoost | 0,7023 | 0,6993 [0,6812 ; 0,7164] | 0,7790 [0,7618 ; 0,7963] | -0,0048 | 0,360 | 0,940 | 0,1887 |
| Reg. logistique ElasticNet | 0,7007 | 0,6958 [0,6780 ; 0,7136] | 0,7684 [0,7502 ; 0,7865] | -0,0064 | 0,110 | 0,782 | 0,1938 |
| SVM | 0,6997 | 0,7012 [0,6841 ; 0,7185] | 0,7632 [0,7444 ; 0,7815] | -0,0074 | 0,082 | 1,000 | — |

Ecart CV vs final : F1 du modele moins F1 du modele final, en moyenne sur les memes plis.

## Courbe d'apprentissage du modele final

| Lignes d'entrainement | F1 train | F1 validation (moyenne +/- ecart-type) |
|---|---|---|
| 1680 | 0,7523 | 0,6896 +/- 0,0163 |
| 3360 | 0,7434 | 0,7011 +/- 0,0136 |
| 5041 | 0,7475 | 0,7015 +/- 0,0124 |
| 6721 | 0,7373 | 0,7028 +/- 0,0128 |
| 8402 | 0,7385 | 0,7072 +/- 0,0148 |

Genere par `src/compare_significance.py` le 2026-11-30T13:59:55+00:00.
