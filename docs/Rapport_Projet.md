# Rapport scientifique

Le rapport final est **[`docs/Rapport_Projet.pdf`](Rapport_Projet.pdf)** (23 pages), rédigé en LaTeX.

| Élément | Emplacement |
|---|---|
| Source LaTeX | [`docs/rapport/rapport_projet.tex`](rapport/rapport_projet.tex) |
| Figures (générées) | `docs/rapport/figures/` par [`make_figures.py`](rapport/make_figures.py) |
| Tableaux (générés) | `docs/rapport/tables/` par [`make_tables.py`](rapport/make_tables.py) |
| Reconstruction complète | `python docs/rapport/build.py` (nécessite `pdflatex`) |

Les figures et les tableaux sont calculés à partir du fichier canonique et des résultats versionnés
(`reports/`) : aucun chiffre des tableaux n'est recopié à la main.

La première version Markdown du rapport (contribution CS30, novembre 2026) reste consultable dans l'historique Git.
Son contenu (données, EDA, tests statistiques, protocole, résultats, limites) a été repris et complété dans la version
LaTeX : contrôle qualité, tests complémentaires (Shapiro-Wilk, Kruskal-Wallis, ANOVA, Levene), intervalles de Wilson,
manquants selon l'issue, analyse de survie de Kaplan-Meier, Stacking et application.
