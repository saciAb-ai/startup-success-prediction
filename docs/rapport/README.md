# Rapport et contrôles associés

Ce dossier contient la source LaTeX du rapport, sa copie PDF livrée et les outils de vérification reproductibles.

## Fichiers

| Fichier | Rôle |
|---|---|
| `rapport_projet.tex` | Source LaTeX (23 pages, compteur `\NbTests`). |
| `../Rapport_Projet.pdf` | Copie finale livrée, régénérée avec `build.py`. |
| `build.py` | Régénère figures/tableaux, compile le LaTeX et copie le PDF final. |
| `make_figures.py`, `make_tables.py` | Produisent les figures et les tableaux inclus dans le rapport. |
| `check_sections_8_9.py` | Vérifie les chiffres des sections 8 et 9 contre les JSON de résultats. |
| `check_test_count.py` | Vérifie que README, LaTeX et pytest annoncent le même nombre de tests. |
| `validation_CS30.md`, `validation_RSD16.md` | Fiches de relecture indépendantes. |
| `figures/`, `tables/`, `captures/` | Illustrations, tables LaTeX et captures Streamlit. |

## Commandes

Depuis la racine du dépôt :

```bash
python -m pytest -q
python docs/rapport/check_sections_8_9.py
python docs/rapport/check_test_count.py
python docs/rapport/build.py            # nécessite pdflatex
```

Pour une compilation unique sans recalculer les figures et tableaux :

```bash
python docs/rapport/build.py --latex
```

La compilation nécessite un moteur LaTeX avec `babel`, `booktabs`, `adjustbox`, `tikz` et `hyperref`. Sous Windows, l'installation de MiKTeX fournit `pdflatex` ; ajouter `C:\Users\<utilisateur>\AppData\Local\Programs\MiKTeX\miktex\bin\x64` au `PATH` si nécessaire.
