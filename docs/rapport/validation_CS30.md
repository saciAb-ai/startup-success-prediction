# Validation CS30 — sections 4 à 6 et onglets statistiques/survie

Relecture indépendante des sections « Analyse exploratoire » (4), « Tests d'hypothèses » (5) et
« Analyse de survie » (6) du rapport, ainsi que des onglets Streamlit « Tests statistiques » et
« Survie ».

## Méthode de vérification

- Toutes les valeurs des tableaux et du texte ont été recalculées depuis `data/raw/startup_data.csv`
  avec les modules `src/app_*.py` (aucune valeur saisie à la main).
- Périmètre de modélisation confirmé : 13 129 startups (6 968 succès, 6 161 fermetures).
- Survie : 40 796 lignes utilisables et 3 012 fermetures (levée initiale : 21 339 / 1 963).
- Estimateur de Kaplan-Meier, intervalles de Greenwood et test du log-rank recoupés avec
  `lifelines==0.30.3` (écarts ≤ 1e-12), y compris sur les trois bases de financement.
- Tableaux régénérés par `python docs/rapport/make_tables.py` : identiques octet pour octet,
  hormis `tables/qualite.tex` (section 3, hors périmètre — voir plus bas).
- Suite de tests : `python -m pytest -q` → 259 réussis, 5 ignorés, 1 échec préexistant hors
  périmètre (`tests/test_app_batch.py`, identique sur `HEAD` propre).

## Corrections apportées

- Secteur au taux maximal : **Web Hosting 77,8 %** (Enterprise Software 76,9 % seulement parmi les
  15 plus grands secteurs de la figure).
- Mann-Whitney : les ex æquo comptent pour moitié ; l'année étant entière, 4,4 % des paires sont des
  ex æquo et la proportion *strictement* antérieure est 71,0 % (73 % correspond à `P(S>F)`).
- Levene : précision du centrage sur la médiane et du fait que ces tests complémentaires ne font pas
  partie de la famille Holm.
- Synthèse Wilson : formulation conforme aux intervalles (USA et Russie se détachent, IC chevauchants
  ailleurs).
- Écart de survie à 5 ans formulé « environ 7 à 8 points ».
- En-tête du tableau Mann-Whitney et note de l'onglet statistiques alignés sur ces précisions.

## Limites de la relecture

- Le PDF `docs/Rapport_Projet.pdf` n'a **pas** été régénéré : aucun moteur LaTeX
  (`pdflatex`, `xelatex`, `lualatex`, `latexmk`, `tectonic`) n'est installé dans l'environnement.
  La source `rapport_projet.tex` fait foi ; recompiler avec `python docs/rapport/build.py --latex`.
- Table `tables/qualite.tex` (section 3, hors périmètre CS30) obsolète par rapport au code courant
  (`founded_at` : 4 illisibles / 108 hors bornes ; `first_funding_at` : 3 / 0 ; financement avant
  création : 3 711). À corriger par RSD17.
- Échec `tests/test_app_batch.py::test_raw_crunchbase_format_uses_the_feature_pipeline` préexistant,
  hors périmètre (scoring par lot / valeurs manquantes de `primary_category`).
