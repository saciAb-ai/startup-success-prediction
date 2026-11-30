"""Génère les figures et les chiffres du rapport LaTeX (docs/rapport/figures/).

Toutes les valeurs viennent du CSV canonique, des modules du projet et des
rapports JSON versionnés : le rapport ne contient aucun chiffre saisi à la main
qui ne soit pas recalculable.

Usage (depuis la racine du dépôt) ::

    python docs/rapport/make_figures.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import app_data  # noqa: E402
import app_inference  # noqa: E402
import app_outcomes  # noqa: E402
import app_survival  # noqa: E402
import data_loader  # noqa: E402
import models  # noqa: E402
import train_advanced as ta  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#999999", "#1F3864"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "savefig.bbox": "tight"})


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # PDF identique d'une génération à l'autre
    plt.close(fig)
    print("figure", name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = data_loader.load_raw(ROOT / "data" / "raw" / "startup_data.csv")
    frame = app_data.build_eda_frame(raw)
    scope = app_data.modeling_rows(frame)
    success, failure = scope[scope["target"] == 1], scope[scope["target"] == 0]

    # 1. Statuts bruts
    counts = frame["status"].value_counts()
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    colors = {"operating": GREY, "acquired": BLUE, "ipo": BLUE, "closed": ORANGE}
    ax.barh(counts.index[::-1], counts.values[::-1], color=[colors.get(s, GREY) for s in counts.index[::-1]])
    for y, v in enumerate(counts.values[::-1]):
        ax.text(v, y, f" {v:,}".replace(",", " "), va="center", fontsize=8)
    ax.set_xlabel("Startups")
    ax.set_title("Statuts du fichier brut (65 403 lignes) : bleu = classe 1, orange = classe 0, gris = exclu")
    save(fig, "statuts")

    # 2. Année de création par issue
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    bins = np.arange(1980, 2017)
    ax.hist(success["founding_year"].dropna(), bins=bins, alpha=0.6, color=BLUE, label="Succès (IPO / acquisition)")
    ax.hist(failure["founding_year"].dropna(), bins=bins, alpha=0.6, color=ORANGE, label="Fermeture")
    ax.set_xlabel("Année de création (1980-2016 affichées)")
    ax.set_ylabel("Startups")
    ax.legend(frameon=False)
    ax.set_title("Année de création selon l'issue")
    save(fig, "annee_issue")

    # 3. Financement (log10) par issue
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    bins = np.linspace(3, 10, 50)
    ax.hist(success["log10_funding_total_usd"].dropna(), bins=bins, alpha=0.6, color=BLUE, label="Succès")
    ax.hist(failure["log10_funding_total_usd"].dropna(), bins=bins, alpha=0.6, color=ORANGE, label="Fermeture")
    ax.set_xlabel("Financement total (log10 USD) — variable descriptive, interdite en entrée")
    ax.set_ylabel("Startups")
    ax.legend(frameon=False)
    ax.set_title("Financement total selon l'issue")
    save(fig, "financement_issue")

    # 4. Manquants selon l'issue
    missing = app_outcomes.missing_by_outcome(scope)
    labels = [app_data.label(v) for v in missing["variable"]]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.barh(y + 0.2, missing["%_succès"], height=0.4, color=BLUE, label="Succès")
    ax.barh(y - 0.2, missing["%_échecs"], height=0.4, color=ORANGE, label="Fermetures")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("% de valeurs manquantes")
    ax.legend(frameon=False)
    ax.set_title("Valeurs manquantes selon l'issue")
    save(fig, "manquants_issue")

    # 5-6. Taux de succès + IC de Wilson
    base = 100 * scope["target"].mean()
    for column, name, title in (("country_code", "wilson_pays", "pays"), ("primary_category", "wilson_secteurs", "secteur (15 plus grands)")):
        table = app_outcomes.outcome_by_category(scope, column).head(15).sort_values("taux_%")
        fig, ax = plt.subplots(figsize=(5.5, 0.6 + 0.22 * len(table)))
        err = [table["taux_%"] - table["ic_bas_%"], table["ic_haut_%"] - table["taux_%"]]
        ax.errorbar(table["taux_%"], table.index.astype(str), xerr=err, fmt="o", color=INK, ecolor=GREY, capsize=2, ms=4)
        ax.axvline(base, ls="--", color=GREY, lw=1)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Taux de succès (%) et IC de Wilson à 95 %")
        ax.set_title(f"Taux de succès par {title} (groupes ≥ 100 startups)")
        save(fig, name)

    # 7. Résidus du chi-deux
    chi = app_inference.chi_square_report(scope["primary_category"], scope["target"], app_inference.PRIMARY_MIN_ROWS)
    residuals = chi["residuals"].sort_values()
    top = pd.concat([residuals.head(8), residuals.tail(8)])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.barh([str(i) if i != "Other" else "Autres" for i in top.index], top.values,
            color=[ORANGE if v < 0 else BLUE for v in top.values])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Résidu de Pearson (case « succès »)")
    ax.set_title("Chi-deux secteur × issue : secteurs qui s'écartent le plus de l'indépendance")
    save(fig, "residus_chi2")

    # 8. Corrélations de Spearman
    columns = ["founding_year", "funding_rounds", "log10_funding_total_usd", "target"]
    corr = scope[columns].astype(float).corr(method="spearman")
    names = ["Année", "Tours", "Financement (log)", "Cible"]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4), names, rotation=30, ha="right")
    ax.set_yticks(range(4), names)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Corrélations de Spearman")
    save(fig, "spearman")

    # 9. Benchmark des modèles
    comparison = json.loads((ROOT / "reports" / "models_comparison.json").read_text(encoding="utf-8"))
    rows = [(m["display_name"], m["cv_f1_macro"], m["cv_f1_std"] or 0, m["test"]["f1_macro"], m["test"]["roc_auc"])
            for m in comparison["models"].values() if m["cv_f1_macro"] is not None]
    bench = pd.DataFrame(rows, columns=["modèle", "cv", "std", "test", "auc"]).sort_values("cv")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    y = np.arange(len(bench))
    ax.barh(y, bench["cv"], xerr=bench["std"], color=[BLUE if i == len(bench) - 1 else GREY for i in range(len(bench))],
            ecolor=INK, capsize=2, label="F1 macro CV (± écart-type)")
    ax.plot(bench["test"], y, "D", color=ORANGE, ms=4, label="F1 macro test")
    ax.set_yticks(y, bench["modèle"])
    ax.set_xlim(0.6, 0.73)
    ax.set_xlabel("F1 macro (Zero-R : 0,347, hors échelle)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.set_title("Benchmark : critère de choix (CV) et test")
    save(fig, "benchmark")

    # 10-12. Modèle final : ROC, matrice de confusion, seuil, importance
    loaded = models.load_model(ROOT / "models" / "final_pipeline.joblib")
    X_train, X_test, y_train, y_test, _ = ta.load_dataset(path=ROOT / "data" / "raw" / "startup_data.csv")
    scores = loaded.pipeline.predict_proba(X_test)[:, 1]
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

    fpr, tpr, _ = roc_curve(y_test, scores)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot(fpr, tpr, color=BLUE, label=f"{loaded.name.split(' (')[0]} (AUC = {roc_auc_score(y_test, scores):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=GREY, label="Hasard (AUC = 0,5)")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title("Courbe ROC du modèle final (test)")
    save(fig, "roc_final")

    matrix = confusion_matrix(y_test, loaded.pipeline.predict(X_test), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v}\n({v / matrix.sum():.1%})", ha="center", va="center",
                color="white" if v > matrix.max() / 2 else "black", fontsize=8)
    ax.set_xticks([0, 1], ["Fermeture", "Succès"])
    ax.set_yticks([0, 1], ["Fermeture", "Succès"])
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion (test)")
    save(fig, "confusion_final")

    thresholds = np.linspace(0.2, 0.8, 61)
    f1s = [f1_score(y_test, (scores >= t).astype(int), average="macro") for t in thresholds]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(thresholds, f1s, color=INK)
    ax.axvline(0.5, ls="--", color=GREY)
    ax.set_xlabel("Seuil sur le score")
    ax.set_ylabel("F1 macro (test)")
    ax.set_title("Sensibilité au seuil (analyse seulement)")
    save(fig, "seuil_final")

    from sklearn.inspection import permutation_importance

    perm = permutation_importance(loaded.pipeline, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1)
    importance = pd.Series(perm.importances_mean, index=[app_data.label(c) for c in X_test.columns]).sort_values()
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    ax.barh(importance.index, importance.values, xerr=perm.importances_std[np.argsort(perm.importances_mean)], color=BLUE, ecolor=INK, capsize=2)
    ax.set_xlabel("Baisse du ROC-AUC quand la variable est mélangée")
    ax.set_title("Importance par permutation du modèle final (test)")
    save(fig, "importance_final")

    # 13. Kaplan-Meier
    data = app_survival.by_basis(app_survival.survival_frame(frame), "initial")
    curves = app_survival.group_curves(data)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for color, (group, curve) in zip(("#D55E00", "#E69F00", "#56B4E9", "#0072B2"), curves.items()):
        curve = curve.loc[curve["time"] <= 25]
        ax.step(curve["time"], 100 * curve["survival"], where="post", color=color, label=group)
        ax.fill_between(curve["time"], 100 * curve["ci_low"], 100 * curve["ci_high"], step="post", color=color, alpha=0.15)
    ax.set_xlabel("Années depuis la création")
    ax.set_ylabel("Encore ouvertes (%)")
    ax.set_xlim(0, 25)
    ax.legend(frameon=False, title="Levée initiale", fontsize=7)
    ax.set_title("Kaplan-Meier : survie selon la levée initiale (startups à un seul tour, IC 95 %)")
    save(fig, "kaplan_meier")

    # 14-15. Courbe d'apprentissage et calibration (src/compare_significance.py)
    significance_path = ROOT / "reports" / "significance.json"
    if significance_path.is_file():
        significance = json.loads(significance_path.read_text(encoding="utf-8"))
        curve = significance["learning_curve"]
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        ax.plot(curve["train_sizes"], curve["train_mean"], "o-", color=ORANGE, label="Entraînement")
        valid = np.array(curve["valid_mean"])
        std = np.array(curve["valid_std"])
        ax.plot(curve["train_sizes"], valid, "o-", color=BLUE, label="Validation croisée")
        ax.fill_between(curve["train_sizes"], valid - std, valid + std, color=BLUE, alpha=0.15)
        ax.set_xlabel("Lignes d'entraînement")
        ax.set_ylabel("F1 macro")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("Courbe d'apprentissage du modèle final")
        save(fig, "courbe_apprentissage")

        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.plot([0, 1], [0, 1], "--", color=GREY, label="Calibration parfaite")
        styles = {"stacking": (BLUE, "o"), "lightgbm": (ORANGE, "s"), "logreg_elasticnet": ("#CC79A7", "^")}
        for key, (color, marker) in styles.items():
            entry = significance["models"].get(key)
            if entry and "calibration" in entry:
                ax.plot(entry["calibration"]["predicted"], entry["calibration"]["observed"], marker=marker, color=color,
                        label=f"{entry['display_name'].split(' (')[0]} (Brier {entry['brier']:.3f})".replace(".", ","))
        ax.set_xlabel("Score moyen prédit (décile)")
        ax.set_ylabel("Part réelle de succès")
        ax.legend(frameon=False, fontsize=6.5, loc="upper left")
        ax.set_title("Calibration sur le test")
        save(fig, "calibration")

    # Chiffres utilisés dans le texte
    facts = {
        "permutation": {app_data.label(c): float(v) for c, v in zip(X_test.columns, perm.importances_mean)},
        "confusion": matrix.tolist(),
        "f1_train": float(f1_score(y_train, loaded.pipeline.predict(X_train), average="macro")),
        "survival_rows": int(len(data)),
        "survival_events": int(data["event"].sum()),
    }
    (OUT / "chiffres.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(facts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
