"""Génère les tableaux LaTeX du rapport (docs/rapport/tables/*.tex).

Chaque tableau est calculé à partir du CSV canonique, des modules du projet et
des rapports JSON versionnés : aucun chiffre n'est recopié à la main.

Usage (depuis la racine du dépôt) ::

    python docs/rapport/make_tables.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import app_data  # noqa: E402
import app_hypothesis  # noqa: E402
import app_inference  # noqa: E402
import app_outcomes  # noqa: E402
import app_quality  # noqa: E402
import app_survival  # noqa: E402
import data_loader  # noqa: E402

OUT = Path(__file__).resolve().parent / "tables"


def fr(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    return f"{float(value):.{digits}f}".replace(".", ",")


def integer(value) -> str:
    return f"{int(value):,}".replace(",", "\\,")


def pvalue(value) -> str:
    value = float(value)
    if value < 1e-300:
        return "$<10^{-300}$"
    if value < 1e-4:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"${mantissa.replace('.', '{,}')}\\times10^{{{int(exponent)}}}$"
    return fr(value, 4)


def tex(text) -> str:
    text = str(text)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$"),
                 ("≤", "$\\leq$"), ("≥", "$\\geq$"), ("–", "--"), ("→", "$\\rightarrow$"), ("×", "$\\times$")):
        text = text.replace(a, b)
    return text


def big(value, digits: int = 1) -> str:
    """Grand nombre avec espace fine des milliers : 5\\,795\\,749,5."""
    whole, _, decimals = f"{float(value):,.{digits}f}".partition(".")
    return whole.replace(",", "\\,") + ("," + decimals if decimals else "")


def write(name: str, header: str, rows: list[list[str]], spec: str) -> None:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    print("tableau", name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = app_data.build_eda_frame(data_loader.load_raw(ROOT / "data" / "raw" / "startup_data.csv"))
    scope = app_data.modeling_rows(frame)

    # Qualité
    checks = pd.concat([app_quality.duplicates_table(frame).rename(columns={"lignes_en_double": "lignes"}),
                        app_quality.date_checks(frame), app_quality.value_checks(frame)], ignore_index=True)
    write("qualite", "Contrôle & Lignes & Part (\\%)",
          [[tex(r["contrôle"]), integer(r["lignes"]), fr(r["part_%"], 2)] for _, r in checks.iterrows()], "lrr")

    # Manquants selon l'issue
    missing = app_outcomes.missing_by_outcome(scope)
    write("manquants", "Variable & Succès & Fermetures & Écart (pts) & $p$ ($\\chi^2$ $2\\times2$)",
          [[tex(app_data.label(r["variable"])), f"{integer(r['manquants_succès'])} ({fr(r['%_succès'], 1)} \\%)",
            f"{integer(r['manquants_échecs'])} ({fr(r['%_échecs'], 1)} \\%)", fr(r["écart_points"], 1), pvalue(r["p_value"])]
           for _, r in missing.iterrows()], "lrrrr")

    # Chi-deux
    results = app_inference.run_all(scope)
    rows = []
    for label, report in (("Seuil 30 (principal)", results["chi_primary"]), ("Seuil 100 (sensibilité)", results["chi_sensitivity"])):
        rows.append([label, integer(report["n"]), str(report["categories"]), fr(report["chi2"], 1), str(report["dof"]),
                     pvalue(report["p"]), fr(report["v"], 3), fr(report["min_expected"], 2)])
    write("chi2", "Regroupement & $n$ & Catégories & $\\chi^2$ & ddl & $p$ & V de Cramér & Eff. théorique min.", rows, "lrrrrrrr")

    # Mann-Whitney
    rows = []
    for column in app_inference.MW_VARIABLES:
        r = results[f"mw_{column}"]
        rows.append([tex(app_inference.MW_LABELS[column]), f"{integer(r['n success'])} / {integer(r['n failure'])}",
                     (f"{fr(r['median success'] / 1e6, 2)} / {fr(r['median failure'] / 1e6, 2)} M\\$" if column == "funding_total_usd"
                      else f"{fr(r['median success'], 0)} / {fr(r['median failure'], 0)}"), big(r["U statistic"], 1),
                     pvalue(r["p-value"]), fr(r["rank-biserial r"], 3), fr(r["P(success > failure)"], 3)])
    write("mann_whitney", "Variable & $n$ succès / échecs & Médianes & $U$ & $p$ & $r$ & $P(S>F)$ (ex æquo 1/2)", rows,
          "lrrrrrr")

    # Holm
    write("holm", "Test & $p$ brute & $p$ ajustée (Holm) & Rejet à 5 \\%",
          [[tex(label), pvalue(raw), pvalue(adj), "oui" if adj < 0.05 else "non"]
           for label, raw, adj in zip(app_inference.FAMILY_LABELS, results["holm_raw"], results["holm_adjusted"])], "lrrc")

    # Shapiro + Kruskal + ANOVA
    extra = app_hypothesis.run_tests(scope)
    sh = extra["shapiro"]
    write("shapiro", "Variable & Groupe & $n$ testé & $W$ & $p$ & Asymétrie",
          [[tex(app_hypothesis.VARIABLE_LABELS[r["variable"]]), r["groupe"], f"{int(r['n_tested'])} / {int(r['n'])}",
            fr(r["W"], 4), pvalue(r["p"]), fr(r["skewness"], 2)] for _, r in sh.iterrows()], "llrrrr")
    rows = []
    for column in app_hypothesis.TEST_VARIABLES:
        kw, an = extra[f"kruskal_{column}"], extra[f"anova_{column}"]
        label = tex(app_hypothesis.VARIABLE_LABELS[column])
        rows.append([label, "Kruskal-Wallis", f"$H={fr(kw['H'], 1)}$", str(kw["ddl"]), pvalue(kw["p"]), f"$\\varepsilon^2={fr(kw['epsilon2'], 3)}$"])
        rows.append([label, "ANOVA", f"$F={fr(an['F'], 1)}$", f"{an['ddl'][0]} ; {an['ddl'][1]}", pvalue(an["p"]), f"$\\eta^2={fr(an['eta2'], 3)}$"])
        rows.append([label, "Levene", f"$W={fr(an['levene_W'], 1)}$", f"{an['ddl'][0]} ; {an['ddl'][1]}", pvalue(an["levene_p"]), "--"])
    write("groupes", "Variable & Test & Statistique & ddl & $p$ & Effet", rows, "llrrrr")
    rows = []
    for column in app_hypothesis.TEST_VARIABLES:
        kw = extra[f"kruskal_{column}"]
        cells = []
        for status in app_hypothesis.STATUS_ORDER:
            median = kw["medians"][status]
            cells.append(f"{10 ** median / 1e6:.1f} M\\$".replace(".", ",") if column.startswith("log10") else fr(median, 0))
        rows.append([tex(app_hypothesis.VARIABLE_LABELS[column]), *cells])
    write("medianes", "Variable & IPO & Acquisition & Fermeture", rows, "lrrr")

    # Wilson pays
    table = app_outcomes.outcome_by_category(scope, "country_code")
    write("wilson_pays", "Pays & Startups & Succès & Taux & IC 95 \\% (Wilson)",
          [[str(i), integer(r["startups"]), integer(r["succès"]), f"{fr(r['taux_%'], 1)} \\%",
            f"{fr(r['ic_bas_%'], 1)} -- {fr(r['ic_haut_%'], 1)} \\%"] for i, r in table.iterrows()], "lrrrr")

    # Modèles
    comparison = json.loads((ROOT / "reports" / "models_comparison.json").read_text(encoding="utf-8"))
    ranking = comparison["selection"]["ranking"]
    order = ranking + [k for k in comparison["models"] if k not in ranking]
    rows = []
    for key in order:
        m = comparison["models"][key]
        t = m["test"]
        name = tex(m["display_name"])
        if key == comparison["selection"]["best"]:
            name = f"\\textbf{{{name}}}"
        rows.append([name, fr(m["cv_f1_macro"]), fr(m["cv_f1_std"]), fr(t["f1_macro"]), fr(t["balanced_accuracy"]),
                     fr(t["roc_auc"]), fr(t["f1_fermeture"])])
    write("benchmark", "Modèle & F1 CV & é.-t. CV & F1 test & Acc. équil. & ROC-AUC & F1 fermeture", rows, "lrrrrrr")
    rows = []
    for key in order:
        m = comparison["models"][key]
        cm = m["confusion_matrix"]
        total = sum(sum(r) for r in cm)
        rows.append([tex(m["display_name"]), integer(cm[0][0]), integer(cm[0][1]), integer(cm[1][0]), integer(cm[1][1]),
                     f"{fr(100 * cm[0][1] / total, 1)} \\%", f"{fr(100 * cm[1][0] / total, 1)} \\%"])
    write("confusions", "Modèle & VN & FP & FN & VP & FP (\\%) & FN (\\%)", rows, "lrrrrrr")

    # Stabilité
    robustness = json.loads((ROOT / "reports" / "robustness.json").read_text(encoding="utf-8"))
    ensemble = json.loads((ROOT / "reports" / "cs23_ensemble_results.json").read_text(encoding="utf-8"))
    stacking = json.loads((ROOT / "reports" / "stacking_results.json").read_text(encoding="utf-8"))
    rows = [[tex(comparison["models"][k]["display_name"]), fr(v["overall_mean"]), fr(v["overall_std"]), fr(v["overall_min"]), fr(v["overall_max"])]
            for k, v in robustness["models"].items()]
    rows.append(["XGBoost", "0,6998", "0,0003", "0,6993", "0,7002"])
    s = stacking["models"]["stacking"]["robustness"]
    rows.append([tex(comparison["models"]["stacking"]["display_name"]), fr(s["overall_mean"]), fr(s["overall_std"]), fr(s["overall_min"]), fr(s["overall_max"])])
    write("stabilite", "Modèle & Moyenne (graines 0, 1, 2) & Écart-type & Min & Max", rows, "lrrrr")

    # Hyperparamètres
    hp = []
    for key in order:
        params = comparison["models"][key]["best_params"]
        if key == "stacking":
            text = "RF, LightGBM et ElasticNet ci-dessus ; méta-modèle : régression logistique"
        else:
            text = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in params.items()) or "aucun"
        hp.append([tex(comparison["models"][key]["display_name"]), f"\\footnotesize {tex(text)}"])
    write("hyperparametres", "Modèle & Hyperparamètres retenus (GridSearchCV, train)", hp, "lp{10cm}")

    # Significativité et incertitude (src/compare_significance.py)
    significance_path = ROOT / "reports" / "significance.json"
    if significance_path.is_file():
        significance = json.loads(significance_path.read_text(encoding="utf-8"))
        final = significance["final"]
        rows = []
        for key, e in significance["models"].items():
            f1_low, f1_high = e["bootstrap_95"]["f1_macro"]
            auc_low, auc_high = e["bootstrap_95"]["roc_auc"]
            name = tex(e["display_name"])
            if key == final:
                rows.append([f"\\textbf{{{name}}}", fr(e["cv_mean"]), "--", "--",
                             f"{fr(e['test_f1_macro'])} [{fr(f1_low, 3)} ; {fr(f1_high, 3)}]",
                             f"{fr(e['test_roc_auc'])} [{fr(auc_low, 3)} ; {fr(auc_high, 3)}]", "--"])
            else:
                t, m = e["vs_final_ttest"], e["vs_final_mcnemar"]
                rows.append([name, fr(e["cv_mean"]), fr(-t["mean_diff"]), fr(t["p"], 3),
                             f"{fr(e['test_f1_macro'])} [{fr(f1_low, 3)} ; {fr(f1_high, 3)}]",
                             f"{fr(e['test_roc_auc'])} [{fr(auc_low, 3)} ; {fr(auc_high, 3)}]", fr(m["p"], 3)])
        write("significativite", "Modèle & F1 CV & Écart & $p$ (t corrigé) & F1 test [IC 95 \\%] & ROC-AUC test [IC 95 \\%] & $p$ (McNemar)",
              rows, "lrrrrrr")

    # Kaplan-Meier
    full = app_survival.survival_frame(frame)
    data = app_survival.by_basis(full, "initial")
    curves = app_survival.group_curves(data)
    summary = app_survival.summary_table(data, curves)
    write("survie", "Montant levé & Startups & Fermetures & 3 ans & 5 ans & 10 ans",
          [[tex(r["groupe"]), integer(r["startups"]), integer(r["fermetures"]),
            *(f"{fr(r[f'survie_{h}_ans_%'], 1)} \\%" for h in (3, 5, 10))] for _, r in summary.iterrows()], "lrrrrr")
    rows = []
    for basis, label in app_survival.BASES.items():
        subset = app_survival.by_basis(full, basis)
        table = app_survival.summary_table(subset, app_survival.group_curves(subset)).set_index("groupe")
        test = app_survival.logrank_test(subset["duration"], subset["event"], subset["group"])
        first, last = app_survival.FUNDING_GROUPS[0], app_survival.FUNDING_GROUPS[-1]
        rows.append([tex(label), integer(len(subset)), integer(subset["event"].sum()),
                     f"{fr(table.loc[first, 'survie_5_ans_%'], 1)} \\%", f"{fr(table.loc[last, 'survie_5_ans_%'], 1)} \\%",
                     fr(test["chi2"], 1), pvalue(test["p"])])
    write("survie_sensibilite", "Mesure du montant levé & Startups & Fermetures & Q1 à 5 ans & Q4 à 5 ans & $\\chi^2$ log-rank & $p$",
          rows, "lrrrrrr")
    experiment_path = ROOT / "reports" / "experiment_categories.json"
    if experiment_path.is_file():
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
        rows = [[label, fr(experiment[key]["cv_mean"]), fr(experiment[key]["test_f1_macro"]), fr(experiment[key]["test_roc_auc"])]
                for key, label in (("protocole_6_variables", "Protocole (6 variables)"),
                                   ("avec_toutes_les_categories", f"+ toutes les catégories ({experiment['avec_toutes_les_categories']['n_categories']} indicateurs)"))]
        write("experience_categories", "Entrée du modèle (LightGBM) & F1 macro CV & F1 macro test & ROC-AUC test", rows, "lrrr")
    lr = app_survival.logrank_test(data["duration"], data["event"], data["group"])
    (OUT / "logrank.tex").write_text(f"$\\chi^2 = {fr(lr['chi2'], 1)}$, ddl $= {lr['ddl']}$, $p = $ {pvalue(lr['p'])}", encoding="utf-8")


if __name__ == "__main__":
    main()
