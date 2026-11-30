"""Page « Modèles et prédictions par lot » : benchmark des modèles et inférence sur un CSV.

Projet : Prédiction du succès ou de l'échec des startups à partir de leurs
caractéristiques initiales.

1. **Benchmark** : les modèles comparés selon le même protocole (lu dans
   ``reports/models_comparison.json``), de la référence Zero-R aux ensembles et
   au Stacking ; matrice de confusion du modèle choisi.
2. **Prédiction par lot** : import d'un CSV, prédiction par le modèle final,
   export des prédictions en CSV.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import app_batch
import app_data
import models
import ui

GROUP_LABELS = {
    "classiques": "Référence et modèles classiques",
    "avances": "Modèles avancés",
    "ensemblistes": "Ensembles (boosting)",
    "lineaires": "Linéaire pénalisé",
    "stacking": "Stacking",
}
GROUP_COLORS = {
    "Référence et modèles classiques": "#999999",
    "Modèles avancés": "#56B4E9",
    "Ensembles (boosting)": "#E69F00",
    "Linéaire pénalisé": "#CC79A7",
    "Stacking": "#0072B2",
}


def _benchmark() -> None:
    payload = app_data.load_comparison()
    if payload is None:
        st.info("Tableau comparatif introuvable : lancer `python src/compare_models.py`.")
        return
    best = (payload.get("selection") or {}).get("best")
    rows = []
    for key, entry in payload["models"].items():
        test = entry.get("test") or {}
        rows.append(
            {
                "clé": key,
                "Modèle": ("★ " if key == best else "") + entry.get("display_name", key),
                "Famille": GROUP_LABELS.get(entry.get("group"), entry.get("group")),
                "F1 macro (CV)": entry.get("cv_f1_macro"),
                "écart-type CV": entry.get("cv_f1_std"),
                "F1 macro (test)": test.get("f1_macro"),
                "ROC-AUC (test)": test.get("roc_auc"),
                "Accuracy équilibrée (test)": test.get("balanced_accuracy"),
            }
        )
    table = pd.DataFrame(rows).sort_values("F1 macro (CV)", ascending=True, na_position="first")

    left, right = st.columns(2, gap="large")
    with left:
        figure = go.Figure()
        for family, color in GROUP_COLORS.items():
            part = table.loc[table["Famille"] == family]
            if part.empty:
                continue
            figure.add_bar(
                x=part["F1 macro (CV)"].fillna(0), y=part["Modèle"], orientation="h", name=family,
                marker_color=color,
                error_x={"type": "data", "array": part["écart-type CV"].fillna(0), "color": ui.MUTED},
                hovertemplate="%{y} : F1 macro CV %{x:.4f}<extra></extra>",
            )
        figure.update_layout(
            title="F1 macro en validation croisée (critère de choix)", barmode="overlay",
            xaxis={"title": "F1 macro (CV, train)", "range": [0.3, 0.75]}, yaxis={"title": ""},
            yaxis_categoryorder="array", yaxis_categoryarray=list(table["Modèle"]),
        )
        ui.chart(figure, key="models_cv_chart", height=220 + 32 * len(table), legend_below=True)
    with right:
        long = table.melt(id_vars=["Modèle"], value_vars=["F1 macro (test)", "ROC-AUC (test)"], var_name="métrique")
        figure = px.bar(
            long, x="value", y="Modèle", color="métrique", barmode="group", orientation="h",
            title="Évaluation unique sur le jeu de test", labels={"value": "Score (test)", "Modèle": ""},
            color_discrete_sequence=["#0072B2", "#E69F00"],
            category_orders={"Modèle": list(table["Modèle"])[::-1]},
        )
        figure.update_xaxes(range=[0.3, 0.8])
        ui.chart(figure, key="models_test_chart", height=220 + 32 * len(table), legend_below=True)

    shown = table.iloc[::-1].drop(columns="clé").copy()
    for column in ("F1 macro (CV)", "écart-type CV", "F1 macro (test)", "ROC-AUC (test)", "Accuracy équilibrée (test)"):
        shown[column] = [ui.fr_number(v, 4) if pd.notna(v) else "—" for v in shown[column]]
    st.dataframe(shown, hide_index=True)
    st.caption(
        "★ modèle final : premier selon le critère fixé à l'avance (F1 macro en validation croisée sur le train). "
        "Le test n'a servi qu'une fois, après le choix. Zero-R (classe majoritaire) est la référence à battre ; "
        "les écarts entre les meilleurs modèles sont du même ordre que l'écart-type entre folds."
    )

    _significance()

    names = {entry.get("display_name", key): key for key, entry in payload["models"].items()}
    default = list(names).index(payload["models"][best]["display_name"]) if best in payload["models"] else 0
    chosen = st.selectbox("Matrice de confusion du modèle", list(names), index=default, key="models_confusion")
    matrix = payload["models"][names[chosen]].get("confusion_matrix")
    if matrix:
        labels = ["Fermeture (0)", "Succès (1)"]
        total = sum(sum(row) for row in matrix)
        figure = go.Figure(
            go.Heatmap(
                z=matrix, x=labels, y=labels, colorscale="Blues", showscale=False,
                text=[[f"{v}<br>({100 * v / total:.1f} %)" for v in row] for row in matrix],
                texttemplate="%{text}", hovertemplate="Réel %{y}, prédit %{x} : %{z}<extra></extra>",
            )
        )
        figure.update_layout(
            title=f"{chosen} : matrice de confusion (test, 2 626 startups)",
            xaxis={"title": "Classe prédite"}, yaxis={"title": "Classe réelle", "autorange": "reversed"},
        )
        ui.chart(figure, key="models_confusion_chart", height=380, legend=False)


def _significance() -> None:
    """Tests de significativité et intervalles de confiance (reports/significance.json)."""
    payload = app_data.load_significance()
    if payload is None:
        return
    st.markdown("##### Les écarts entre les meilleurs modèles sont-ils significatifs ?")
    final = payload["final"]
    rows = []
    for key, entry in payload["models"].items():
        f1_low, f1_high = entry["bootstrap_95"]["f1_macro"]
        auc_low, auc_high = entry["bootstrap_95"]["roc_auc"]
        is_final = key == final
        rows.append(
            {
                "Modèle": ("★ " if is_final else "") + entry["display_name"],
                "F1 CV (mêmes plis)": ui.fr_number(entry["cv_mean"], 4),
                "p (t-test corrigé)": "—" if is_final else ui.fr_number(entry["vs_final_ttest"]["p"], 3),
                "F1 test [IC 95 %]": f"{ui.fr_number(entry['test_f1_macro'], 3)} [{ui.fr_number(f1_low, 3)} ; {ui.fr_number(f1_high, 3)}]",
                "ROC-AUC test [IC 95 %]": f"{ui.fr_number(entry['test_roc_auc'], 3)} [{ui.fr_number(auc_low, 3)} ; {ui.fr_number(auc_high, 3)}]",
                "p (McNemar)": "—" if is_final else ui.fr_number(entry["vs_final_mcnemar"]["p"], 3),
                "Brier": ui.fr_number(entry["brier"], 4) if "brier" in entry else "—",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Comparaison au modèle final : t-test de Nadeau-Bengio sur les mêmes 5 plis (corrige le recouvrement des plis), "
        "test exact de McNemar sur le test, intervalles de confiance par bootstrap (2 000 tirages). Aucune p-value "
        "n'est inférieure à 0,05 : les meilleurs modèles sont statistiquement équivalents ; le modèle final applique la "
        "règle fixée à l'avance. Score de Brier : erreur des probabilités (plus bas = mieux calibré)."
    )


def _batch(loaded: models.LoadedModel | None) -> None:
    st.markdown(
        "Importe un CSV de startups : le modèle final prédit chaque ligne, puis tu télécharges les résultats. "
        "Deux formats : les **six colonnes du modèle** (voir le modèle de fichier) ou un **extrait du CSV "
        "Crunchbase** (avec `category_list` et `founded_at`). Si le fichier contient `status` "
        "(ipo / acquired / closed), les prédictions sont comparées aux issues réelles."
    )
    st.download_button(
        "Télécharger le modèle de CSV", app_batch.template_csv(), file_name="modele_startups.csv",
        mime="text/csv", icon=":material/download:", key="batch_template",
    )
    if loaded is None:
        st.warning("Aucun modèle final chargé : la prédiction par lot est indisponible.", icon=":material/hourglass_top:")
        return
    uploaded = st.file_uploader("CSV à prédire", type=["csv"], key="batch_file")
    if uploaded is None:
        return
    try:
        source = app_batch.read_csv(uploaded.getvalue())
        X, mode = app_batch.prepare_batch(source)
        predictions = app_batch.predict_batch(loaded.pipeline, X, source)
    except app_batch.BatchError as error:
        st.error(str(error), icon=":material/error:")
        return
    except Exception as error:  # noqa: BLE001 - erreur affichée à l'utilisateur
        st.error(f"Prédiction impossible : {type(error).__name__} : {error}", icon=":material/error:")
        return

    successes = int((predictions["classe_prédite"] == 1).sum())
    columns = st.columns(3)
    columns[0].metric("Startups prédites", app_data.fmt_int(len(predictions)))
    columns[1].metric("Profil « sortie réussie »", app_data.fmt_pct(successes / len(predictions)))
    if "score_succès" in predictions:
        columns[2].metric("Score moyen", app_data.fmt_pct(predictions["score_succès"].mean()))
    st.caption(f"Format détecté : {mode}. Modèle : {loaded.name}.")
    incomplete = int((predictions["champs_inconnus"] >= 3).sum())
    if incomplete:
        st.warning(
            f"{incomplete} ligne(s) ont au moins 3 champs inconnus sur 6 : leur prédiction repose surtout sur "
            "des valeurs imputées.", icon=":material/warning:",
        )
    if "score_succès" in predictions:
        figure = px.histogram(
            predictions, x="score_succès", nbins=30, title="Distribution des scores prédits",
            labels={"score_succès": "Score de succès"}, color_discrete_sequence=["#0072B2"],
        )
        figure.add_vline(x=0.5, line_dash="dash", line_color=ui.INK)
        ui.chart(figure, key="batch_score_hist", height=320, legend=False)
    st.dataframe(predictions.head(500), hide_index=True)
    if len(predictions) > 500:
        st.caption("Aperçu des 500 premières lignes ; le fichier téléchargé contient tout.")
    st.download_button(
        "Télécharger les prédictions (CSV)", app_batch.to_csv(predictions), file_name="predictions_startups.csv",
        mime="text/csv", icon=":material/download:", type="primary", key="batch_download",
    )

    target = app_batch.true_target(source)
    if target is not None:
        metrics = app_batch.evaluate_batch(loaded.pipeline, X, target)
        if metrics is None:
            st.info("Le fichier contient des issues réelles, mais pas des deux classes : pas d'évaluation possible.")
        else:
            st.markdown(f"##### Évaluation sur les {app_data.fmt_int(metrics['n'])} lignes dont l'issue est connue")
            cols = st.columns(4)
            for col, (label, key) in zip(
                cols, (("F1 macro", "f1_macro"), ("Accuracy équilibrée", "balanced_accuracy"),
                       ("ROC-AUC", "roc_auc"), ("Accuracy", "accuracy"))
            ):
                col.metric(label, ui.fr_number(metrics[key], 3) if metrics[key] is not None else "—")
            st.caption(
                "Attention : si ces lignes viennent du fichier d'entraînement, le score est optimiste. "
                "Le score honnête est celui du jeu de test (tableau du benchmark)."
            )


def render(loaded: models.LoadedModel | None, error: str | None) -> None:
    st.title("Modèles et prédictions par lot")
    st.info(app_data.DISCLAIMER, icon=":material/info:")
    if error:
        st.error(f"Le modèle final n'a pas pu être chargé : {error}", icon=":material/error:")
    tab_benchmark, tab_batch = st.tabs([":material/leaderboard: Benchmark des modèles", ":material/upload_file: Prédiction par lot (CSV)"])
    with tab_benchmark:
        _benchmark()
    with tab_batch:
        _batch(loaded)
