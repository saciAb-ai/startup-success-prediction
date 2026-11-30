"""Dashboard EDA : les 6 éléments exigés et une vue géographie et tendances.

Éléments exigés : statistiques descriptives (vue d'ensemble), valeurs
manquantes, histogrammes et densités (KDE), fréquences catégorielles,
corrélations et filtres interactifs (barre latérale). Les onglets « Géographie et
tendances » et « Tests statistiques » (passation EDA, docs/handoff_eda.md) sont
des compléments. Les calculs viennent de app_data, app_insights et
app_inference, testés sans Streamlit ; ce module ne fait que l'affichage.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import app_data
import app_hypothesis
import app_inference
import app_insights
import app_outcomes
import app_quality
import app_survival
import features
import ui

NUMERIC_VARIABLES = (
    "founding_year",
    "founding_month",
    "funding_rounds",
    "funding_total_usd",
    app_data.FUNDING_LOG_COLUMN,
)
CATEGORICAL_VARIABLES = (*features.CATEGORICAL_FEATURES, "status")
NOT_MODEL_INPUTS = {"funding_rounds", "funding_total_usd", app_data.FUNDING_LOG_COLUMN}
CORRELATION_COLUMNS = ("founding_year", "founding_month", "funding_rounds", app_data.FUNDING_LOG_COLUMN, "target")
ROLE_COLORS = {
    "Entrée du modèle": ui.ACCENT,
    "Analyse seulement (exclue du modèle)": "#C9BEF7",
    "Brute (source d'une entrée)": "#A99BF2",
    "Sert uniquement à construire la cible": ui.INK,
    "Exclue du modèle (postérieure à la création)": "#8A94A6",
    "Identifiant (non utilisé)": "#C3CAD8",
    "Autre": "#DADFE9",
}
CORRELATION_SCALE = [[0.0, "#0F766E"], [0.5, "#F4F4F6"], [1.0, ui.ACCENT]]
ASSOCIATION_SCALE = [[0.0, "#F4F4F6"], [1.0, ui.ACCENT]]
SHORT_ISSUES = {
    app_data.LABEL_SUCCESS: "Succès",
    app_data.LABEL_FAILURE: "Fermeture",
    app_data.LABEL_EXCLUDED: "Actives (exclues)",
    app_data.LABEL_UNKNOWN: "Statut inconnu",
}
TABS = (
    ":material/dashboard: Vue d'ensemble",
    ":material/verified: Qualité des données",
    ":material/rule: Valeurs manquantes",
    ":material/bar_chart: Distributions",
    ":material/category: Catégories",
    ":material/hub: Corrélations",
    ":material/public: Géographie et tendances",
    ":material/science: Tests statistiques",
    ":material/timeline: Survie (Kaplan-Meier)",
)


# ------------------------------------------------------ filtres (élément 6)
def _filter_defaults(frame: pd.DataFrame):
    present = set(frame["issue"])
    issues = [issue for issue in app_data.MODELING_ISSUES if issue in present]
    years = frame["founding_year"].dropna()
    span = (int(years.min()), int(years.max())) if years.nunique() > 1 else None
    return issues, span


def _reset_filters(issues, span) -> None:
    state = st.session_state
    state["eda_issues"] = list(issues)
    state["eda_countries"] = []
    state["eda_categories"] = []
    if span is not None:
        state["eda_years"] = span
    state["eda_unknown_years"] = True
    state["eda_reset_done"] = True


def _sidebar_filters(frame: pd.DataFrame) -> pd.DataFrame:
    """Élément 6 : filtres interactifs, appliqués à tous les onglets."""
    issues, span = _filter_defaults(frame)
    state = st.session_state
    state.setdefault("eda_issues", issues)
    state.setdefault("eda_countries", [])
    state.setdefault("eda_categories", [])
    if span is not None:
        state.setdefault("eda_years", span)
    state.setdefault("eda_unknown_years", True)

    sidebar = st.sidebar
    sidebar.markdown("#### :material/tune: Filtres")
    present = set(frame["issue"])
    sidebar.multiselect(
        "Issue",
        [issue for issue in app_data.ISSUE_ORDER if issue in present],
        key="eda_issues",
        format_func=lambda issue: SHORT_ISSUES.get(issue, issue),
        placeholder="Choisir une issue",
        help="Par défaut : les startups dont l'issue est connue (sortie réussie ou fermeture).",
    )
    sidebar.multiselect(
        "Pays",
        app_data.top_values(frame, "country_code"),
        key="eda_countries",
        placeholder="Tous les pays",
        help="Tape pour chercher, par exemple USA.",
    )
    sidebar.multiselect(
        "Secteur principal",
        app_data.top_values(frame, "primary_category"),
        key="eda_categories",
        placeholder="Tous les secteurs",
        help="Première catégorie Crunchbase de la startup.",
    )
    year_range = None
    if span is not None:
        year_range = sidebar.slider("Année de création", span[0], span[1], key="eda_years")
    include_unknown = sidebar.checkbox("Inclure les années inconnues", key="eda_unknown_years")
    sidebar.button(
        "Réinitialiser les filtres",
        icon=":material/restart_alt:",
        key="eda_reset",
        on_click=_reset_filters,
        args=(issues, span),
    )
    filtered = app_data.apply_filters(
        frame,
        issues=state["eda_issues"],
        countries=state["eda_countries"],
        categories=state["eda_categories"],
        year_range=year_range,
        include_unknown_year=include_unknown,
    )
    sidebar.caption(
        f"{app_data.fmt_int(len(filtered))} startups sur {app_data.fmt_int(len(frame))} après filtrage."
    )
    if state.pop("eda_reset_done", False):
        st.toast("Filtres réinitialisés.", icon=":material/check_circle:")
    return filtered


# ------------------------------------------------------- en-tête et cartes
def _header(data: pd.DataFrame, source: str) -> None:
    st.title("Tableau de bord exploratoire (EDA)")
    st.markdown(
        "Ce qui distingue, dès leur création, les startups qui ont connu une sortie "
        f"(IPO ou acquisition) de celles qui ont fermé. Données : `{source}`."
    )
    ui.outcome_split(app_data.base_rate(data), len(app_data.modeling_rows(data)))


def _kpis(frame: pd.DataFrame, data: pd.DataFrame) -> None:
    rate = app_data.base_rate(data)
    overall = app_data.base_rate(frame)
    delta = None
    if rate is not None and overall is not None and abs(rate - overall) >= 0.0005:
        delta = f"{(rate - overall) * 100:+.1f} pts vs ensemble".replace(".", ",")
    cards = st.columns(4)
    with cards[0].container(border=True):
        st.metric(
            ":material/database: Startups affichées",
            app_data.fmt_int(len(data)),
            help=f"Sur {app_data.fmt_int(len(frame))} startups dans le fichier brut.",
        )
    with cards[1].container(border=True):
        st.metric(
            ":material/flag: Issue connue",
            app_data.fmt_int(len(app_data.modeling_rows(data))),
            help="Startups introduites en bourse, acquises ou fermées.",
        )
    with cards[2].container(border=True):
        st.metric(
            ":material/trending_up: Taux de succès",
            app_data.fmt_pct(rate),
            delta=delta,
            help="Part des IPO et acquisitions parmi les startups dont l'issue est connue.",
        )
    with cards[3].container(border=True):
        st.metric(
            ":material/public: Pays",
            app_data.fmt_int(data["country_code"].nunique()),
            help="Nombre de pays représentés dans la sélection.",
        )


# ----------------------------------------------------------------- onglets
def _overview(data: pd.DataFrame) -> None:
    """Élément 1 : statistiques descriptives."""
    ui.note(
        "Statistiques descriptives : le nombre de startups par issue, puis le résumé de chaque "
        "variable. Survole une barre pour lire la valeur exacte."
    )
    counts = data["issue"].value_counts()
    issues = [issue for issue in app_data.ISSUE_ORDER if issue in counts.index]
    figure = px.bar(
        pd.DataFrame({"issue": issues, "startups": [int(counts[issue]) for issue in issues]}),
        x="startups",
        y="issue",
        orientation="h",
        color="issue",
        text="startups",
        color_discrete_map=app_data.ISSUE_COLORS,
        title="Répartition des issues",
    )
    figure.update_traces(
        texttemplate="%{x:,}",
        textposition="inside",
        insidetextanchor="end",
        hovertemplate="%{y} : %{x:,} startups<extra></extra>",
    )
    figure.update_layout(xaxis_title="Nombre de startups", yaxis={"title": "", "categoryorder": "total ascending"})
    ui.chart(figure, key="eda_issue_chart", height=120 + 52 * len(issues), legend=False)

    # Tableaux l'un sous l'autre, en pleine largeur : aucune colonne n'est coupée.
    left = st.container()
    right = st.container()
    with left:
        st.markdown("##### Variables chiffrées")
        summary = app_data.numeric_summary(data, NUMERIC_VARIABLES)
        if not summary.empty:
            summary.index = [app_data.label(column) for column in summary.index]
            st.dataframe(ui.french_numbers(summary))
        st.caption(
            "Le financement est décrit ici mais exclu des entrées du modèle : "
            "il n'est connu qu'après la création."
        )
        share = app_data.january_share(data)
        if share is not None:
            st.caption(
                f"{app_data.fmt_pct(share)} des mois de création connus valent janvier : "
                "Crunchbase ne connaît souvent que l'année : l'équipe a donc exclu le mois des entrées du modèle."
            )
    with right:
        st.markdown("##### Variables texte")
        categorical = app_data.categorical_summary(data, CATEGORICAL_VARIABLES)
        categorical["variable"] = categorical["variable"].map(app_data.label)
        st.dataframe(
            categorical.loc[:, ["variable", "modalités", "plus fréquente", "part_%"]],
            hide_index=True,
            column_config={
                "part_%": st.column_config.ProgressColumn(
                    "Part de la plus fréquente (%)", min_value=0, max_value=100, format="%.0f"
                )
            },
        )


def _quality(data: pd.DataFrame) -> None:
    """Contrôle qualité : doublons, types et formats, cohérence des dates."""
    ui.note(
        "Contrôle qualité de la sélection : doublons, types de chaque colonne, dates illisibles ou "
        "incohérentes, valeurs impossibles. Les valeurs manquantes ont leur propre onglet. Rien n'est "
        "supprimé ici : le tableau dit ce que la préparation corrige et ce qu'elle laisse."
    )
    st.markdown("##### Doublons")
    duplicates = app_quality.duplicates_table(data)
    st.dataframe(
        duplicates.rename(columns={"contrôle": "Contrôle", "lignes_en_double": "Lignes en double", "lecture": "Lecture"}),
        hide_index=True,
        column_config={"part_%": st.column_config.NumberColumn("Part (%)", format="%.2f")},
    )
    st.caption(
        "Aucune ligne n'est entièrement dupliquée et chaque identifiant est unique : aucune suppression n'est "
        "nécessaire. Les homonymes (même nom, site différent) sont des entreprises distinctes."
    )

    st.markdown("##### Contrôles des dates et des valeurs")
    checks = pd.concat([app_quality.date_checks(data), app_quality.value_checks(data)], ignore_index=True)
    figure = px.bar(
        checks.assign(contrôle=checks["contrôle"]),
        x="lignes",
        y="contrôle",
        orientation="h",
        title="Anomalies détectées (nombre de lignes)",
        labels={"lignes": "Lignes", "contrôle": ""},
        color_discrete_sequence=[ui.FAILURE],
    )
    figure.update_yaxes(categoryorder="total ascending")
    figure.update_traces(hovertemplate="%{y} : %{x} lignes<extra></extra>")
    ui.chart(figure, key="eda_quality_chart", height=160 + 28 * len(checks), legend=False)
    st.dataframe(
        checks.rename(columns={"contrôle": "Contrôle", "lignes": "Lignes"}),
        hide_index=True,
        column_config={"part_%": st.column_config.NumberColumn("Part (%)", format="%.2f")},
    )
    st.caption(
        "Les années de création hors [1900 ; 2026] ou illisibles deviennent manquantes (features.build_features). "
        "Un premier financement antérieur à la création signale souvent une date de création approximative "
        "(1er janvier par défaut) : les dates de financement ne sont de toute façon pas des entrées du modèle."
    )

    st.markdown("##### Types et formats")
    st.dataframe(app_quality.types_table(data), hide_index=True)
    st.caption(
        "« Type stocké » : type après lecture et préparation. Les dates restent du texte dans le fichier ; seule "
        "l'année de création, convertie en nombre, entre dans le modèle."
    )


def _missing_values(data: pd.DataFrame) -> None:
    """Élément 2 : valeurs manquantes."""
    ui.note(
        "Part des cases vides dans chaque colonne. La couleur donne le rôle de la colonne ; "
        "les vides des entrées du modèle sont complétés automatiquement dans le pipeline, "
        "sur les données d'entraînement seulement."
    )
    table = app_data.missing_table(data, app_data.eda_columns(data))
    readable = table.assign(variable=table["variable"].map(app_data.label))
    figure = px.bar(
        readable,
        x="taux_%",
        y="variable",
        color="rôle",
        orientation="h",
        color_discrete_map=ROLE_COLORS,
        title="Taux de valeurs manquantes",
        labels={"taux_%": "% de cases vides", "variable": "", "rôle": "Rôle"},
    )
    figure.update_yaxes(categoryorder="total ascending")
    figure.update_traces(hovertemplate="%{y} : %{x:.1f} % de cases vides<extra></extra>")
    ui.chart(figure, key="eda_missing_chart", height=160 + 26 * len(readable))
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "taux_%": st.column_config.ProgressColumn("Cases vides (%)", min_value=0, max_value=100, format="%.0f")
        },
    )
    _missing_by_outcome(data)


def _missing_by_outcome(data: pd.DataFrame) -> None:
    """Phase 2 (ZM) : les manquants sont-ils plus fréquents chez les échecs ?"""
    st.markdown("##### Manquants selon l'issue : succès contre échecs")
    scope = app_data.modeling_rows(data)
    table = app_outcomes.missing_by_outcome(scope)
    if table.empty:
        st.info("Il faut des succès et des échecs dans la sélection pour comparer leurs manquants.")
        return
    names = table["variable"].map(app_data.label)
    long = pd.concat(
        [
            pd.DataFrame({"variable": names, "issue": app_data.LABEL_SUCCESS, "pct": table["%_succès"]}),
            pd.DataFrame({"variable": names, "issue": app_data.LABEL_FAILURE, "pct": table["%_échecs"]}),
        ]
    )
    figure = px.bar(
        long,
        x="pct",
        y="variable",
        color="issue",
        barmode="group",
        orientation="h",
        color_discrete_map=app_data.ISSUE_COLORS,
        title="Part de valeurs manquantes parmi les succès et parmi les échecs",
        labels={"pct": "% de cases vides", "variable": "", "issue": "Issue"},
        category_orders={"variable": list(names)},
    )
    figure.update_traces(hovertemplate="%{y} : %{x:.1f} % de cases vides<extra>%{fullData.name}</extra>")
    ui.chart(figure, key="eda_missing_outcome_chart", height=200 + 40 * len(table))
    shown = pd.DataFrame(
        {
            "Variable": names,
            "Manquants succès": [
                f"{app_data.fmt_int(n)} ({app_inference.fr_fixed(pct, 1)} %)"
                for n, pct in zip(table["manquants_succès"], table["%_succès"])
            ],
            "Manquants échecs": [
                f"{app_data.fmt_int(n)} ({app_inference.fr_fixed(pct, 1)} %)"
                for n, pct in zip(table["manquants_échecs"], table["%_échecs"])
            ],
            "Écart (points)": [f"{value:+.1f}".replace(".", ",") for value in table["écart_points"]],
            "p-value (chi-deux 2 × 2)": [app_inference.format_p(value) for value in table["p_value"]],
        }
    )
    st.dataframe(shown, hide_index=True)
    st.caption(
        "Écart positif : l'information manque plus souvent chez les startups fermées. C'est un biais de collecte, "
        "pas une cause : une startup fermée a souvent une fiche Crunchbase moins complète. Conséquences : les tests "
        "sur valeurs observées peuvent être biaisés, et le modèle apprend en partie que « information inconnue » "
        "va avec la fermeture (modalité « Inconnu » du pipeline)."
    )


def _distributions(data: pd.DataFrame) -> None:
    """Élément 3 : histogrammes et densités (KDE)."""
    ui.note(
        "Compare la forme des distributions : sorties réussies en bleu, fermetures en vermillon. "
        "La boîte du haut résume chaque groupe (médiane et quartiles). Clique sur un nom de la "
        "légende pour masquer un groupe."
    )
    options = [column for column in NUMERIC_VARIABLES if column in data.columns]
    column = (
        st.pills("Variable", options, default=options[0], format_func=app_data.label, key="eda_numeric")
        or options[0]
    )
    left, right = st.columns([2, 3], gap="large")
    with left:
        mode = (
            st.segmented_control("Affichage", ["Densité", "Effectifs"], default="Densité", key="eda_hist_mode")
            or "Densité"
        )
    with right:
        bins = st.slider("Nombre de classes", 10, 100, 40, key="eda_bins")
    subset = data.loc[data[column].notna(), [column, "issue"]].copy()
    if subset.empty:
        st.info("Aucune valeur pour cette variable avec les filtres actuels.")
        return
    subset[column] = subset[column].astype("float64")
    density = mode == "Densité"
    figure = px.histogram(
        subset,
        x=column,
        color="issue",
        nbins=bins,
        barmode="overlay",
        opacity=0.6,
        marginal="box",
        histnorm="probability density" if density else None,
        color_discrete_map=app_data.ISSUE_COLORS,
        category_orders={"issue": list(app_data.ISSUE_ORDER)},
        labels={column: app_data.label(column), "issue": "Issue"},
        title=f"Distribution : {app_data.label(column)}",
    )
    if density:
        for issue, group in subset.groupby("issue"):
            curve = app_data.gaussian_kde(group[column])
            if curve is not None:
                grid, values = curve
                figure.add_trace(
                    go.Scatter(
                        x=grid,
                        y=values,
                        mode="lines",
                        name=f"Densité lissée ({issue})",
                        line={"color": app_data.ISSUE_COLORS.get(issue, ui.INK), "width": 2.5},
                    )
                )
    figure.update_layout(yaxis_title="Densité" if density else "Nombre de startups")
    ui.chart(figure, key="eda_distribution_chart", height=480)
    st.dataframe(ui.french_numbers(subset.groupby("issue")[column].describe()))
    if column in NOT_MODEL_INPUTS:
        st.caption("Variable exclue des entrées du modèle (connue après la création) : affichée pour la description.")
    if column == "funding_total_usd":
        st.caption("Distribution très étirée : préfère la version log10 du financement.")


def _categories(data: pd.DataFrame) -> None:
    """Élément 4 : fréquences catégorielles."""
    ui.note(
        "Effectifs de chaque modalité, découpés par issue. En pourcentages, chaque barre fait 100 % : "
        "compare directement la part de succès. « Autres » regroupe les modalités rares."
    )
    column = (
        st.pills(
            "Variable", CATEGORICAL_VARIABLES, default="country_code", format_func=app_data.label, key="eda_categorical"
        )
        or "country_code"
    )
    left, right = st.columns([2, 3], gap="large")
    with left:
        mode = (
            st.segmented_control("Échelle", ["Effectifs", "Pourcentages"], default="Effectifs", key="eda_freq_mode")
            or "Effectifs"
        )
    with right:
        top_n = st.slider("Modalités affichées", 5, 30, 12, key="eda_top_n")
    table = app_data.frequency_by_issue(data, column, top_n=top_n)
    issues = [issue for issue in app_data.ISSUE_ORDER if issue in table.columns]
    long = table[issues].reset_index().melt(id_vars=column, var_name="issue", value_name="startups")
    percent = mode == "Pourcentages"
    if percent:
        long["valeur"] = 100 * long["startups"] / long.groupby(column)["startups"].transform("sum")
    else:
        long["valeur"] = long["startups"]
    figure = px.bar(
        long,
        x="valeur",
        y=column,
        color="issue",
        orientation="h",
        color_discrete_map=app_data.ISSUE_COLORS,
        category_orders={column: [str(value) for value in table.index][::-1], "issue": issues},
        labels={column: "", "issue": "Issue", "valeur": "% de la modalité" if percent else "Nombre de startups"},
        title=f"{app_data.label(column)} : répartition des issues",
    )
    figure.update_layout(barmode="stack")
    figure.update_traces(
        hovertemplate="%{y}<br>%{fullData.name} : %{x:.1f} %<extra></extra>"
        if percent
        else "%{y}<br>%{fullData.name} : %{x:,} startups<extra></extra>"
    )
    ui.chart(figure, key="eda_frequency_chart", height=150 + 30 * len(table))
    st.dataframe(
        table,
        column_config={
            "taux_succès_%": st.column_config.ProgressColumn(
                "Taux de succès (%)", min_value=0, max_value=100, format="%.0f"
            ),
            "total": st.column_config.NumberColumn("Total"),
            "issue_connue": st.column_config.NumberColumn("Issue connue"),
        },
    )


def _correlations(data: pd.DataFrame) -> None:
    """Élément 5 : corrélations."""
    ui.note(
        "Chaque case mesure le lien entre deux variables. Variables chiffrées : de -1 à +1, "
        "proche de 0 = pas de lien. Variables texte (V de Cramér) : de 0 à 1. "
        "Un lien n'est pas une cause."
    )
    method = (
        st.segmented_control(
            "Méthode",
            ["spearman", "pearson"],
            default="spearman",
            key="eda_corr_method",
            format_func=lambda name: "Spearman (rangs)" if name == "spearman" else "Pearson (linéaire)",
        )
        or "spearman"
    )
    left, right = st.columns(2, gap="large")
    with left:
        corr = app_data.correlation_matrix(data, CORRELATION_COLUMNS, method=method)
        if corr.shape[0] >= 2:
            names = [app_data.label(column) for column in corr.columns]
            figure = px.imshow(
                corr.to_numpy(),
                x=names,
                y=names,
                zmin=-1,
                zmax=1,
                color_continuous_scale=CORRELATION_SCALE,
                text_auto=".2f",
                aspect="auto",
                title="Variables chiffrées",
            )
            ui.chart(figure, key="eda_corr_chart", height=470, legend=False)
        else:
            st.info("Pas assez de valeurs numériques avec ces filtres.")
    with right:
        categorical = data.assign(target=data["target"].astype("string"))
        cramer = app_data.cramers_v_matrix(categorical, [*features.CATEGORICAL_FEATURES, "target"], top_n=20)
        names = [app_data.label(column) for column in cramer.columns]
        figure = px.imshow(
            cramer.to_numpy(),
            x=names,
            y=names,
            zmin=0,
            zmax=1,
            color_continuous_scale=ASSOCIATION_SCALE,
            text_auto=".2f",
            aspect="auto",
            title="Variables texte (V de Cramér)",
        )
        ui.chart(figure, key="eda_cramer_chart", height=470, legend=False)
    st.caption(
        "Le financement est exclu du modèle parce qu'il est connu après la création, pas à cause de "
        "sa corrélation avec la cible. Les variables géographiques sont fortement liées entre elles."
    )


def _geography(data: pd.DataFrame) -> None:
    """Complément : carte des taux de succès et évolution par année de création."""
    ui.note(
        "La carte colore chaque pays selon son taux de succès : bleu au-dessus de la moyenne de la "
        "sélection, vermillon en dessous. Survole un pays pour ses chiffres ; molette pour zoomer."
    )
    min_count = st.slider("Nombre minimum de startups par pays", 5, 100, 20, step=5, key="eda_min_country")
    countries = app_insights.success_by_country(data, min_count=min_count)
    base = app_data.base_rate(data)
    if countries.empty or base is None:
        st.info("Aucun pays n'atteint ce minimum avec les filtres actuels.")
    else:
        figure = px.choropleth(
            countries,
            locations="country_code",
            locationmode="ISO-3",
            color="taux_succès",
            hover_name="country_code",
            hover_data={"startups": True, "taux_succès": ":.1f", "country_code": False},
            color_continuous_scale=ui.DIVERGING_SCALE,
            color_continuous_midpoint=100 * base,
            labels={"taux_succès": "Succès (%)", "startups": "Startups"},
            title="Taux de succès par pays",
        )
        figure.update_geos(
            projection_type="natural earth",
            showframe=False,
            showcoastlines=False,
            showcountries=True,
            countrycolor="#FFFFFF",
            showland=True,
            landcolor="#E6EAF1",
            bgcolor="rgba(0,0,0,0)",
        )
        ui.chart(figure, key="eda_world_map", height=460, legend=False)

    trend = app_insights.success_by_year(data, min_count=20)
    if trend.empty:
        return
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_bar(
        x=trend["founding_year"], y=trend["succès"], name="Sorties réussies", marker_color=ui.SUCCESS, secondary_y=False
    )
    figure.add_bar(
        x=trend["founding_year"], y=trend["échecs"], name="Fermetures", marker_color=ui.FAILURE, secondary_y=False
    )
    figure.add_scatter(
        x=trend["founding_year"],
        y=trend["taux_succès"],
        name="Taux de succès (%)",
        mode="lines+markers",
        line={"color": ui.INK, "width": 2},
        marker={"size": 5},
        connectgaps=False,
        secondary_y=True,
    )
    figure.update_layout(
        barmode="stack", hovermode="x unified", title="Startups par année de création et taux de succès"
    )
    figure.update_yaxes(title_text="Startups", secondary_y=False)
    figure.update_yaxes(title_text="Taux de succès (%)", range=[0, 100], showgrid=False, secondary_y=True)
    figure.update_xaxes(title_text="Année de création", rangeslider={"visible": True, "thickness": 0.08})
    ui.chart(figure, key="eda_trend_chart", height=480)
    st.caption(
        "Glisse les poignées sous le graphique pour choisir une période. Pas de taux pour les années "
        "de moins de 20 startups. Les startups récentes ont eu moins de temps pour connaître une "
        "issue : la fin de la courbe se lit avec prudence."
    )


def _expected_warning(report, name: str) -> None:
    """Avertit quand l'approximation du chi-deux est fragile (règle de Cochran)."""
    if not isinstance(report, dict):
        return
    if report["cells_below_1"] > 0:
        st.error(
            f"{name} : {report['cells_below_1']} case(s) ont un effectif attendu inférieur à 1. "
            "L'approximation du chi-deux n'est pas fiable : ne pas interpréter la p-value.",
            icon=":material/error:",
        )
    elif report["cells_below_5"] > 0:
        st.warning(
            f"{name} : {report['cells_below_5']} case(s) ont un effectif attendu inférieur à 5 "
            "(règle de Cochran). La p-value est approximative : à lire avec prudence.",
            icon=":material/warning:",
        )


def _residual_chart(report: dict) -> None:
    residuals = report["residuals"].head(15).iloc[::-1]
    names = [app_inference.OTHER_DISPLAY if name == app_inference.OTHER else str(name) for name in residuals.index]
    chart_data = pd.DataFrame(
        {
            "secteur": names,
            "résidu": residuals.to_numpy(),
            "sens": ["Plus de succès qu'attendu" if value > 0 else "Moins de succès qu'attendu" for value in residuals],
        }
    )
    figure = px.bar(
        chart_data,
        x="résidu",
        y="secteur",
        orientation="h",
        color="sens",
        color_discrete_map={"Plus de succès qu'attendu": ui.SUCCESS, "Moins de succès qu'attendu": ui.FAILURE},
        labels={"résidu": "Résidu de Pearson (colonne succès)", "secteur": "", "sens": ""},
        title="Secteurs qui portent l'association (15 plus forts résidus)",
    )
    figure.update_traces(hovertemplate="%{y} : résidu %{x:.2f}<extra></extra>")
    figure.add_vline(x=0, line_color=ui.INK, line_width=1)
    ui.chart(figure, key="eda_residual_chart", height=140 + 26 * len(chart_data))


def _inference(data: pd.DataFrame) -> None:
    """Complément : tests statistiques formels (passation EDA de ZM, Phase 1)."""
    ui.note(
        "Tests d'hypothèse sur les startups dont l'issue est connue : le secteur est-il lié à l'issue ? "
        "L'année de création et le financement diffèrent-ils entre succès et fermetures ? "
        "Une p-value dit si une différence est probable ; la taille d'effet dit si elle est grande. "
        "Un lien n'est pas une cause."
    )
    if not app_inference.scipy_available():
        st.error(app_inference.SCIPY_MISSING, icon=":material/error:")
        return
    scope = app_data.modeling_rows(data)
    if scope.empty or scope["target"].nunique() < 2:
        st.info("Aucune startup avec une issue connue dans cette sélection.")
        return
    successes = int(scope["target"].eq(1).sum())
    st.caption(
        f"Périmètre : {app_data.fmt_int(len(scope))} startups avec issue connue "
        f"({app_data.fmt_int(successes)} succès, {app_data.fmt_int(len(scope) - successes)} échecs), après filtres. "
        "Les tests sont recalculés sur la sélection filtrée. Les valeurs de référence (en bas de l'onglet) "
        "portent sur l'ensemble labellisé complet (13 129 startups) : un écart est attendu lorsque des "
        "filtres sont actifs."
    )
    results = app_inference.run_all(scope)
    primary, sensitivity = results["chi_primary"], results["chi_sensitivity"]

    st.markdown("##### 1. Secteur principal et issue : test du chi-deux")
    st.markdown(
        "H0 : le secteur et l'issue sont indépendants. Les secteurs de moins de 30 startups sont "
        "regroupés dans « Autres » ; le seuil de 100 sert d'analyse de sensibilité. Les secteurs "
        "manquants sont exclus (ce n'est pas une modalité)."
    )
    if isinstance(primary, str):
        st.info(primary)
    else:
        st.dataframe(app_inference.chi_table(primary, sensitivity))
        if isinstance(sensitivity, str):
            st.caption(f"Sensibilité (< 100 lignes) non calculable : {sensitivity}")
        _expected_warning(primary, "Spécification primaire")
        _expected_warning(sensitivity, "Sensibilité")
        st.markdown(
            f"V de Cramér = {app_inference.fr_fixed(primary['v'], 4)} : de 0 (aucun lien) à 1. "
            "Repère indicatif : 0,1 petit, 0,3 modéré, 0,5 grand."
        )
        _residual_chart(primary)
        st.dataframe(app_inference.residual_table(primary), hide_index=True)
        st.caption(
            "Résidu positif : le secteur compte plus de succès que si l'issue ne dépendait pas du secteur ; "
            "négatif : moins. « Autres » mélange les petits secteurs : ce n'est pas un vrai secteur."
        )

    st.markdown("##### 2. Année de création et financement : tests de Mann-Whitney")
    st.markdown(
        "H0 : succès et échecs ont la même distribution. Test bilatéral, sans hypothèse de normalité, "
        "sur les valeurs observées seulement (aucune imputation)."
    )
    reports = [results[f"mw_{column}"] for column in app_inference.MW_VARIABLES]
    labels = [app_inference.MW_LABELS[column] for column in app_inference.MW_VARIABLES]
    st.dataframe(app_inference.mw_table(reports, labels), hide_index=True)
    for report, name in zip(reports, labels):
        if isinstance(report, dict):
            st.markdown("- " + app_inference.mw_reading(report))
        else:
            st.info(f"{name} : {report}")
    st.caption(
        "r de rang-bisérial : de -1 à +1 ; négatif = valeurs plus petites chez les succès. "
        "Le financement est décrit ici mais reste interdit en entrée du modèle (connu après la création)."
    )

    st.markdown("##### 3. Correction de Holm (trois tests primaires)")
    st.dataframe(app_inference.holm_table(results["holm_raw"], results["holm_adjusted"]), hide_index=True)
    available = int(pd.notna(results["holm_raw"]).sum())
    if available < len(app_inference.FAMILY_LABELS):
        st.caption(f"Famille réduite : la correction porte sur les {available} test(s) calculable(s).")
    st.caption(
        "Faire trois tests augmente le risque d'un faux positif ; Holm ajuste les p-values pour garder "
        "ce risque global sous 5 %. La sensibilité (< 100 lignes) n'en fait pas partie."
    )

    _wilson_section(scope)
    _complementary_tests(scope)

    with st.expander("Interprétation et limites", icon=":material/lightbulb:"):
        st.markdown(
            "- **Signification ≠ importance** : sur un grand échantillon (13 129 startups sans filtre), même un petit lien est "
            "significatif. Lire le V de Cramér, le r de rang-bisérial et P(succès > échec).\n"
            "- **Biais de sélection** : données observationnelles ; les startups encore actives sont exclues "
            "et le contraste compare IPO/acquisition à fermeture.\n"
            "- **Valeurs manquantes inégales** : l'année manque plus souvent chez les échecs (34,8 %) que chez "
            "les succès (22,6 %), le financement aussi (21,3 % contre 12,3 %). Les résultats portent sur les "
            "valeurs observées (détail par variable : onglet « Valeurs manquantes »).\n"
            "- **Intervalles de Wilson** : des intervalles qui se chevauchent signalent une différence non "
            "établie ; ils ne remplacent pas un test formel entre deux pays ou deux secteurs.\n"
            "- **Fenêtre d'observation** : instantané vers 2016 ; les startups récentes ont eu moins de temps "
            "pour être rachetées.\n"
            "- **Regroupement** : le chi-deux dépend du seuil choisi ; la sensibilité (< 100) le vérifie.\n"
            "- **Variables interdites** : le financement et l'année séparent fortement les issues, mais le "
            "financement est connu après la création : c'est un signal de fuite, pas une piste pour le modèle.\n"
            "- **Aucune causalité** : ces tests décrivent des associations, ils n'expliquent pas pourquoi une "
            "startup réussit."
        )

    with st.expander("Valeurs de référence (ensemble labellisé)", icon=":material/fact_check:"):
        st.caption(
            "Résultats du notebook EDA (notebooks/01_eda.ipynb, §17) sur les 13 129 startups labellisées, "
            "sans filtre. Ils ne sont pas recalculés."
        )
        st.dataframe(app_inference.reference_chi_table())
        st.dataframe(app_inference.reference_mw_table(), hide_index=True)
        st.dataframe(app_inference.reference_holm_table(), hide_index=True)
        country = app_outcomes.REFERENCE_COUNTRY
        missing = app_outcomes.REFERENCE_MISSING
        st.markdown(
            f"- Pays d'au moins 100 startups : {country['levels']} (couverture "
            f"{app_inference.fr_fixed(100 * country['coverage'], 1)} %) ; USA "
            f"{app_inference.fr_fixed(country['USA']['taux_%'], 1)} % "
            f"[{app_inference.fr_fixed(country['USA']['ic_bas_%'], 1)} ; {app_inference.fr_fixed(country['USA']['ic_haut_%'], 1)}], "
            f"Russie {app_inference.fr_fixed(country['RUS']['taux_%'], 1)} % "
            f"[{app_inference.fr_fixed(country['RUS']['ic_bas_%'], 1)} ; {app_inference.fr_fixed(country['RUS']['ic_haut_%'], 1)}].\n"
            f"- Secteurs d'au moins 100 startups : {app_outcomes.REFERENCE_CATEGORY['levels']} (couverture "
            f"{app_inference.fr_fixed(100 * app_outcomes.REFERENCE_CATEGORY['coverage'], 1)} %).\n"
            f"- Année manquante : {app_inference.fr_fixed(missing['founding_year']['%_échecs'], 1)} % des échecs contre "
            f"{app_inference.fr_fixed(missing['founding_year']['%_succès'], 1)} % des succès ; financement manquant : "
            f"{app_inference.fr_fixed(missing['funding_total_usd']['%_échecs'], 1)} % contre "
            f"{app_inference.fr_fixed(missing['funding_total_usd']['%_succès'], 1)} % (notebook §15.4-15.7)."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    (app_inference.OTHER_DISPLAY if name == app_inference.OTHER else name, value)
                    for name, value in app_inference.REFERENCE_RESIDUALS
                ],
                columns=["Secteur", "Résidu de Pearson (succès)"],
            ),
            hide_index=True,
        )


def _complementary_tests(scope: pd.DataFrame) -> None:
    """Shapiro-Wilk, Kruskal-Wallis, ANOVA et Levene (normalité et comparaison de trois issues)."""
    st.markdown("##### 5. Tests complémentaires : normalité, Kruskal-Wallis et ANOVA")
    st.markdown(
        "**Shapiro-Wilk** (H0 : la variable suit une loi normale) vérifie s'il faut des tests non "
        "paramétriques. **Kruskal-Wallis** (H0 : même distribution dans les trois issues brutes : IPO, "
        "acquisition, fermeture) prolonge Mann-Whitney à trois groupes. L'**ANOVA** (H0 : même moyenne) en "
        "est la version paramétrique ; **Levene** (H0 : variances égales ; centré sur la médiane) vérifie l'une de "
        "ses conditions."
    )
    try:
        results = app_hypothesis.run_tests(scope)
    except app_hypothesis.HypothesisError as error:
        st.info(str(error))
        return
    if not results["shapiro"].empty:
        st.dataframe(app_hypothesis.shapiro_display(results["shapiro"]), hide_index=True)
        st.caption(
            "Shapiro-Wilk est calculé sur 5 000 valeurs au plus (tirage aléatoire, graine 42). Sur de grands "
            "échantillons, il rejette même de petits écarts à la normalité : l'asymétrie aide à juger leur ampleur."
        )
    group_table = app_hypothesis.group_tests_display(results)
    if not group_table.empty:
        st.dataframe(group_table, hide_index=True)
    medians = app_hypothesis.medians_display(results)
    if not medians.empty:
        st.dataframe(medians, hide_index=True)
    shapiro_p = results["shapiro"]["p"].dropna() if "p" in results["shapiro"].columns else pd.Series(dtype=float)
    levene_p = [
        results[f"anova_{column}"]["levene_p"]
        for column in app_hypothesis.TEST_VARIABLES
        if isinstance(results.get(f"anova_{column}"), dict)
    ]
    normal_rejected = bool((shapiro_p < 0.05).any())
    variance_rejected = any(value < 0.05 for value in levene_p)
    if normal_rejected or variance_rejected:
        reading = (
            "Lecture : sur cette sélection, la normalité et/ou l'égalité des variances est rejetée ; "
            "la conclusion repose sur Kruskal-Wallis et l'ANOVA est donnée pour comparaison. "
        )
    elif not shapiro_p.empty or levene_p:
        reading = (
            "Lecture : sur cette sélection, les conditions de l'ANOVA ne sont pas rejetées ; "
            "Kruskal-Wallis et ANOVA conduisent à la même lecture. "
        )
    else:
        reading = (
            "Lecture : les tests de normalité et de variances ne sont pas calculables sur cette sélection ; "
            "interpréter avec prudence. "
        )
    st.caption(
        reading
        + "ε² et η² mesurent la part de variation expliquée par l'issue "
        "(repères : 0,01 petit, 0,06 moyen, 0,14 grand). Ces tests complémentaires ne font pas partie de la famille "
        "Holm (trois tests primaires). Le financement reste interdit en entrée du modèle."
    )


WILSON_CHOICES = {"Pays": "country_code", "Secteur principal": "primary_category"}


def _wilson_section(scope: pd.DataFrame) -> None:
    """Phase 2 (ZM) : taux de succès par pays / secteur avec IC de Wilson 95 %."""
    st.markdown("##### 4. Taux de succès par pays et par secteur : intervalles de confiance")
    st.markdown(
        "Chaque point est le taux de succès d'un groupe ; le trait montre l'intervalle de confiance de "
        "Wilson à 95 % (la plage plausible du vrai taux). Plus le groupe est petit, plus le trait est long. "
        "La ligne pointillée est le taux moyen de la sélection."
    )
    left, right = st.columns([1, 1])
    choice = left.radio("Regrouper par", list(WILSON_CHOICES), horizontal=True, key="eda_wilson_by")
    min_rows = right.slider(
        "Minimum de startups par groupe", 30, 500, app_outcomes.WILSON_MIN_ROWS, step=10, key="eda_wilson_min"
    )
    column = WILSON_CHOICES[choice]
    table = app_outcomes.outcome_by_category(scope, column, min_rows=min_rows)
    if table.empty:
        st.info(f"Aucun groupe n'atteint {min_rows} startups avec les filtres actuels.")
        return
    total_groups = len(table)
    covered = app_outcomes.coverage(scope, column, table)
    table = table.head(20)
    ordered = table.sort_values("taux_%")
    labels = [str(name) for name in ordered.index]
    base = 100 * float(scope["target"].mean())
    figure = go.Figure(
        go.Scatter(
            x=ordered["taux_%"],
            y=labels,
            mode="markers",
            marker={"size": 9, "color": [ui.SUCCESS if rate >= base else ui.FAILURE for rate in ordered["taux_%"]]},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": ordered["ic_haut_%"] - ordered["taux_%"],
                "arrayminus": ordered["taux_%"] - ordered["ic_bas_%"],
                "color": ui.MUTED,
                "thickness": 1.5,
            },
            customdata=ordered[["startups", "ic_bas_%", "ic_haut_%"]].to_numpy(),
            hovertemplate="%{y} : %{x:.1f} % de succès<br>IC 95 % : %{customdata[1]:.1f} – %{customdata[2]:.1f} %"
            "<br>%{customdata[0]} startups<extra></extra>",
        )
    )
    figure.add_vline(x=base, line_dash="dash", line_color=ui.INK)
    figure.update_layout(
        title=f"Taux de succès par {choice.lower()} (IC de Wilson 95 %)",
        xaxis={"title": "Taux de succès (%)", "range": [0, 100]},
        yaxis={"title": ""},
        showlegend=False,
    )
    ui.chart(figure, key="eda_wilson_chart", height=160 + 28 * len(table), legend=False)
    shown_note = " ; les 20 plus grands sont affichés" if total_groups > 20 else ""
    st.caption(
        f"{total_groups} groupe(s) d'au moins {min_rows} startups, soit {app_data.fmt_pct(covered)} des startups "
        f"labellisées dont le {choice.lower()} est connu{shown_note}. Des intervalles qui se chevauchent : "
        "différence non établie. Le pays ou le secteur résume beaucoup d'autres facteurs : aucune lecture causale."
    )
    st.dataframe(
        pd.DataFrame(
            {
                choice: [str(name) for name in table.index],
                "Startups": [app_data.fmt_int(n) for n in table["startups"]],
                "Succès": [app_data.fmt_int(n) for n in table["succès"]],
                "Taux de succès": [f"{app_inference.fr_fixed(v, 1)} %" for v in table["taux_%"]],
                "IC 95 % (Wilson)": [
                    f"{app_inference.fr_fixed(low, 1)} – {app_inference.fr_fixed(high, 1)} %"
                    for low, high in zip(table["ic_bas_%"], table["ic_haut_%"])
                ],
            }
        ),
        hide_index=True,
    )


SURVIVAL_COLORS = ("#D55E00", "#E69F00", "#56B4E9", "#0072B2")


def _survival(frame: pd.DataFrame) -> None:
    """Courbes de Kaplan-Meier par montant levé, test du log-rank."""
    ui.note(
        "Probabilité qu'une startup soit encore ouverte au bout de t années, selon le montant levé. Contrairement "
        "au reste du dashboard, toutes les issues sont utilisées, y compris les startups actives (operating) : elles "
        "sont « censurées », c'est-à-dire suivies jusqu'à la fin des données."
    )
    basis = st.radio(
        "Mesure du montant levé",
        list(app_survival.BASES),
        format_func=app_survival.BASES.get,
        horizontal=True,
        key="eda_survival_basis",
        help="Le fichier ne donne pas le montant de chaque tour : la levée initiale n'est connue exactement que pour "
        "les startups qui n'ont fait qu'un seul tour. Les deux autres mesures servent d'analyse de sensibilité.",
    )
    state = st.session_state
    scope = app_data.apply_filters(
        frame,
        issues=sorted(set(frame["issue"])),
        countries=state.get("eda_countries", []),
        categories=state.get("eda_categories", []),
        year_range=state.get("eda_years"),
        include_unknown_year=state.get("eda_unknown_years", True),
    )
    data = app_survival.by_basis(app_survival.survival_frame(scope), basis)
    if data.empty or data["event"].sum() == 0 or data["group"].nunique() < 2:
        st.info("Pas assez de startups avec une date de création, un montant levé et des fermetures dans cette sélection.")
        return
    curves = app_survival.group_curves(data)
    figure = go.Figure()
    for color, (group, curve) in zip(SURVIVAL_COLORS, curves.items()):
        curve = curve.loc[curve["time"] <= 25]
        figure.add_scatter(
            x=list(curve["time"]) + list(curve["time"])[::-1],
            y=list(100 * curve["ci_high"]) + list(100 * curve["ci_low"])[::-1],
            fill="toself", line={"width": 0, "shape": "hv"}, fillcolor=color, opacity=0.15,
            hoverinfo="skip", showlegend=False,
        )
        figure.add_scatter(
            x=curve["time"], y=100 * curve["survival"], mode="lines", name=group,
            line={"color": color, "width": 2.5, "shape": "hv"},
            customdata=curve[["at_risk"]].to_numpy(),
            hovertemplate=group + " : %{y:.1f} % encore ouvertes après %{x:.1f} ans"
            "<br>%{customdata[0]} startups encore suivies<extra></extra>",
        )
    figure.update_layout(
        title=f"Survie (encore ouvertes) — {app_survival.BASES[basis].split(' (')[0].lower()} — Kaplan-Meier, IC 95 %",
        xaxis={"title": "Années depuis la création", "range": [0, 25]},
        yaxis={"title": "Startups encore ouvertes (%)"},
        legend={"title": ""},
    )
    ui.chart(figure, key="eda_survival_chart", height=480)

    table = app_survival.summary_table(data, curves)
    st.dataframe(
        pd.DataFrame(
            {
                "Montant levé": table["groupe"],
                "Startups": [app_data.fmt_int(n) for n in table["startups"]],
                "Fermetures": [app_data.fmt_int(n) for n in table["fermetures"]],
                **{
                    f"Ouvertes à {h} ans": [f"{app_inference.fr_fixed(v, 1)} %" for v in table[f"survie_{h}_ans_%"]]
                    for h in (3, 5, 10)
                },
            }
        ),
        hide_index=True,
    )
    try:
        test = app_survival.logrank_test(data["duration"], data["event"], data["group"])
        st.markdown(
            f"**Test du log-rank** (H0 : même courbe de survie dans tous les groupes) : "
            f"χ² = {app_inference.fr_fixed(test['chi2'], 1)}, ddl = {test['ddl']}, "
            f"p = {app_inference.format_p(test['p'])}."
        )
    except ValueError as error:
        st.info(str(error))
    st.caption(
        f"{app_data.fmt_int(len(data))} startups, {app_data.fmt_int(int(data['event'].sum()))} fermetures. "
        "Lecture et limites : le fichier ne contient pas de date de fermeture ; une fermeture est datée par la "
        "dernière levée de fonds (dernier signe d'activité), ce qui avance la date réelle. Les rachats et les "
        "introductions en bourse sortent du suivi (censure). Le montant levé est connu après coup : c'est une "
        "description, pas une variable du modèle, et une startup qui dure lève aussi plus de tours (lien dans les "
        "deux sens). Aucune lecture causale."
    )


def _preview(data: pd.DataFrame) -> None:
    columns = [column for column in ("name", *features.FEATURE_COLUMNS, "status", "issue") if column in data.columns]
    with st.expander("Données filtrées", icon=":material/table_view:"):
        st.dataframe(data.loc[:, columns].head(200), hide_index=True)
        st.download_button(
            "Télécharger la sélection (CSV)",
            data=data.loc[:, columns].to_csv(index=False).encode("utf-8"),
            file_name="startups_selection.csv",
            mime="text/csv",
            icon=":material/download:",
            key="eda_download",
        )
        st.caption("Le tableau montre les 200 premières lignes ; le fichier contient toute la sélection.")


def render(frame: pd.DataFrame, source: str) -> None:
    """Affiche le dashboard EDA complet."""
    data = _sidebar_filters(frame)
    _header(data, source)
    if data.empty:
        st.warning(
            "Aucune startup ne correspond aux filtres : élargis la sélection ou clique sur « Réinitialiser les filtres »."
        )
        return
    _kpis(frame, data)
    tabs = st.tabs(list(TABS))
    sections = (
        _overview,
        _quality,
        _missing_values,
        _distributions,
        _categories,
        _correlations,
        _geography,
        _inference,
        lambda selection: _survival(frame),
    )
    for tab, section in zip(tabs, sections):
        with tab:
            section(data)
    _preview(data)
