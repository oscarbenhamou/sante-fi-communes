"""Application Streamlit : santé financière des communes.

Lancer depuis la racine du projet :
    uv run streamlit run app/app.py

Les données viennent des fichiers produits par le pipeline :
    data/processed/panel.parquet        (scripts/construire_panel.py)
    data/processed/predictions.parquet  (scripts/predire.py)
    data/processed/shap.parquet         (scripts/predire.py)
    reports/*.csv                       (scripts/evaluer.py, scripts/timesfm_zero_shot.py)
"""
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sante_fi_communes.features import (ANNEE, COMMUNE, DETTE, EB, RRF, DRF,
                                        SEUIL_DESENDETTEMENT, calculer_ratios)
from sante_fi_communes.prediction import libelle

RACINE = Path(__file__).resolve().parents[1]
PROCESSED, REPORTS = RACINE / "data/processed", RACINE / "reports"
CLASSES = [0, 200, 500, 2000, 10000, 1e9]
NOMS_CLASSES = ["< 200 hab.", "200 à 500", "500 à 2 000", "2 000 à 10 000", "> 10 000"]
CHOCS = pd.DataFrame({"annee": [2014, 2020, 2022],
                      "evenement": ["Baisse des dotations", "Covid", "Choc énergie"]})

st.set_page_config(page_title="Santé financière des communes", layout="wide")


# ---------------------------------------------------------------- données
@st.cache_data(show_spinner="Chargement du panel…")
def charger_panel():
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    panel["classe_taille"] = pd.cut(panel["population"], CLASSES, labels=NOMS_CLASSES)
    panel["libelle_commune"] = (panel["Nom 2025 Commune"] + " ("
                                + panel["Code Insee 2025 Département"].astype(str) + ")")
    return panel


@st.cache_data(show_spinner=False)
def charger_ratios(panel):
    r = calculer_ratios(panel)
    r["classe_taille"] = panel["classe_taille"].to_numpy()
    return r


@st.cache_data(show_spinner=False)
def charger_csv(nom):
    chemin = REPORTS / nom
    return pd.read_csv(chemin) if chemin.exists() else None


@st.cache_data(show_spinner=False)
def charger_parquet(nom):
    chemin = PROCESSED / nom
    return pd.read_parquet(chemin) if chemin.exists() else None


def euros(x):
    return f"{x / 1e9:,.1f} Md€".replace(",", " ") if abs(x) >= 1e9 else f"{x / 1e6:,.1f} M€".replace(",", " ")


def regles_chocs(debut, fin):
    chocs = CHOCS[(CHOCS["annee"] >= debut) & (CHOCS["annee"] <= fin)]
    base = alt.Chart(chocs)
    return (base.mark_rule(strokeDash=[4, 4], color="gray").encode(x="annee:O")
            + base.mark_text(align="left", dx=4, dy=-6, color="gray", fontSize=11)
            .encode(x="annee:O", y=alt.value(10), text="evenement"))


# ---------------------------------------------------------------- en-tête
st.title("Santé financière des communes")
st.warning(
    "**Outil d'aide à l'analyse, pas de décision.** Les scores estiment un risque statistique "
    "à partir des comptes passés (budget principal, données OFGL/DGFiP). Ils ignorent les "
    "informations récentes non comptables (projets, contentieux, décisions en cours). "
    "Les facteurs SHAP expliquent le modèle, pas les causes. Toute alerte doit être "
    "vérifiée par une analyse financière.", icon="⚠️")

if not (PROCESSED / "panel.parquet").exists():
    st.error("Panel introuvable : lancez d'abord `uv run python scripts/construire_panel.py --recent`.")
    st.stop()

panel = charger_panel()
ratios = charger_ratios(panel)
predictions = charger_parquet("predictions.parquet")
shap_df = charger_parquet("shap.parquet")
derniere = int(panel[ANNEE].max())

onglets = st.tabs(["Classement", "Fiche commune", "Vue macro", "Performance des modèles",
                   "Mettre à jour les données", "Méthode et limites"])

# ---------------------------------------------------------------- 1. classement
with onglets[0]:
    if predictions is None:
        st.info("Pas encore de prédictions : lancez `uv run python scripts/predire.py`.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        h = c1.radio("Horizon", [1, 3], format_func=lambda x: f"{x} an ({derniere + x})" if x == 1
                     else f"{x} ans ({derniere + x})", horizontal=True)
        k = c2.number_input("Taille de la liste", 10, 2000, 100, step=10)
        depts = sorted(panel["Code Insee 2025 Département"].dropna().astype(str).unique())
        dep = c3.selectbox("Département", ["Tous"] + depts)
        tailles = c4.multiselect("Taille de commune", NOMS_CLASSES, default=NOMS_CLASSES)
        saines = st.toggle("Seulement les communes saines aujourd'hui (repérer les nouvelles entrées)")

        p = predictions[predictions["horizon"] == h].copy()
        p["classe_taille"] = pd.cut(p["population"], CLASSES, labels=NOMS_CLASSES)
        if dep != "Tous":
            p = p[p["Code Insee 2025 Département"].astype(str) == dep]
        p = p[p["classe_taille"].isin(tailles)]
        if saines:
            p = p[p["en_difficulte"] == 0]
        p = p.sort_values("proba_difficulte", ascending=False).head(int(k))

        st.caption(f"{len(p)} communes, triées par probabilité d'être en difficulté en {derniere + h} "
                   f"(épargne brute négative ou capacité de désendettement > {SEUIL_DESENDETTEMENT} ans).")
        affichage = pd.DataFrame({
            "Commune": p["Nom 2025 Commune"], "Dép.": p["Code Insee 2025 Département"],
            "Population": p["population"].round(0), "Probabilité": p["proba_difficulte"],
            "En difficulté en " + str(derniere): p["en_difficulte"].map({1: "oui", 0: "non"}),
            "Principaux facteurs (SHAP)": p["facteurs_principaux"]})
        st.dataframe(affichage, hide_index=True, width="stretch",
                     column_config={"Probabilité": st.column_config.ProgressColumn(
                         format="%.2f", min_value=0, max_value=1)})
        st.download_button("Télécharger la liste (CSV)", affichage.to_csv(index=False).encode("utf-8"),
                           f"communes_a_risque_h{h}.csv", "text/csv")

# ---------------------------------------------------------------- 2. fiche commune
with onglets[1]:
    options = (panel[panel[ANNEE] == derniere].sort_values("Nom 2025 Commune")
               .set_index("libelle_commune")[COMMUNE])
    choix = st.selectbox("Rechercher une commune (tapez son nom)", options.index, index=None,
                         placeholder="Ex. : Thury (89)")
    if choix:
        code = options[choix]
        hist = panel[panel[COMMUNE] == code].sort_values(ANNEE)
        rat = ratios[ratios[COMMUNE] == code].sort_values(ANNEE)
        derniere_ligne = hist.iloc[-1]
        strate = derniere_ligne["classe_taille"]

        cols = st.columns(4)
        cols[0].metric("Population", f"{derniere_ligne['population']:,.0f}".replace(",", " "))
        etat = rat["en_difficulte"].iloc[-1]
        cols[1].metric(f"Situation {derniere}", "en difficulté" if etat == 1 else "saine")
        if predictions is not None:
            for i, h in enumerate((1, 3)):
                ligne = predictions[(predictions[COMMUNE] == code) & (predictions["horizon"] == h)]
                if len(ligne):
                    l = ligne.iloc[0]
                    cols[2 + i].metric(f"Risque {derniere + h}", f"{l['proba_difficulte']:.0%}",
                                       help=f"Rang {l['rang']} sur {int((predictions['horizon'] == h).sum())}")

        g1, g2 = st.columns(2)
        montants = hist[[ANNEE, EB, DETTE, RRF, DRF]].melt(ANNEE, var_name="Agrégat", value_name="Montant (€)")
        g1.subheader("Comptes (budget principal, €)")
        g1.altair_chart(alt.Chart(montants).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None), y="Montant (€):Q", color="Agrégat:N",
            tooltip=[ANNEE, "Agrégat", alt.Tooltip("Montant (€)", format=",.0f")]),
            width="stretch")

        g2.subheader("Taux d'épargne brute, comparé aux communes de même taille")
        med = (ratios[ratios["classe_taille"] == strate].groupby(ANNEE)["taux_epargne_brute"]
               .median().rename("Médiane de la strate"))
        comp = (rat.set_index(ANNEE)["taux_epargne_brute"].rename("Commune").to_frame().join(med)
                .reset_index().melt(ANNEE, var_name="Série", value_name="Taux"))
        g2.altair_chart(alt.Chart(comp).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Taux:Q", axis=alt.Axis(format="%")),
            color="Série:N"), width="stretch")

        g3, g4 = st.columns(2)
        g3.subheader("Capacité de désendettement (années)")
        cd = rat[[ANNEE, "capacite_desendettement"]].copy()
        cd["non calculable"] = cd["capacite_desendettement"].isna()
        cd["capacite_desendettement"] = cd["capacite_desendettement"].clip(upper=40)
        ligne_cd = alt.Chart(cd.dropna(subset=["capacite_desendettement"])).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("capacite_desendettement:Q", title="années (plafonné à 40)"))
        seuil = alt.Chart(pd.DataFrame({"y": [SEUIL_DESENDETTEMENT]})).mark_rule(color="red").encode(y="y:Q")
        g3.altair_chart(ligne_cd + seuil, width="stretch")
        annees_nc = cd.loc[cd["non calculable"], ANNEE].tolist()
        g3.caption(f"Ligne rouge : plafond de {SEUIL_DESENDETTEMENT} ans (art. 29, loi n° 2018-32). "
                   + (f"Non calculable (épargne brute ≤ 0) en : {', '.join(map(str, annees_nc))}."
                      if annees_nc else ""))

        g4.subheader("Pourquoi ce score ? (SHAP, horizon 1 an)")
        if shap_df is not None:
            s = shap_df[(shap_df[COMMUNE] == code) & (shap_df["horizon"] == 1)]
            if len(s):
                v = s.drop(columns=[COMMUNE, "horizon"]).iloc[0]
                v = v.reindex(v.abs().sort_values(ascending=False).index)[:8]
                barres = pd.DataFrame({"Facteur": [libelle(c) for c in v.index], "Contribution": v.values,
                                       "Effet": np.where(v.values > 0, "augmente le risque", "réduit le risque")})
                g4.altair_chart(alt.Chart(barres).mark_bar().encode(
                    x="Contribution:Q", y=alt.Y("Facteur:N", sort=None, title=None),
                    color=alt.Color("Effet:N", scale=alt.Scale(domain=["augmente le risque", "réduit le risque"],
                                                                range=["#c62828", "#2e7d32"]))),
                    width="stretch")
                g4.caption("Contribution de chaque variable au score du modèle (en log-cotes). "
                           "C'est une explication du modèle, pas une relation de cause à effet.")
        with st.expander("Tous les ratios de la commune"):
            st.dataframe(rat.drop(columns=[COMMUNE, "classe_taille"]).set_index(ANNEE).T,
                         width="stretch")

# ---------------------------------------------------------------- 3. vue macro
with onglets[2]:
    st.caption("Somme des budgets principaux de toutes les communes, en euros courants. "
               "Ce n'est ni l'ensemble des administrations locales, ni le solde au sens de Maastricht.")
    agg = panel.groupby(ANNEE)[[EB, RRF, DRF, DETTE, "Capacité ou besoin de financement",
                                "Dépenses d'équipement", "Dotation globale de fonctionnement"]].sum()
    agg["Taux d'épargne brute"] = agg[EB] / agg[RRF]
    agg["Capacité de désendettement (ans)"] = agg[DETTE] / agg[EB]
    agg["Part de la DGF dans les recettes"] = agg["Dotation globale de fonctionnement"] / agg[RRF]
    agg["Part des communes en difficulté"] = ratios.groupby(ANNEE)["en_difficulte"].mean()
    agg = agg.reset_index()

    m = st.columns(4)
    d, p_ = agg.iloc[-1], agg.iloc[-2]
    m[0].metric(f"Épargne brute {derniere}", euros(d[EB]), f"{d[EB] / p_[EB] - 1:+.1%} sur un an")
    TEB = "Taux d'épargne brute"
    m[1].metric(TEB, f"{d[TEB]:.1%}", f"{(d[TEB] - p_[TEB]) * 100:+.1f} pt")
    m[2].metric("Capacité ou besoin de financement", euros(d["Capacité ou besoin de financement"]))
    m[3].metric("Communes en difficulté", f"{d['Part des communes en difficulté']:.1%}",
                f"{(d['Part des communes en difficulté'] - p_['Part des communes en difficulté']) * 100:+.1f} pt",
                delta_color="inverse")

    def courbe(colonne, titre, format_axe=None):
        base = alt.Chart(agg).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None),
            y=alt.Y(f"{colonne}:Q", title=None, axis=alt.Axis(format=format_axe) if format_axe else alt.Axis()),
            tooltip=[ANNEE, alt.Tooltip(colonne, format=format_axe or ",.0f")])
        st.subheader(titre)
        st.altair_chart(base + regles_chocs(int(agg[ANNEE].min()), derniere), width="stretch")

    a, b = st.columns(2)
    with a:
        courbe("Taux d'épargne brute", "Taux d'épargne brute (épargne / recettes de fonctionnement)", "%")
        courbe("Capacité ou besoin de financement", "Capacité (+) ou besoin (−) de financement, €")
    with b:
        courbe("Part des communes en difficulté", "Part des communes en difficulté", "%")
        courbe("Part de la DGF dans les recettes", "Dépendance à la DGF (part des recettes)", "%")

    st.subheader("Dépenses et recettes de fonctionnement (base 100 en " + str(int(agg[ANNEE].min())) + ")")
    idx = agg[[ANNEE, RRF, DRF]].copy()
    for c in (RRF, DRF):
        idx[c] = 100 * idx[c] / idx[c].iloc[0]
    st.altair_chart(alt.Chart(idx.melt(ANNEE, var_name="Série", value_name="Indice")).mark_line(point=True)
                    .encode(x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Indice:Q", scale=alt.Scale(zero=False)),
                            color="Série:N") + regles_chocs(int(agg[ANNEE].min()), derniere),
                    width="stretch")
    st.caption("Quand les dépenses progressent plus vite que les recettes, l'épargne brute se comprime : "
               "c'est le mécanisme central de la dégradation financière.")

    st.subheader("Part des communes en difficulté, par taille")
    par_taille = (ratios.groupby([ANNEE, "classe_taille"], observed=True)["en_difficulte"].mean()
                  .rename("Part").reset_index())
    st.altair_chart(alt.Chart(par_taille).mark_line(point=True).encode(
        x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Part:Q", axis=alt.Axis(format="%")),
        color=alt.Color("classe_taille:N", sort=NOMS_CLASSES, title="Taille")), width="stretch")

# ---------------------------------------------------------------- 4. performance
with onglets[3]:
    bt = charger_csv("resultats_backtest.csv")
    if bt is None:
        st.info("Lancez `uv run python scripts/evaluer.py` pour produire le backtesting.")
    else:
        st.markdown("**Validation temporelle glissante** : pour chaque année T, les modèles sont entraînés "
                    "uniquement sur ce qui était connu en T, puis on mesure leurs prévisions pour T + h.")
        c1, c2, c3 = st.columns(3)
        h = c1.radio("Horizon ", ["1 an", "3 ans"], horizontal=True)
        pop = c2.radio("Communes évaluées", ["toutes les communes", "saines en T (nouvelles entrées)"])
        metrique = c3.radio("Métrique", ["AUC-PR", "P@100", "P@500", "Brier"])
        sel = bt[(bt["horizon"] == h) & (bt["population"] == pop)].copy()
        sel["Année prévue"] = sel["origine_test"] + (1 if h == "1 an" else 3)
        hasard = sel.groupby("Année prévue")["taux_de_base"].first().reset_index().assign(modèle="Hasard (taux de base)")
        trace = sel[["Année prévue", "modèle", metrique]]
        if metrique != "Brier":
            trace = pd.concat([trace, hasard.rename(columns={"taux_de_base": metrique})], ignore_index=True)
        st.altair_chart(alt.Chart(trace).mark_line(point=True).encode(
            x="Année prévue:O", y=f"{metrique}:Q", color="modèle:N") + regles_chocs(2014, 2028),
            width="stretch")
        st.dataframe(sel.groupby("modèle")[["taux_de_base", "AUC-PR", "Brier", "P@100", "P@500", "P@1000"]]
                     .mean().round(3), width="stretch")

    st.subheader("Modèle de fondation (TimesFM 2.5, zero-shot) contre LightGBM")
    for h, nom in ((1, "timesfm_2.5_origine2023_h1_n1000.csv"), (3, "timesfm_2.5_origine2022_h3_n1000.csv")):
        t = charger_csv(nom)
        if t is not None:
            st.markdown(f"Horizon {h} an(s), échantillon de 1 000 communes")
            st.dataframe(t[["modèle", "taux_de_base", "AUC-PR", "Brier", "P@100"]].round(3), hide_index=True)
    st.caption("TimesFM prévoit chaque commune isolément à partir de 8 à 13 points annuels ; LightGBM apprend "
               "sur 35 000 communes à la fois. Poids TimesFM 2.5 sous licence Apache-2.0 "
               "(TimesFM 3 : licence non commerciale).")

    dur = charger_csv("resultats_backtest_durable.csv")
    if dur is not None:
        st.subheader("Sensibilité : cible « difficulté durable » (deux années de suite)")
        st.dataframe(dur.groupby(["horizon", "population", "modèle"])[["taux_de_base", "AUC-PR", "P@100"]]
                     .mean().round(3), width="stretch")

    imp = charger_csv("importance_shap_h1.csv")
    if imp is not None:
        st.subheader("Variables les plus influentes (SHAP moyen, horizon 1 an)")
        st.altair_chart(alt.Chart(imp.head(15)).mark_bar().encode(
            x=alt.X("importance_shap:Q", title="Importance moyenne |SHAP|"),
            y=alt.Y("libelle:N", sort="-x", title=None)), width="stretch")

# ---------------------------------------------------------------- 5. mise à jour
with onglets[4]:
    st.markdown(
        "Importer les comptes d'une nouvelle année (ou corriger une année) au format OFGL, "
        "par exemple un export filtré :  \n"
        "`https://data.ofgl.fr/api/explore/v2.1/catalog/datasets/ofgl-base-communes/exports/csv?"
        "use_labels=true&refine=exer:2026&refine=type_de_budget:Budget%20principal`")
    fichier = st.file_uploader("Fichier OFGL (.csv, .csv.gz ou .zip)", type=["csv", "gz", "zip"])
    if fichier is not None and st.button("Intégrer et relancer les prédictions", type="primary"):
        from sante_fi_communes.data import construire_panel, lire_fichier
        dossier = RACINE / "data/raw/imports"
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / fichier.name
        chemin.write_bytes(fichier.getbuffer())
        with st.status("Mise à jour en cours…", expanded=True) as statut:
            st.write("Lecture du fichier…")
            nouveau = construire_panel(lire_fichier(chemin))
            annees = sorted(nouveau[ANNEE].unique().tolist())
            renseigne = nouveau["Epargne brute"].notna().mean() if "Epargne brute" in nouveau else 0
            st.write(f"Années trouvées : {annees} ; {len(nouveau)} communes ; "
                     f"épargne brute renseignée : {renseigne:.0%}")
            if renseigne < 0.95:
                statut.update(label="Fichier incomplet : mise à jour annulée.", state="error")
                st.stop()
            complet = pd.concat([panel[~panel[ANNEE].isin(annees)].drop(
                columns=["classe_taille", "libelle_commune"]), nouveau], ignore_index=True)
            complet.to_parquet(PROCESSED / "panel.parquet", index=False)
            st.write("Panel mis à jour. Ré-entraînement et prédictions (environ une minute)…")
            sortie = subprocess.run([sys.executable, str(RACINE / "scripts/predire.py")],
                                    capture_output=True, text=True, cwd=RACINE)
            st.code(sortie.stdout[-3000:] or sortie.stderr[-3000:])
            st.cache_data.clear()
            statut.update(label="Mise à jour terminée : rechargez la page.", state="complete")

# ---------------------------------------------------------------- 6. méthode
with onglets[5]:
    st.markdown(f"""
**Question.** Classer les communes selon leur risque d'être en difficulté financière à 1 an et à 3 ans.

**Définition.** Une commune est en difficulté si son épargne brute est négative ou si sa capacité de
désendettement (encours de dette / épargne brute) dépasse {SEUIL_DESENDETTEMENT} ans, plafond national de
référence pour les communes (art. 29 de la loi n° 2018-32 de programmation des finances publiques).
Les deux conditions reviennent à : épargne brute < dette / {SEUIL_DESENDETTEMENT}.

**Données.** Comptes des communes de l'OFGL (balances comptables DGFiP), budget principal, {int(panel[ANNEE].min())}
à {derniere}, au périmètre communal 2025 (communes fusionnées additionnées).

**Modèles.** Persistance (état actuel), régression logistique régularisée, LightGBM sur 16 ratios financiers
regroupés par mécanisme économique, leurs évolutions et le contexte de la commune ; TimesFM 2.5 en zero-shot
sur un échantillon.

**Évaluation.** Validation temporelle glissante sans fuite d'information (entraînement sur les seules cibles
connues à la date de prévision), AUC-PR, précision dans les k premières alertes, score de Brier, sur toutes
les communes et sur les seules communes saines (nouvelles entrées).

**Limites.**
- La difficulté mesurée sur une seule année est instable (petites épargnes brutes volatiles) ; la cible
  « durable » (deux années de suite) est fournie en sensibilité.
- Budget principal seulement : les budgets annexes (eau, assainissement, transports…) sont exclus.
- La fusion de communes dilue une difficulté antérieure à la fusion.
- Probabilités non recalibrées : à lire comme un classement plus que comme des fréquences exactes.
- SHAP explique le modèle, pas la causalité : un facteur influent n'est pas une cause démontrée.

**Usages à éviter.** Toute décision automatique concernant une commune ; la comparaison des probabilités
entre horizons ; l'interprétation causale des facteurs.
""")
