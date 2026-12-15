"""Application Streamlit : aide à la décision sur la santé financière des communes.

Lancer depuis la racine du projet :
    uv run streamlit run app/app.py

Deux publics :
- le bureau GP2A, qui prépare la campagne du réseau d'alerte (onglet « Préparer la campagne ») ;
- les conseillers du réseau, qui analysent une commune (onglet « Fiche commune »).

Fichiers lus (produits par le pipeline) :
    data/processed/panel.parquet, predictions.parquet, shap.parquet   (construire_panel, predire)
    data/interim/scores_backtest.parquet                               (evaluer)
    reports/*.csv                                                      (evaluer, incertitude, timesfm)
"""
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from sante_fi_communes.features import (ANNEE, COMMUNE, DETTE, DRF, EB, RRF,
                                        SEUIL_DESENDETTEMENT, calculer_ratios)
from sante_fi_communes.prediction import libelle

RACINE = Path(__file__).resolve().parents[1]
PROCESSED, INTERIM, REPORTS = RACINE / "data/processed", RACINE / "data/interim", RACINE / "reports"
CLASSES = [0, 200, 500, 2000, 10000, 1e9]
NOMS_CLASSES = ["< 200 hab.", "200 à 500", "500 à 2 000", "2 000 à 10 000", "> 10 000"]
CHOCS = pd.DataFrame({"annee": [2014, 2020, 2022],
                      "evenement": ["Baisse des dotations", "Covid", "Choc énergie"]})
MODELES_COMPARES = {"LightGBM": "Modèle (LightGBM)", "Score expert": "Barème expert",
                    "Persistance": "Situation actuelle"}
COULEURS = {"Alerte": "#CE0500", "À surveiller": "#B34000", "Pas d'alerte": "#18753C"}

# Questions à se poser, selon le facteur qui pousse le risque à la hausse (SHAP)
QUESTIONS = {
    "capacite_desendettement": "Dette lourde au regard de l'épargne : vérifier l'encours, le profil d'extinction et la couverture de l'annuité.",
    "taux_epargne_gestion": "Marge de gestion faible : analyser la dynamique des charges courantes (personnel, achats) face aux recettes.",
    "taux_epargne_brute": "Épargne brute faible : repérer les opérations exceptionnelles de l'année et la tendance de fond.",
    "taux_epargne_nette": "Épargne nette faible : l'épargne couvre-t-elle encore le remboursement du capital ?",
    "log_population": "Petite commune : un seul événement peut faire basculer les ratios ; lire la tendance sur plusieurs années.",
    "part_impots_locaux": "Structure des recettes : examiner les marges de manœuvre fiscales (taux votés, bases).",
    "part_dgf": "Dépendance aux dotations : mesurer l'exposition à une baisse de la DGF.",
    "part_concours_etat": "Dépendance aux concours de l'État : mesurer l'exposition à leur évolution.",
    "fonds_roulement_jours": "Trésorerie : vérifier le fonds de roulement disponible et le recours aux lignes de trésorerie.",
    "part_frais_personnel": "Rigidité des charges : analyser le poids et l'évolution des frais de personnel.",
    "dette_sur_recettes": "Poids de la dette : comparer l'encours aux recettes et examiner les conditions des emprunts.",
    "annuite_sur_recettes": "Annuité élevée : vérifier la soutenabilité des remboursements annuels.",
    "charges_financieres_sur_recettes": "Charges financières élevées : examiner les taux et la structure de la dette.",
    "equipement_sur_recettes": "Investissement : vérifier le plan de financement du programme d'équipement.",
    "dette_par_habitant": "Dette par habitant élevée : comparer aux communes de même taille.",
    "en_difficulte": "Déjà en difficulté cette année : vérifier si un plan de redressement est engagé.",
    "en_difficulte_t-1": "Déjà en difficulté l'an dernier : la situation est-elle durable ?",
    "en_difficulte_t-3": "Difficultés il y a trois ans : situation récurrente ?",
}

st.set_page_config(page_title="Santé financière des communes", layout="wide")


# ---------------------------------------------------------------- données
@st.cache_data(show_spinner="Chargement des données…")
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
def lire(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    return pd.read_parquet(chemin) if chemin.suffix == ".parquet" else pd.read_csv(chemin)


@st.cache_data(show_spinner=False)
def courbes_capacite(scores, h, saines_seulement=False, k_max=3000):
    """Pour chaque modèle et chaque année de test : vraies difficultés cumulées dans les k premiers."""
    s = scores[(scores["h"] == h) & scores["modèle"].isin(MODELES_COMPARES)]
    if saines_seulement:
        s = s[s["saine"]]
    lignes = []
    for (m, o), d in s.groupby(["modèle", "origine"]):
        d = d.sort_values("score", ascending=False)
        y = d["y"].to_numpy()[:k_max]
        saine = d["saine"].to_numpy()[:k_max]
        lignes.append(pd.DataFrame({"modèle": m, "origine": o, "k": np.arange(1, len(y) + 1),
                                    "vrais": np.cumsum(y), "vrais_anticipes": np.cumsum(y * saine),
                                    "total": d["y"].sum()}))
    return pd.concat(lignes, ignore_index=True)


def niveau(p):
    return np.select([p >= 0.5, p >= 0.25], ["Alerte", "À surveiller"], "Pas d'alerte")


def risque_en_clair(p):
    n = int(round(p * 10))
    return f"environ {n} sur 10" if n >= 1 else "moins de 1 sur 10"


def fmt(x, nd=0):
    return f"{x:,.{nd}f}".replace(",", " ")


def badge(texte):
    c = COULEURS.get(texte, "#555")
    return (f"<span style='background:{c};color:white;padding:3px 12px;"
            f"font-weight:600'>{texte}</span>")


def regles_chocs(debut, fin):
    chocs = CHOCS[(CHOCS["annee"] >= debut) & (CHOCS["annee"] <= fin)]
    base = alt.Chart(chocs)
    return (base.mark_rule(strokeDash=[4, 4], color="gray").encode(x="annee:O")
            + base.mark_text(align="left", dx=4, dy=-6, color="gray", fontSize=11)
            .encode(x="annee:O", y=alt.value(10), text="evenement"))


# ---------------------------------------------------------------- style
# Sobriété « service public » (bleu, rouge, gris, angles droits) sans reprendre les éléments réservés
# aux sites officiels de l'État (bloc-marque, Marianne, police Marianne) : c'est un démonstrateur personnel.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, label { font-family: 'Source Sans 3', Arial, sans-serif; }
.block-container { padding-top: 1.5rem; max-width: 1280px; }
header[data-testid="stHeader"] { display: none; }
h1, h2, h3, h4 { color: #161616; font-weight: 700; letter-spacing: -0.01em; }
.bandeau { border-top: 6px solid #000091; border-bottom: 1px solid #DDDDDD; padding: 18px 4px 14px; margin-bottom: 8px; }
.bandeau .titre { font-size: 2rem; font-weight: 700; color: #161616; line-height: 1.15; }
.bandeau .sous-titre { color: #3A3A3A; font-size: 1.05rem; margin-top: 4px; }
.bandeau .mention { display: inline-block; margin-top: 10px; background: #FEECC2; color: #716043;
                    padding: 2px 10px; font-size: 0.85rem; font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #DDDDDD; }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; font-weight: 600; color: #3A3A3A; }
.stTabs [aria-selected="true"] { color: #000091 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #000091; height: 3px; }
[data-testid="stMetric"] { background: #F6F6F6; border-left: 4px solid #000091; padding: 12px 16px; }
[data-testid="stMetricLabel"] { color: #3A3A3A; }
[data-testid="stMetricValue"] { color: #000091; font-weight: 700; }
.stButton button, .stDownloadButton button { border-radius: 0; background: #000091; color: white; border: none; }
.stButton button:hover, .stDownloadButton button:hover { background: #1212FF; color: white; }
[data-testid="stExpander"] { border-radius: 0; border-color: #DDDDDD; }
div[data-testid="stAlert"] { border-radius: 0; }
.pied { border-top: 1px solid #DDDDDD; margin-top: 32px; padding-top: 10px; color: #666; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="bandeau">
  <div class="titre">Santé financière des communes</div>
  <div class="sous-titre">Outil d'aide à la préparation du réseau d'alerte et à l'analyse financière des communes</div>
  <span class="mention">Démonstrateur personnel, non officiel · données publiques OFGL / DGFiP</span>
</div>
""", unsafe_allow_html=True)

if not (PROCESSED / "panel.parquet").exists():
    st.error("Panel introuvable : lancez d'abord `uv run python scripts/construire_panel.py --recent`.")
    st.stop()

panel = charger_panel()
ratios = charger_ratios(panel)
predictions = lire(PROCESSED / "predictions.parquet")
shap_df = lire(PROCESSED / "shap.parquet")
scores = lire(INTERIM / "scores_backtest.parquet")
derniere = int(panel[ANNEE].max())
if predictions is not None:
    predictions = predictions.copy()
    predictions["niveau"] = niveau(predictions["proba_difficulte"])

with st.expander("Mode d'emploi : comment lire cet outil", expanded=False):
    st.markdown(f"""
**Ce que fait l'outil.** Pour chaque commune, il estime le risque d'être *en difficulté* l'année prochaine
({derniere + 1}) et dans trois ans ({derniere + 3}). Une commune est en difficulté quand son épargne brute est
négative ou qu'il lui faudrait plus de {SEUIL_DESENDETTEMENT} ans d'épargne pour rembourser sa dette
(plafond national de référence, art. 29 de la loi n° 2018-32).

**Comment lire un risque.** « Risque de 70 % » veut dire : par le passé, parmi les communes qui avaient
un profil comparable, environ 7 sur 10 étaient effectivement en difficulté l'année suivante.

**Les trois niveaux.** <span style='color:#CE0500'>**Alerte**</span> (risque ≥ 50 %) ·
<span style='color:#B34000'>**À surveiller**</span> (25 à 50 %) ·
<span style='color:#18753C'>**Pas d'alerte**</span> (< 25 %).

**Ce que l'outil ne fait pas.** Il ne connaît que les comptes passés : ni les projets en cours, ni les
décisions récentes. Une alerte est un **signal à vérifier** par une analyse financière, jamais une décision.
""", unsafe_allow_html=True)

onglets = st.tabs(["Préparer la campagne", "Fiche commune", "Vue nationale",
                   "Fiabilité du modèle", "Mettre à jour les données", "Méthode et limites"])

# ================================================================ 1. CAMPAGNE (bureau GP2A)
with onglets[0]:
    st.subheader("Combien de communes le réseau peut-il examiner, et lesquelles ?")
    st.markdown("Choisissez la capacité d'analyse du réseau. L'outil propose la liste des communes "
                "à examiner en priorité et indique, d'après les 11 dernières années, **à quoi s'attendre**.")
    if predictions is None or scores is None:
        st.info("Lancez `scripts/evaluer.py` puis `scripts/predire.py` pour activer cet onglet.")
    else:
        c1, c2 = st.columns([1, 2])
        h = c1.radio("Horizon", [1, 3], horizontal=True,
                     format_func=lambda x: f"l'an prochain ({derniere + 1})" if x == 1
                     else f"dans 3 ans ({derniere + 3})")
        k = c2.slider("Nombre de communes que le réseau peut examiner", 50, 2000, 300, step=50)
        anticiper = st.toggle("Campagne d'anticipation : ne proposer que des communes encore saines aujourd'hui",
                              help="Sans cette option, la liste est dominée par des communes déjà en difficulté, "
                                   "que les règles actuelles repèrent aussi. Avec elle, l'outil cherche celles "
                                   "qui vont basculer.")

        cc = courbes_capacite(scores, h, anticiper)
        a_k = cc[cc["k"] == k]
        attendu = a_k.groupby("modèle").agg(moy=("vrais", "mean"), mini=("vrais", "min"),
                                            maxi=("vrais", "max"), anticipes=("vrais_anticipes", "mean"),
                                            total=("total", "mean"))
        lg, se, pe = attendu.loc["LightGBM"], attendu.loc["Score expert"], attendu.loc["Persistance"]

        m = st.columns(4)
        m[0].metric("Vraies difficultés attendues", f"≈ {fmt(lg.moy)} sur {k}",
                    help=f"Moyenne des années de test 2015-2025 ; fourchette observée : {fmt(lg.mini)} à {fmt(lg.maxi)}.")
        m[1].metric("Avec un barème expert", f"≈ {fmt(se.moy)}",
                    f"+{fmt(lg.moy - se.moy)} avec le modèle", delta_color="off")
        m[2].metric("Part des difficultés repérées", f"{lg.moy / lg.total:.0%}",
                    help=f"Sur environ {fmt(lg.total)} communes en difficulté chaque année.")
        m[3].metric("Alertes anticipées", f"≈ {fmt(lg.anticipes)}",
                    help="Alertes anticipées : la difficulté n'est pas encore visible dans les comptes actuels.")
        if not anticiper:
            st.info("Sans l'option d'anticipation, la liste contient surtout des communes **déjà** en difficulté : "
                    "utile pour confirmer et prioriser, mais elle apporte peu de nouveauté. Activez l'option pour "
                    "repérer les communes qui vont basculer.", icon="💡")
        st.markdown(
            f"**En clair :** si le réseau examine **{k} communes** choisies par le modèle, environ "
            f"**{fmt(lg.moy)}** seront réellement en difficulté {'l’année suivante' if h == 1 else 'trois ans plus tard'} "
            f"(entre {fmt(lg.mini)} et {fmt(lg.maxi)} selon les années), contre environ {fmt(se.moy)} avec un "
            f"barème expert et {fmt(pe.moy)} en reprenant la situation actuelle. "
            f"Parmi elles, environ **{fmt(lg.anticipes)}** paraissent encore saines aujourd'hui : "
            f"ce sont les alertes que seul un modèle prédictif apporte.")

        moy = cc.groupby(["modèle", "k"])["vrais"].mean().reset_index()
        moy = moy[moy["k"] % 25 == 0]
        moy["Méthode"] = moy["modèle"].map(MODELES_COMPARES)
        courbe = alt.Chart(moy).mark_line().encode(
            x=alt.X("k:Q", title="Nombre de communes examinées"),
            y=alt.Y("vrais:Q", title="Vraies difficultés trouvées (moyenne 2015-2025)"),
            color=alt.Color("Méthode:N", sort=list(MODELES_COMPARES.values()),
                            scale=alt.Scale(domain=list(MODELES_COMPARES.values()),
                                            range=["#000091", "#929292", "#E1000F"])))
        regle = alt.Chart(pd.DataFrame({"k": [k]})).mark_rule(color="black", strokeDash=[3, 3]).encode(x="k:Q")
        st.altair_chart(courbe + regle, width="stretch")

        st.markdown(f"#### Liste proposée : les {k} communes les plus à risque")
        p = predictions[predictions["horizon"] == h]
        if anticiper:
            p = p[p["en_difficulte"] == 0]
        p = p.sort_values("proba_difficulte", ascending=False).head(k).copy()
        if h == 1:  # liste de l'an dernier, issue du backtesting (prévision faite en derniere - 1)
            prec = scores[(scores["h"] == 1) & (scores["modèle"] == "LightGBM") & (scores["origine"] == derniere - 1)]
            if anticiper:
                prec = prec[prec["saine"]]
            an_dernier = prec.nlargest(k, "score")[COMMUNE]
            p["Déjà dans la liste l'an dernier"] = np.where(p[COMMUNE].isin(an_dernier), "oui", "nouvelle")
            st.caption(f"Renouvellement : {(~p[COMMUNE].isin(an_dernier)).mean():.0%} des communes de la liste "
                       f"n'y figuraient pas l'an dernier.")
        affiche = pd.DataFrame({
            "Rang": p["rang"], "Commune": p["Nom 2025 Commune"], "Dép.": p["Code Insee 2025 Département"],
            "Habitants": p["population"].round(0), "Niveau": p["niveau"],
            "Risque": p["proba_difficulte"],
            f"Situation {derniere}": p["en_difficulte"].map({1: "déjà en difficulté", 0: "saine (alerte anticipée)"}),
            "Motif principal": p["facteurs_principaux"].str.split(" ; ").str[0]})
        if "Déjà dans la liste l'an dernier" in p:
            affiche["Liste an dernier"] = p["Déjà dans la liste l'an dernier"].to_numpy()
        st.dataframe(affiche, hide_index=True, width="stretch",
                     column_config={"Risque": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                    "Habitants": st.column_config.NumberColumn(format="%d")})
        st.download_button("Télécharger la liste (CSV)", affiche.to_csv(index=False).encode("utf-8"),
                           f"campagne_{derniere + h}_{k}_communes.csv", "text/csv")

        g1, g2 = st.columns(2)
        g1.markdown("**Charge de travail par département** (20 premiers)")
        dep = p["Code Insee 2025 Département"].astype(str).value_counts().head(20).reset_index()
        dep.columns = ["Département", "Communes"]
        g1.altair_chart(alt.Chart(dep).mark_bar().encode(
            x="Communes:Q", y=alt.Y("Département:N", sort="-x")), width="stretch")
        g2.markdown("**Répartition par taille de commune**")
        tai = pd.cut(p["population"], CLASSES, labels=NOMS_CLASSES).value_counts().reindex(NOMS_CLASSES).reset_index()
        tai.columns = ["Taille", "Communes"]
        g2.altair_chart(alt.Chart(tai).mark_bar().encode(
            x="Communes:Q", y=alt.Y("Taille:N", sort=NOMS_CLASSES)), width="stretch")

# ================================================================ 2. FICHE COMMUNE (conseillers)
with onglets[1]:
    options = (panel[panel[ANNEE] == derniere].sort_values("Nom 2025 Commune")
               .set_index("libelle_commune")[COMMUNE])
    choix = st.selectbox("Rechercher une commune (tapez son nom)", options.index, index=None,
                         placeholder="Ex. : Thury (89)")
    if choix:
        code = options[choix]
        hist = panel[panel[COMMUNE] == code].sort_values(ANNEE)
        rat = ratios[ratios[COMMUNE] == code].sort_values(ANNEE)
        der, rder = hist.iloc[-1], rat.iloc[-1]
        strate = der["classe_taille"]
        pairs = ratios[(ratios[ANNEE] == derniere) & (ratios["classe_taille"] == strate)]

        st.markdown(f"## {choix}")
        st.caption(f"{fmt(der['population'])} habitants · comparée aux {fmt(len(pairs))} communes de "
                   f"{strate} · comptes {derniere}")

        # --- la réponse d'abord
        if predictions is not None:
            cols = st.columns(2)
            for col, h in zip(cols, (1, 3)):
                l = predictions[(predictions[COMMUNE] == code) & (predictions["horizon"] == h)]
                if len(l):
                    l = l.iloc[0]
                    col.markdown(f"**Risque pour {derniere + h}** &nbsp; {badge(l['niveau'])}", unsafe_allow_html=True)
                    col.markdown(f"Risque estimé : **{l['proba_difficulte']:.0%}**, soit {risque_en_clair(l['proba_difficulte'])} "
                                 f"communes de profil comparable en difficulté. Rang {fmt(l['rang'])} sur "
                                 f"{fmt((predictions['horizon'] == h).sum())}.")
            if scores is not None:
                av = scores[(scores[COMMUNE] == code) & (scores["h"] == 1) & (scores["modèle"] == "LightGBM")
                            & (scores["origine"] == derniere - 1)]
                if len(av):
                    st.caption(f"Évolution : le risque estimé il y a un an (pour {derniere}) était de "
                               f"{av['score'].iloc[0]:.0%}.")

        # --- la situation en clair
        st.markdown("### Situation financière en clair")
        med = pairs.median(numeric_only=True)
        teb, teb_m = rder["taux_epargne_brute"], med["taux_epargne_brute"]
        lignes = [f"- **Épargne** : pour 100 € de recettes de fonctionnement, la commune dégage "
                  f"**{teb * 100:.0f} €** d'épargne brute (communes de même taille : {teb_m * 100:.0f} €)."]
        cd = rder["capacite_desendettement"]
        if pd.isna(cd):
            lignes.append("- **Dette** : capacité de désendettement **non calculable** : l'épargne brute est "
                          "négative ou nulle, la commune ne dégage rien pour rembourser sa dette.")
        else:
            lignes.append(f"- **Dette** : il faudrait **{cd:.1f} années** d'épargne pour rembourser toute la dette "
                          f"(plafond de référence : {SEUIL_DESENDETTEMENT} ans ; médiane des pairs : "
                          f"{med['capacite_desendettement']:.1f} ans).")
        lignes.append(f"- **Trésorerie** : le fonds de roulement couvre **{rder['fonds_roulement_jours']:.0f} jours** "
                      f"de dépenses de fonctionnement (pairs : {med['fonds_roulement_jours']:.0f} jours).")
        lignes.append(f"- **Rigidité** : les frais de personnel représentent **{rder['part_frais_personnel']:.0%}** "
                      f"des dépenses de fonctionnement (pairs : {med['part_frais_personnel']:.0%}).")
        st.markdown("\n".join(lignes))

        g1, g2 = st.columns(2)
        g1.markdown("**L'effet de ciseaux** : recettes et dépenses de fonctionnement (€)")
        cis = hist[[ANNEE, RRF, DRF]].rename(columns={RRF: "Recettes", DRF: "Dépenses"})
        aire = alt.Chart(cis).mark_area(opacity=0.25, color="#18753C").encode(
            x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Dépenses:Q", title="€"), y2="Recettes:Q")
        lignes_cis = alt.Chart(cis.melt(ANNEE, var_name="Série", value_name="€")).mark_line(point=True).encode(
            x=f"{ANNEE}:O", y="€:Q", color=alt.Color("Série:N", scale=alt.Scale(
                domain=["Recettes", "Dépenses"], range=["#18753C", "#CE0500"])))
        g1.altair_chart(aire + lignes_cis, width="stretch")
        g1.caption("L'écart grisé entre les deux courbes est, en gros, l'épargne brute. Quand les dépenses "
                   "rejoignent les recettes, l'épargne disparaît.")

        g2.markdown(f"**Capacité de désendettement face au plafond de {SEUIL_DESENDETTEMENT} ans**")
        cdf = rat[[ANNEE, "capacite_desendettement"]].copy()
        nc = cdf.loc[cdf["capacite_desendettement"].isna(), ANNEE].tolist()
        cdf["capacite_desendettement"] = cdf["capacite_desendettement"].clip(upper=40)
        g2.altair_chart(
            alt.Chart(cdf.dropna()).mark_line(point=True).encode(
                x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("capacite_desendettement:Q", title="années (plafonné à 40)"))
            + alt.Chart(pd.DataFrame({"y": [SEUIL_DESENDETTEMENT]})).mark_rule(color="#CE0500").encode(y="y:Q"),
            width="stretch")
        if nc:
            g2.caption(f"Non calculable (épargne brute ≤ 0) en : {', '.join(map(str, nc))}.")

        # --- points à vérifier
        st.markdown("### Points à vérifier en priorité")
        if shap_df is not None:
            s = shap_df[(shap_df[COMMUNE] == code) & (shap_df["horizon"] == 1)]
            if len(s):
                v = s.drop(columns=[COMMUNE, "horizon"]).iloc[0].sort_values(ascending=False)
                hausse = [c for c in v.index if v[c] > 0][:4]
                if hausse:
                    st.markdown("\n".join(f"{i + 1}. {QUESTIONS.get(c, libelle(c))}" for i, c in enumerate(hausse)))
                else:
                    st.markdown("Aucun facteur ne pousse nettement le risque à la hausse.")
                with st.expander("Détail technique : contributions au score (SHAP)"):
                    v8 = v.reindex(v.abs().sort_values(ascending=False).index)[:8]
                    barres = pd.DataFrame({"Facteur": [libelle(c) for c in v8.index], "Contribution": v8.values,
                                           "Effet": np.where(v8.values > 0, "augmente le risque", "réduit le risque")})
                    st.altair_chart(alt.Chart(barres).mark_bar().encode(
                        x="Contribution:Q", y=alt.Y("Facteur:N", sort=None, title=None),
                        color=alt.Color("Effet:N", scale=alt.Scale(domain=["augmente le risque", "réduit le risque"],
                                                                    range=["#CE0500", "#18753C"]))), width="stretch")
                    st.caption("Contribution de chaque variable au score du modèle. Elle explique le modèle, "
                               "pas une relation de cause à effet.")
        with st.expander("Tous les ratios de la commune, année par année"):
            st.dataframe(rat.drop(columns=[COMMUNE, "classe_taille"]).set_index(ANNEE).T, width="stretch")

# ================================================================ 3. VUE NATIONALE
with onglets[2]:
    st.caption("Somme des budgets principaux de toutes les communes, en euros courants. "
               "Ce n'est ni l'ensemble des administrations locales, ni le solde au sens de Maastricht.")
    agg = panel.groupby(ANNEE)[[EB, RRF, DRF, DETTE, "Capacité ou besoin de financement",
                                "Dotation globale de fonctionnement"]].sum()
    agg["Taux d'épargne brute"] = agg[EB] / agg[RRF]
    agg["Part de la DGF dans les recettes"] = agg["Dotation globale de fonctionnement"] / agg[RRF]
    agg["Part des communes en difficulté"] = ratios.groupby(ANNEE)["en_difficulte"].mean()
    agg = agg.reset_index()
    d, p_ = agg.iloc[-1], agg.iloc[-2]
    TEB, PART = "Taux d'épargne brute", "Part des communes en difficulté"
    m = st.columns(4)
    m[0].metric(f"Épargne brute des communes {derniere}", f"{d[EB] / 1e9:.1f} Md€".replace(".", ","),
                f"{d[EB] / p_[EB] - 1:+.1%} sur un an")
    m[1].metric(TEB, f"{d[TEB]:.1%}", f"{(d[TEB] - p_[TEB]) * 100:+.1f} pt")
    m[2].metric("Besoin de financement", f"{d['Capacité ou besoin de financement'] / 1e9:.1f} Md€".replace(".", ","))
    m[3].metric(PART, f"{d[PART]:.1%}", f"{(d[PART] - p_[PART]) * 100:+.1f} pt", delta_color="inverse")
    st.caption("Contrôle : ces totaux d'épargne brute coïncident avec ceux publiés par l'OFGL dans son rapport 2026.")

    def courbe(colonne, titre, format_axe=None):
        st.markdown(f"**{titre}**")
        st.altair_chart(alt.Chart(agg).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None),
            y=alt.Y(f"{colonne}:Q", title=None, axis=alt.Axis(format=format_axe) if format_axe else alt.Axis()),
            tooltip=[ANNEE, alt.Tooltip(colonne, format=format_axe or ",.0f")])
            + regles_chocs(int(agg[ANNEE].min()), derniere), width="stretch")

    a, b = st.columns(2)
    with a:
        courbe(TEB, "Épargne dégagée pour 100 € de recettes de fonctionnement", "%")
        courbe("Capacité ou besoin de financement", "Capacité (+) ou besoin (−) de financement, €")
    with b:
        courbe(PART, "Part des communes en difficulté", "%")
        courbe("Part de la DGF dans les recettes", "Dépendance à la DGF (part des recettes)", "%")
    st.markdown("**Part des communes en difficulté, selon leur taille**")
    par_taille = (ratios.groupby([ANNEE, "classe_taille"], observed=True)["en_difficulte"].mean()
                  .rename("Part").reset_index())
    st.altair_chart(alt.Chart(par_taille).mark_line(point=True).encode(
        x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Part:Q", axis=alt.Axis(format="%")),
        color=alt.Color("classe_taille:N", sort=NOMS_CLASSES, title="Taille")), width="stretch")
    st.caption("Les petites communes sont plus souvent au-delà des seuils : leurs ratios sont plus volatils, "
               "une seule opération pouvant faire basculer une année.")

# ================================================================ 4. FIABILITÉ
with onglets[3]:
    bt = lire(REPORTS / "resultats_backtest.csv")
    st.markdown("**Méthode de test.** Pour chaque année passée T, les modèles ont été entraînés uniquement sur "
                "ce qui était connu en T, puis comparés à ce qui s'est réellement passé. On simule ainsi "
                "11 campagnes successives (2015 à 2025).")
    if bt is not None:
        c1, c2 = st.columns(2)
        h = c1.radio("Horizon ", ["1 an", "3 ans"], horizontal=True)
        pop = c2.radio("Communes évaluées", ["toutes les communes", "saines en T (nouvelles entrées)"],
                       format_func=lambda x: "Toutes" if x.startswith("toutes") else "Seulement les communes encore saines")
        sel = bt[(bt["horizon"] == h) & (bt["population"] == pop)].copy()
        sel["Année prévue"] = sel["origine_test"] + (1 if h == "1 an" else 3)
        sel["Méthode"] = sel["modèle"].map({**MODELES_COMPARES, "Logistique": "Régression logistique"})
        st.markdown("**Sur 100 alertes, combien se confirment ?** (précision des 100 premières, chaque année)")
        st.altair_chart(alt.Chart(sel).mark_line(point=True).encode(
            x="Année prévue:O", y=alt.Y("P@100:Q", title="vraies difficultés sur 100", axis=alt.Axis(format="%")),
            color="Méthode:N") + regles_chocs(2015, 2028), width="stretch")
        tab = sel.groupby("Méthode")[["taux_de_base", "P@100", "P@500", "AUC-PR"]].mean()
        tab.columns = ["Taux de base (hasard)", "Précision sur 100", "Précision sur 500", "AUC-PR"]
        st.dataframe(tab.sort_values("AUC-PR", ascending=False).style.format("{:.0%}", subset=tab.columns[:3])
                     .format("{:.2f}", subset=["AUC-PR"]), width="stretch")

    ic = lire(REPORTS / "bootstrap_ic.csv")
    if ic is not None:
        st.markdown("**L'avance du modèle est-elle certaine ?** Intervalles de confiance à 95 % (bootstrap apparié)")
        v = ic[(ic["métrique"] == "AUC-PR") & (ic["modèle"] != "LightGBM")].copy()
        v["Écart avec le modèle"] = v.apply(lambda r: f"+{r['écart_LightGBM']:.3f} [{r['écart_IC95_bas']:.3f} ; "
                                            f"{r['écart_IC95_haut']:.3f}]", axis=1)
        v["Conclusion"] = np.where(v["écart_significatif"], "le modèle fait mieux, de façon certaine",
                                   "différence non significative")
        st.dataframe(v[["horizon", "population", "modèle", "Écart avec le modèle", "Conclusion"]],
                     hide_index=True, width="stretch")

    cal = lire(REPORTS / "calibration_courbes.csv")
    if cal is not None:
        st.markdown("**Un risque de 30 % veut-il vraiment dire 3 sur 10 ?** (calibration, horizon 1 an)")
        c = cal[(cal["horizon"] == 1) & (cal["modèle"] == "LightGBM") & (cal["probabilités"] == "brut")]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x", y="y")
        st.altair_chart(diag + alt.Chart(c).mark_line(point=True).encode(
            x=alt.X("predit:Q", title="risque annoncé", axis=alt.Axis(format="%")),
            y=alt.Y("observe:Q", title="part réellement en difficulté", axis=alt.Axis(format="%"))), width="stretch")
        st.caption("Plus les points suivent la diagonale, plus les risques annoncés sont fiables.")

    st.markdown("**Et les modèles de fondation ?** TimesFM 2.5 (Google), utilisé sans entraînement, commune par commune")
    for h, nom in ((1, "timesfm_2.5_origine2023_h1_n1000.csv"), (3, "timesfm_2.5_origine2022_h3_n1000.csv")):
        t = lire(REPORTS / nom)
        if t is not None:
            st.dataframe(t[["modèle", "taux_de_base", "AUC-PR", "P@100"]].assign(horizon=f"{h} an(s)").round(3),
                         hide_index=True)
    st.caption("Avec seulement 8 à 14 années de comptes par commune, un modèle qui apprend sur les 35 000 communes "
               "à la fois l'emporte. TimesFM reste utile pour prévoir les montants d'épargne.")

# ================================================================ 5. MISE À JOUR
with onglets[4]:
    st.markdown(
        "Importer les comptes d'une nouvelle année (ou corriger une année) au format OFGL, par exemple "
        "l'export filtré :  \n`https://data.ofgl.fr/api/explore/v2.1/catalog/datasets/ofgl-base-communes/"
        "exports/csv?use_labels=true&refine=exer:2026&refine=type_de_budget:Budget%20principal`")
    fichier = st.file_uploader("Fichier OFGL (.csv, .csv.gz ou .zip)", type=["csv", "gz", "zip"])
    if fichier is not None and st.button("Intégrer et relancer les prédictions", type="primary"):
        from sante_fi_communes.data import construire_panel, lire_fichier
        dossier = RACINE / "data/raw/imports"
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / fichier.name
        chemin.write_bytes(fichier.getbuffer())
        with st.status("Mise à jour en cours…", expanded=True) as statut:
            nouveau = construire_panel(lire_fichier(chemin))
            annees = sorted(nouveau[ANNEE].unique().tolist())
            renseigne = nouveau["Epargne brute"].notna().mean() if "Epargne brute" in nouveau else 0
            st.write(f"Années trouvées : {annees} ; {len(nouveau)} communes ; épargne brute renseignée : {renseigne:.0%}")
            if renseigne < 0.95:
                statut.update(label="Fichier incomplet : mise à jour annulée.", state="error")
                st.stop()
            complet = pd.concat([panel[~panel[ANNEE].isin(annees)].drop(
                columns=["classe_taille", "libelle_commune"]), nouveau], ignore_index=True)
            complet.to_parquet(PROCESSED / "panel.parquet", index=False)
            st.write("Ré-entraînement et prédictions (environ une minute)…")
            sortie = subprocess.run([sys.executable, str(RACINE / "scripts/predire.py")],
                                    capture_output=True, text=True, cwd=RACINE)
            st.code(sortie.stdout[-3000:] or sortie.stderr[-3000:])
            st.cache_data.clear()
            statut.update(label="Mise à jour terminée : rechargez la page.", state="complete")

# ================================================================ 6. MÉTHODE
with onglets[5]:
    st.markdown(f"""
**Question.** Classer les communes selon leur risque d'être en difficulté financière à 1 an et à 3 ans.

**Définition.** Épargne brute négative, ou capacité de désendettement (encours de dette / épargne brute)
supérieure à {SEUIL_DESENDETTEMENT} ans, plafond national de référence des communes (art. 29 de la loi
n° 2018-32). Les deux conditions reviennent à : épargne brute < dette / {SEUIL_DESENDETTEMENT}.

**Données.** Comptes des communes de l'OFGL (balances comptables DGFiP), budget principal,
{int(panel[ANNEE].min())} à {derniere}, au périmètre communal 2025 (communes fusionnées additionnées).

**Méthodes comparées.** Situation actuelle (persistance) ; barème expert par points (reconstitution du type de
règles de l'analyse financière, ce n'est pas l'outil SCORE de la DGFiP) ; régression logistique ; LightGBM sur
16 ratios regroupés par mécanisme économique, leurs évolutions et le contexte ; TimesFM 2.5 en zero-shot.

**Évaluation.** Validation temporelle glissante sans fuite d'information, AUC-PR, précision dans les k
premières alertes, score de Brier, intervalles de confiance par bootstrap apparié, calibration.

**Limites.** Difficulté annuelle instable pour les petites communes (une cible « durable » sur deux ans est
fournie en sensibilité) ; budget principal seulement ; dilution des difficultés antérieures aux fusions ;
SHAP explique le modèle, pas la causalité.

**Usages à éviter.** Toute décision automatique concernant une commune ; la publication des scores
(une inscription au réseau d'alerte a des conséquences) ; l'interprétation causale des facteurs.
""")

st.markdown("<div class='pied'>Démonstrateur réalisé par Oscar Benhamou à partir des données publiques de "
            "l'OFGL (comptes des communes, balances comptables DGFiP). Il ne s'agit pas d'un outil officiel "
            "de la DGFiP. Code source : github.com/oscarbenhamou/sante-fi-communes</div>", unsafe_allow_html=True)
