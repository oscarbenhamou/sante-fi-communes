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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # paquet du projet, aussi en ligne
from sante_fi_communes.features import (ANNEE, COMMUNE, DETTE, DRF, EB, RRF,
                                        SEUIL_DESENDETTEMENT, calculer_ratios)
from sante_fi_communes.prediction import libelle

RACINE = Path(__file__).resolve().parents[1]
PROCESSED, INTERIM, REPORTS = RACINE / "data/processed", RACINE / "data/interim", RACINE / "reports"
# Version en ligne : sans les données complètes, l'application lit une copie allégée versionnée (data_app/)
EN_LIGNE = not (PROCESSED / "panel.parquet").exists() and (RACINE / "data_app/panel.parquet").exists()
if EN_LIGNE:
    PROCESSED = INTERIM = RACINE / "data_app"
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
def liberer_memoire():
    """Rend au système la mémoire libérée après lecture des fichiers (hébergement gratuit limité en mémoire)."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)   # Linux seulement ; sans effet ailleurs
    except Exception:
        pass


try:
    import pyarrow as _pa
    _pa.set_memory_pool(_pa.system_memory_pool())
except Exception:
    pass


# cache_resource : une seule copie en mémoire, partagée entre visiteurs (cache_data copierait les tables)
@st.cache_resource(show_spinner="Chargement des données…")
def charger_panel():
    panel = pd.read_parquet(PROCESSED / "panel.parquet")
    panel["classe_taille"] = pd.cut(panel["population"], CLASSES, labels=NOMS_CLASSES)
    panel["libelle_commune"] = (panel["Nom 2025 Commune"].astype(str) + " ("
                                + panel["Code Insee 2025 Département"].astype(str) + ")")
    liberer_memoire()
    return panel


@st.cache_resource(show_spinner=False)
def charger_ratios(_panel):
    panel = _panel
    r = calculer_ratios(panel)
    r["classe_taille"] = panel["classe_taille"].to_numpy()
    liberer_memoire()
    return r


@st.cache_resource(show_spinner=False)
def lire(chemin):
    chemin = Path(chemin)
    if not chemin.exists():
        return None
    d = pd.read_parquet(chemin) if chemin.suffix == ".parquet" else pd.read_csv(chemin)
    liberer_memoire()
    return d


@st.cache_resource(show_spinner=False)
def courbes_capacite(_scores, h, saines_seulement=False, k_max=3000):
    """Pour chaque modèle et chaque année de test : vraies difficultés cumulées dans les k premiers.
    En ligne, ces courbes sont précalculées (data_app/courbes_capacite.parquet) pour économiser la mémoire."""
    pre = RACINE / "data_app/courbes_capacite.parquet"
    if EN_LIGNE and pre.exists():
        c = pd.read_parquet(pre)
        return c[(c["h"] == h) & (c["saines"] == saines_seulement)].drop(columns=["h", "saines"])
    scores = _scores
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


def risque_en_clair(p, h=1):
    """Traduit un risque en fréquence observée : part des communes de la même tranche de risque qui ont
    réellement été en difficulté lors des campagnes simulées (plus honnête que le chiffre brut, car le
    modèle surestime légèrement les risques élevés)."""
    try:
        t = pd.read_csv(REPORTS / "calibration_tranches.csv")
        t = t[t["horizon"] == h]
        c = min(np.floor(p * 10 + 0.5) / 10, t["centre"].max())
        ligne = t[np.isclose(t["centre"], c)].iloc[0]
        q = ligne["observe"]
    except Exception:
        q = p
    n = int(round(q * 10))
    return f"environ {n} sur 10" if n >= 1 else "moins de 1 sur 10"


def fmt(x, nd=0):
    return f"{x:,.{nd}f}".replace(",", " ")


TEINTES = {"bleu": ("#000091", "#EEF1FF"), "gris": ("#555555", "#F2F2F2"),
           "vert": ("#18753C", "#EAF6EE"), "orange": ("#B34000", "#FDF1E6"), "rouge": ("#CE0500", "#FCEDEC")}


def rond(col, libelle, valeur, sur="", note="", teinte="bleu", aide=""):
    """Indicateur clé présenté dans un rond coloré sobre (remplace st.metric)."""
    c, f = TEINTES[teinte]
    titre = f' title="{aide}"' if aide else ""
    col.markdown(f'''<div class="rond-bloc"{titre}><div class="rond" style="--c:{c};--f:{f}">
      <div class="valeur">{valeur}</div>{f'<div class="sur">{sur}</div>' if sur else ''}</div>
      <div class="libelle">{libelle}{' ⓘ' if aide else ''}</div>{f'<div class="note">{note}</div>' if note else ''}</div>''',
                 unsafe_allow_html=True)


def pour_qui(public, question, teinte="bleu"):
    """Bandeau en tête d'onglet : à qui s'adresse la page, et à quelle question elle répond."""
    c, f = TEINTES[teinte]
    st.markdown(f'''<div class="pour-qui" style="--c:{c};--f:{f}"><span class="pq-etiquette">Pour</span>
      <span class="pq-public">{public}</span><span class="pq-question">{question}</span></div>''', unsafe_allow_html=True)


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
.bandeau { position: relative; text-align: center; padding: 70px 24px 60px; margin: 0 0 14px; border-radius: 6px;
    overflow: hidden; background: var(--photo) center 45% / cover, linear-gradient(135deg, #10106A, #2A2A9A); }
.bandeau .carte { display: inline-block; max-width: 760px; background: rgba(255, 255, 255, .93); border-radius: 8px;
    padding: 22px 34px 18px; box-shadow: 0 4px 18px rgba(0, 0, 0, .18); }
.bandeau .titre { font-size: 2.2rem; font-weight: 700; line-height: 1.15; letter-spacing: -0.01em; color: #000091; }
.bandeau .filet { width: 64px; height: 3px; margin: 12px auto 10px; background: linear-gradient(90deg, #000091 0 33%, #FFFFFF 33% 66%, #E1000F 66%);
    box-shadow: 0 0 0 1px #DDDDDD; }
.bandeau .sous-titre { font-size: 1.05rem; color: #3A3A3A; margin: 0 auto; }
.bandeau .auteur { margin-top: 10px; font-weight: 600; font-size: 0.95rem; color: #161616; }
.bandeau .mention { display: inline-block; margin-top: 10px; border: 1px solid #CFCFCF; color: #3A3A3A;
    padding: 3px 12px; font-size: 0.8rem; border-radius: 14px; background: #F6F6F6; }
.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #DDDDDD; }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; font-weight: 600; color: #3A3A3A; }
.stTabs [aria-selected="true"] { color: #000091 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #000091; height: 3px; }
[data-testid="stMetric"] { background: #F6F6F6; border-left: 4px solid #000091; padding: 12px 16px; }
[data-testid="stRadio"], [data-testid="stSlider"] { border: 1.5px solid #CFCFCF; border-radius: 10px;
    padding: 8px 14px 6px; background: #FFFFFF; }
[data-testid="stSlider"] { padding-bottom: 2px; }
[data-testid="stRadio"]:hover, [data-testid="stSlider"]:hover { border-color: #9A9AE0; }
[data-testid="stRadio"] label p, [data-testid="stSlider"] label p { font-weight: 600; }
.tab-sobre { width: 100%; border-collapse: collapse; font-size: 0.93rem; margin: 6px 0 4px; }
.tab-sobre th { text-align: left; font-weight: 600; color: #3A3A3A; border-bottom: 2px solid #000091; padding: 7px 10px; }
.tab-sobre td { border-bottom: 1px solid #E5E5E5; padding: 7px 10px; color: #161616; }
.tab-sobre td:not(:first-child), .tab-sobre th:not(:first-child) { text-align: right; }
.tab-sobre.texte td, .tab-sobre.texte th { text-align: left !important; }
.tab-sobre tr.fort td { font-weight: 700; background: #EEF1FF; }
.st-key-encart_anticipation { border: 1.5px solid #CFCFCF !important; border-radius: 10px !important;
    background: #FFFFFF; padding: 4px 8px; transition: background .25s, border-color .25s; }
.st-key-encart_anticipation:has(input:checked) { background: #FDF1E6; border-color: #B34000 !important; }
.st-key-encart_anticipation:has(input:checked) p, .st-key-encart_anticipation:has(input:checked) [data-testid="stCaptionContainer"] { color: #7A2C00; }
.pour-qui { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 12px; background: var(--f);
    border-left: 5px solid var(--c); padding: 10px 16px; margin: 6px 0 14px; }
.pour-qui .pq-etiquette { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--c); }
.pour-qui .pq-public { font-weight: 700; color: #161616; }
.pour-qui .pq-question { color: #3A3A3A; flex-basis: 100%; font-size: 0.95rem; }
.rond-bloc { display: flex; flex-direction: column; align-items: center; text-align: center; padding: 6px 4px 10px; }
.rond { width: 148px; height: 148px; border-radius: 50%; display: flex; flex-direction: column;
        align-items: center; justify-content: center; border: 3px solid var(--c); background: var(--f); }
.rond .valeur { font-size: 1.85rem; font-weight: 700; color: var(--c); line-height: 1.05; }
.rond .sur { font-size: 0.85rem; color: var(--c); margin-top: 2px; }
.rond-bloc .libelle { margin-top: 10px; font-weight: 600; color: #161616; font-size: 0.98rem; }
.rond-bloc .note { color: #555; font-size: 0.85rem; margin-top: 4px; max-width: 260px; line-height: 1.35; }
[data-testid="stMetricLabel"] { color: #3A3A3A; }
[data-testid="stMetricValue"] { color: #000091; font-weight: 700; }
.stButton button, .stDownloadButton button { border-radius: 0; background: #000091; color: white; border: none; }
.stButton button:hover, .stDownloadButton button:hover { background: #1212FF; color: white; }
[data-testid="stExpander"] { border-radius: 0; border-color: #DDDDDD; }
div[data-testid="stAlert"] { border-radius: 0; }
.pied { border-top: 1px solid #DDDDDD; margin-top: 32px; padding-top: 10px; color: #666; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

def photo_bandeau():
    """Photo du bandeau, intégrée à la page (pas de dépendance à un site extérieur)."""
    import base64
    chemin = Path(__file__).parent / "img" / "bercy.jpg"
    if not chemin.exists():
        return "none"
    return "url('data:image/jpeg;base64," + base64.b64encode(chemin.read_bytes()).decode() + "')"


PHOTO_BERCY = photo_bandeau()
st.markdown(f"""
<div class="bandeau" style="--photo:{PHOTO_BERCY}">
  <div class="carte">
  <div class="titre">Santé financière des communes</div>
  <div class="filet"></div>
  <div class="sous-titre">Outil d'aide à la préparation du réseau d'alerte et à l'analyse financière des communes</div>
  <div class="auteur">Oscar Benhamou</div>
  <span class="mention">Version pilote, non officielle · données publiques OFGL / DGFiP</span>
  </div>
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
                   "Fiabilité du modèle", "Mettre à jour les données"])
st.markdown("<div class='pied'>Version pilote réalisée par Oscar Benhamou à partir des données publiques de "
            "l'OFGL (comptes des communes, balances comptables DGFiP). Il ne s'agit pas d'un outil officiel "
            "de la DGFiP. Code source : github.com/oscarbenhamou/sante-fi-communes</div>", unsafe_allow_html=True)


# ================================================================ 1. CAMPAGNE (bureau GP2A)
with onglets[0]:
    pour_qui("Bureau métier GP2A, et services d'analyse financière des directions départementales",
             "Quelles communes examiner en priorité lors de la campagne du réseau d'alerte, et combien de vraies "
             "difficultés attendre selon le nombre de communes que le réseau peut examiner ?", "bleu")
    with st.expander("Qu'est-ce que le réseau d'alerte des finances locales ?", expanded=False):
        st.markdown(
            "Chaque année, les services de la **DGFiP**, en lien avec les **préfectures**, repèrent les collectivités "
            "dont les finances se dégradent. Ce dispositif, interne à l'administration, a été créé par une circulaire "
            "de 2001 et rénové en 2013. Son but est la **prévention** : identifier tôt les communes qui risquent de ne "
            "plus pouvoir équilibrer leurs comptes ou rembourser leur dette, pour analyser leur situation et les "
            "accompagner avant que la difficulté ne devienne grave. Comme les moyens d'analyse sont limités et qu'il "
            "y a près de 35 000 communes, tout l'enjeu est de **bien choisir les communes à examiner** : c'est ce que "
            "cet outil cherche à améliorer.")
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
        with st.container(border=True, key="encart_anticipation"):
            anticiper = st.toggle("**Campagne d'anticipation** : ne proposer que des communes encore saines aujourd'hui",
                                  help="Sans cette option, la liste est dominée par des communes déjà en difficulté, "
                                       "que les règles actuelles repèrent aussi. Avec elle, l'outil cherche celles "
                                       "qui vont basculer.")
            st.caption("Activée : la liste ne contient que des communes dont les comptes actuels sont sains, "
                       "pour agir avant que la difficulté soit visible." if anticiper else
                       "Désactivée : la liste contient surtout des communes déjà en difficulté, à confirmer et prioriser.")

        cc = courbes_capacite(scores, h, anticiper)
        a_k = cc[cc["k"] == k]
        attendu = a_k.groupby("modèle").agg(moy=("vrais", "mean"), mini=("vrais", "min"),
                                            maxi=("vrais", "max"), anticipes=("vrais_anticipes", "mean"),
                                            total=("total", "mean"))
        lg, se, pe = attendu.loc["LightGBM"], attendu.loc["Score expert"], attendu.loc["Persistance"]

        m = st.columns(4)
        rond(m[0], "Vraies difficultés attendues", f"≈ {fmt(lg.moy)}", f"sur {k} alertes",
             f"fourchette observée : {fmt(lg.mini)} à {fmt(lg.maxi)}", "bleu",
             "Moyenne des années de test 2015-2025.")
        rond(m[1], "Avec un barème expert", f"≈ {fmt(se.moy)}", f"sur {k} alertes",
             f"+{fmt(lg.moy - se.moy)} avec le modèle", "gris")
        part, plafond = lg.moy / lg.total, min(k, lg.total) / lg.total
        rond(m[2], "Part du problème national couverte", f"{part:.0%}", f"des {fmt(lg.total)} communes",
             f"Chaque année, environ {fmt(lg.total)} communes sont en difficulté. En examinant {k} communes, le réseau "
             f"ne peut en couvrir que {plafond:.0%} au maximum ; la liste du modèle atteint {part / plafond:.0%} "
             f"de ce maximum. Augmenter le nombre de communes examinées fait monter ce chiffre.", "vert")
        rond(m[3], "Alertes anticipées", f"≈ {fmt(lg.anticipes)}", f"sur {k} alertes",
             "Communes dont les comptes actuels sont sains (épargne positive, dette remboursable en moins de 12 ans), "
             "mais qui seront en difficulté l'année suivante. Aucune règle appliquée aux comptes actuels ne peut les "
             "repérer : c'est l'apport propre de la prévision.", "orange")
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
    pour_qui("Conseillers aux décideurs locaux et chargés de mission d'analyse financière",
             "Que dit le modèle d'une commune précise, pourquoi, et quels points vérifier avec ses comptes ?", "vert")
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
                    col.markdown(f"Risque estimé : **{l['proba_difficulte']:.0%}**, soit {risque_en_clair(l['proba_difficulte'], h)} "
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
            lignes.append(f"- **Dette** : il faudrait **{cd:.1f} années**".replace(".", ",") + f" d'épargne pour rembourser toute la dette "
                          f"(plafond de référence : {SEUIL_DESENDETTEMENT} ans ; médiane des pairs : "
                          f"{med['capacite_desendettement']:.1f} ans).".replace(".", ",", 1))
        lignes.append(f"- **Trésorerie** : le fonds de roulement couvre **{rder['fonds_roulement_jours']:.0f} jours** "
                      f"de dépenses de fonctionnement (pairs : {med['fonds_roulement_jours']:.0f} jours).")
        pp = panel[(panel[ANNEE] == derniere) & (panel["classe_taille"] == strate)]
        pp = pp[pp[RRF] > 0]

        def sur_100(serie_num, serie_den):
            return serie_num / serie_den * 100

        rig = sur_100(der["Frais de personnel"] + der["Charges financières"], der[RRF])
        rig_m = sur_100(pp["Frais de personnel"] + pp["Charges financières"], pp[RRF]).median()
        lignes.append(f"- **Rigidité** : salaires et intérêts de la dette, deux charges impossibles à réduire vite, "
                      f"absorbent **{rig:.0f} €** sur 100 € de recettes (pairs : {rig_m:.0f} €). Les frais de personnel "
                      f"représentent {rder['part_frais_personnel']:.0%} des dépenses (pairs : {med['part_frais_personnel']:.0%}).")
        etat = sur_100(der["Concours de l'Etat"], der[RRF])
        etat_m = sur_100(pp["Concours de l'Etat"], pp[RRF]).median()
        impots = sur_100(der["Impôts locaux"], der[RRF])
        lignes.append(f"- **Dépendance à l'État** : les dotations de l'État (DGF, péréquation, compensations) "
                      f"apportent **{etat:.0f} €** sur 100 € de recettes (pairs : {etat_m:.0f} €) ; les impôts locaux, "
                      f"dont la commune vote le taux, {impots:.0f} €.")
        if teb > 0:
            sens, sens_m = 1 / teb, 1 / teb_m if teb_m > 0 else np.nan
            lignes.append(f"- **Sensibilité** : si les recettes de fonctionnement baissaient de 1 % sans que les dépenses "
                          f"suivent, l'épargne brute baisserait d'environ **{sens:.0f} %** (pairs : {sens_m:.0f} %). "
                          f"Plus l'épargne est mince, plus un petit choc la fait fondre.")
        else:
            lignes.append("- **Sensibilité** : l'épargne brute est déjà négative ou nulle : toute baisse de recettes "
                          "creuse directement le déficit de fonctionnement.")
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

        g5, g6 = st.columns(2)
        g5.markdown("**La dette** : encours total, épargne brute et remboursement annuel (€)")
        dette = hist[[ANNEE, DETTE, EB, "Annuité de la dette"]].rename(
            columns={DETTE: "Encours de dette", EB: "Épargne brute", "Annuité de la dette": "Remboursement annuel"})
        dl = dette.melt(ANNEE, var_name="Série", value_name="€")
        series_d = ["Encours de dette", "Épargne brute", "Remboursement annuel"]
        g5.altair_chart(alt.Chart(dl).mark_line(point=True).encode(
            x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("€:Q", title="€"),
            color=alt.Color("Série:N", sort=series_d, scale=alt.Scale(domain=series_d, range=["#161616", "#18753C", "#B34000"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[f"{ANNEE}:O", "Série:N", alt.Tooltip("€:Q", format=",.0f")]), width="stretch")
        g5.caption("Si l'encours monte pendant que l'épargne baisse, la capacité de désendettement se dégrade. Le "
                   "remboursement annuel (capital et intérêts) doit rester couvert par l'épargne brute.")
        g6.markdown("**La trésorerie** : fonds de roulement, en jours de dépenses de fonctionnement")
        tr = rat[[ANNEE, "fonds_roulement_jours"]].dropna()
        g6.altair_chart(alt.Chart(tr).mark_line(point=True, color="#000091").encode(
            x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("fonds_roulement_jours:Q", title="jours"),
            tooltip=[f"{ANNEE}:O", alt.Tooltip("fonds_roulement_jours:Q", title="jours", format=".0f")])
            + alt.Chart(pd.DataFrame({"y": [med["fonds_roulement_jours"]]})).mark_rule(color="#929292", strokeDash=[4, 4]).encode(y="y:Q"),
            width="stretch")
        g6.caption("Pointillé : médiane des communes de même taille. Une trésorerie qui fond plusieurs années de suite "
                   "signale une commune qui puise dans ses réserves.")

        RECETTES = {"Impôts locaux": "Impôts locaux", "Autres impôts et taxes": "Autres impôts et taxes",
                    "Concours de l'Etat": "Dotations de l'État", "Subventions reçues et participations": "Subventions et participations",
                    "Ventes de biens et services": "Ventes de biens et services", "Autres recettes de fonctionnement": "Autres"}
        DEPENSES = {"Frais de personnel": "Personnel", "Achats et charges externes": "Achats et charges externes",
                    "Dépenses d'intervention": "Interventions (subventions, CCAS, SDIS…)",
                    "Charges financières": "Intérêts de la dette", "Autres dépenses de fonctionnement": "Autres"}

        def empile(colonnes, couleurs):
            t = hist[[ANNEE, *colonnes]].rename(columns=colonnes).melt(ANNEE, var_name="Poste", value_name="€")
            ordre = list(colonnes.values())
            t["ordre"] = t["Poste"].map({p: i for i, p in enumerate(ordre)})
            return alt.Chart(t).mark_bar().encode(
                x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("sum(€):Q", title="€"),
                color=alt.Color("Poste:N", sort=ordre, scale=alt.Scale(domain=ordre, range=couleurs),
                                legend=alt.Legend(orient="bottom", columns=2, title=None, labelLimit=320)),
                order=alt.Order("ordre:Q"), tooltip=[f"{ANNEE}:O", "Poste:N", alt.Tooltip("€:Q", format=",.0f")])

        g3, g4 = st.columns(2)
        g3.markdown("**D'où viennent les recettes ?** (fonctionnement, €)")
        g3.altair_chart(empile(RECETTES, ["#000091", "#6A6AF4", "#B34000", "#E4794A", "#18753C", "#C9C9C9"]), width="stretch")
        g3.caption("En orange, ce que la commune ne décide pas : dotations de l'État et subventions. En bleu foncé, "
                   "les impôts locaux, seul levier dont elle vote le taux.")
        g4.markdown("**À quoi servent les dépenses ?** (fonctionnement, €)")
        g4.altair_chart(empile(DEPENSES, ["#CE0500", "#E4794A", "#FBB8A0", "#161616", "#C9C9C9"]), width="stretch")
        g4.caption("En rouge et en noir, les charges rigides : personnel et intérêts de la dette, difficiles à "
                   "réduire à court terme.")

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
    pour_qui("Bureau métier GP2A", "Comment évoluent les finances de l'ensemble des communes : le contexte "
             "dans lequel lire les alertes.", "gris")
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
    md = lambda x: f"{x / 1e9:.1f}".replace(".", ",")
    rond(m[0], f"Épargne brute des communes {derniere}", md(d[EB]), "Md€",
         f"{d[EB] / p_[EB] - 1:+.1%} sur un an".replace(".", ","), "bleu")
    rond(m[1], TEB, f"{d[TEB]:.1%}".replace(".", ","), "",
         f"{(d[TEB] - p_[TEB]) * 100:+.1f} point sur un an".replace(".", ","), "vert")
    rond(m[2], "Besoin de financement", md(d['Capacité ou besoin de financement']), "Md€", "", "gris")
    rond(m[3], PART, f"{d[PART]:.1%}".replace(".", ","), "",
         f"{(d[PART] - p_[PART]) * 100:+.1f} point sur un an".replace(".", ","), "rouge")
    st.caption("Ce sont des comptes constatés (comptes de gestion des communes, dernière année close : "
               f"{derniere}), pas des projections. Contrôle : les totaux d'épargne brute et nette coïncident avec ceux "
               "publiés par l'OFGL dans son rapport 2026.")

    # Graphiques alignés deux à deux (même hauteur, même style), comme dans la fiche commune
    serie = agg.rename(columns={TEB: "teb", PART: "part", "Part de la DGF dans les recettes": "dgf",
                                "Capacité ou besoin de financement": "cbf"})
    serie["eb_md"], serie["cbf_md"] = serie[EB] / 1e9, serie["cbf"] / 1e9
    serie["en_md"] = panel.groupby(ANNEE)["Epargne nette"].sum().to_numpy() / 1e9
    HAUT = 250

    def graphe(col, titre, legende, y, fmt_axe, couleur="#000091", fmt_info=None, zero=False):
        col.markdown(f"**{titre}**")
        ch = alt.Chart(serie).mark_line(point=alt.OverlayMarkDef(color=couleur, size=28), color=couleur).encode(
            x=alt.X(f"{ANNEE}:O", title=None),
            y=alt.Y(f"{y}:Q", title=None, axis=alt.Axis(format=fmt_axe), scale=alt.Scale(zero=zero)),
            tooltip=[alt.Tooltip(f"{ANNEE}:O", title="Année"), alt.Tooltip(f"{y}:Q", title=titre, format=fmt_info or fmt_axe)])
        col.altair_chart((ch + regles_chocs(int(serie[ANNEE].min()), derniere)).properties(height=HAUT), width="stretch")
        col.caption(legende)

    l1a, l1b = st.columns(2, gap="large")
    l1a.markdown("**Épargne brute et épargne nette, en milliards d'euros**")
    ep = serie[[ANNEE, "eb_md", "en_md"]].rename(columns={"eb_md": "Épargne brute", "en_md": "Épargne nette"}) \
        .melt(ANNEE, var_name="Série", value_name="Md€")
    l1a.altair_chart((alt.Chart(ep).mark_line(point=True).encode(
        x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Md€:Q", title=None, axis=alt.Axis(format=".0f"), scale=alt.Scale(domain=[0, 20])),
        color=alt.Color("Série:N", scale=alt.Scale(domain=["Épargne brute", "Épargne nette"], range=["#000091", "#6A8BFF"]),
                        legend=alt.Legend(orient="top-left", title=None, fillColor="white", padding=4)),
        tooltip=[f"{ANNEE}:O", "Série:N", alt.Tooltip("Md€:Q", format=".2f")])
        + regles_chocs(int(serie[ANNEE].min()), derniere)).properties(height=HAUT), width="stretch")
    l1a.caption("Épargne nette = épargne brute moins le remboursement du capital de la dette : ce qui reste pour investir.")
    graphe(l1b, "Taux d'épargne brute", "Épargne dégagée pour 100 € de recettes de fonctionnement.", "teb", ".1%",
           fmt_info=".1%")

    l2a, l2b = st.columns(2, gap="large")
    graphe(l2a, "Capacité (+) ou besoin (−) de financement, en milliards d'euros",
           "Négatif : les communes empruntent ou puisent dans leur trésorerie pour financer leurs investissements.",
           "cbf_md", ".1f", couleur="#555555", zero=True)
    graphe(l2b, "Part des communes en difficulté", "Épargne brute négative, ou dette supérieure à 12 années d'épargne.",
           "part", ".0%", couleur="#CE0500", fmt_info=".1%", zero=True)

    l3a, l3b = st.columns(2, gap="large")
    graphe(l3a, "Dépendance à la DGF", "Part de la dotation globale de fonctionnement dans les recettes de fonctionnement.",
           "dgf", ".0%", couleur="#B34000", fmt_info=".1%", zero=True)
    l3b.markdown("**Part des communes en difficulté, selon leur taille**")
    par_taille = (ratios.groupby([ANNEE, "classe_taille"], observed=True)["en_difficulte"].mean()
                  .rename("Part").reset_index())
    l3b.altair_chart(alt.Chart(par_taille).mark_line(point=True).encode(
        x=alt.X(f"{ANNEE}:O", title=None), y=alt.Y("Part:Q", title=None, axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 0.35])),
        color=alt.Color("classe_taille:N", sort=NOMS_CLASSES, title=None,
                        scale=alt.Scale(range=["#000091", "#6A8BFF", "#B34000", "#E4794A", "#18753C"]),
                        legend=alt.Legend(orient="top", direction="horizontal", columns=5, offset=-24, fillColor="white")),
        tooltip=[f"{ANNEE}:O", alt.Tooltip("classe_taille:N", title="Taille"), alt.Tooltip("Part:Q", format=".1%")])
        .properties(height=HAUT), width="stretch")
    l3b.caption("Les petites communes sont plus souvent au-delà des seuils : une seule opération peut faire basculer "
                "leurs ratios une année donnée.")

# ================================================================ 4. FIABILITÉ
with onglets[3]:
    pour_qui("Équipe données et IA de la DTNum, et bureau métier GP2A pour valider les critères de qualité",
             "Le modèle est-il fiable, stable dans le temps, bien calibré, et meilleur que les alternatives, "
             "dont les modèles de fondation ?", "orange")
    NOMS = {"LightGBM": "Modèle (LightGBM)", "Logistique": "Régression logistique", "Score expert": "Barème expert",
            "Persistance": "Situation actuelle", "Hasard": "Hasard (référence)"}
    COUL = {"Modèle (LightGBM)": "#000091", "Régression logistique": "#6A8BFF", "Barème expert": "#18753C",
            "Situation actuelle": "#6E4B3A", "Hasard (référence)": "#929292",
            "TimesFM 2.5": "#CE0500", "Chronos-2": "#E4794A", "Référence naïve": "#C9A227"}
    virg = lambda x, nd=2: f"{x:.{nd}f}".replace(".", ",")
    pct = lambda x: f"{x:.0%}".replace("%", " %")

    def tableau_html(df, colonne_forte=None, texte=False):
        """Tableau sobre, aligné, comme dans la fiche commune."""
        tete = "".join(f"<th>{c}</th>" for c in df.columns)
        lignes = "".join("<tr" + (' class="fort"' if colonne_forte and r[0] == colonne_forte else "") + ">"
                         + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
        st.markdown(f'<table class="tab-sobre{" texte" if texte else ""}"><thead><tr>{tete}</tr></thead><tbody>{lignes}</tbody></table>',
                    unsafe_allow_html=True)

    st.markdown("**Méthode de test.** Pour chaque année passée, chaque méthode n'a utilisé que ce qui était connu à "
                "cette date ; ses alertes sont ensuite comparées à ce qui s'est réellement passé. On simule ainsi "
                "11 campagnes successives (2015 à 2025), sans jamais tricher avec l'avenir.")
    with st.expander("Les méthodes comparées : ce que fait chacune"):
        tableau_html(pd.DataFrame([
            ["Hasard (référence)", "Tire des communes au hasard", "L'étalon : ce que vaut une liste sans aucune information"],
            ["Situation actuelle", "Suppose que les communes en difficulté aujourd'hui le resteront", "Ce qu'on ferait sans outil"],
            ["Barème expert", "Additionne des points selon des règles d'analyse financière (épargne faible, dette lourde, trésorerie basse…)",
             "L'approche par règles classique (ce n'est pas l'outil SCORE)"],
            ["Régression logistique", "Modèle statistique simple : chaque ratio pèse par un coefficient fixe", "Apprentissage simple et transparent"],
            ["Modèle (LightGBM)", "Combine des centaines d'arbres de décision qui captent seuils et combinaisons de ratios", "Le modèle retenu"],
            ["TimesFM 2.5, Chronos-2", "Modèles de fondation pré-entraînés : prolongent l'historique de chaque commune, sans apprentissage sur nos données",
             "L'alternative à tester demandée par l'offre"]],
            columns=["Méthode", "Ce qu'elle fait", "Pourquoi elle est là"]), texte=True)

    bt = lire(REPORTS / "resultats_backtest.csv")
    if bt is not None:
        st.markdown("### 1. Le modèle trouve-t-il les bonnes communes ?")
        c1, c2 = st.columns(2)
        h = c1.radio("Horizon ", ["1 an", "3 ans"], horizontal=True)
        pop = c2.radio("Communes évaluées", ["toutes les communes", "saines en T (nouvelles entrées)"], horizontal=True,
                       format_func=lambda x: "Toutes" if x.startswith("toutes") else "Seulement les communes encore saines")
        sel = bt[(bt["horizon"] == h) & (bt["population"] == pop)].copy()
        sel["Année prévue"] = sel["origine_test"] + (1 if h == "1 an" else 3)
        sel["Méthode"] = sel["modèle"].map(NOMS)
        hasard = sel[sel["modèle"] == "LightGBM"].assign(**{"Méthode": "Hasard (référence)"})
        hasard["P@100"] = hasard["P@500"] = hasard["AUC-PR"] = hasard["taux_de_base"]
        tout = pd.concat([sel, hasard])
        st.markdown("**Sur 100 alertes, combien se confirment ?** Chaque point est une campagne simulée.")
        ordre = list(COUL)[:5]
        st.altair_chart((alt.Chart(tout).mark_line(point=True).encode(
            x=alt.X("Année prévue:O", title=None),
            y=alt.Y("P@100:Q", title=None, axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Méthode:N", sort=ordre, scale=alt.Scale(domain=ordre, range=[COUL[m] for m in ordre]),
                            legend=alt.Legend(orient="top", title=None)),
            strokeDash=alt.condition(alt.datum["Méthode"] == "Hasard (référence)", alt.value([4, 4]), alt.value([1, 0])),
            tooltip=["Année prévue:O", "Méthode:N", alt.Tooltip("P@100:Q", format=".0%")])
            + regles_chocs(2015, 2028)).properties(height=280), width="stretch")
        moy = tout.groupby("Méthode")[["P@100", "P@500", "AUC-PR"]].mean().reindex(ordre)
        base = moy.loc["Hasard (référence)", "P@100"]
        tableau_html(pd.DataFrame({
            "Méthode": moy.index,
            "Sur 100 alertes": [pct(v) for v in moy["P@100"]],
            "Sur 500 alertes": [pct(v) for v in moy["P@500"]],
            "Note globale du classement (AUC-PR)": [virg(v) for v in moy["AUC-PR"]],
            "Fois mieux que le hasard (sur 100)": [virg(v / base, 1) + " ×" for v in moy["P@100"]]}),
            "Modèle (LightGBM)")
        st.caption(f"Moyennes des campagnes simulées. Le hasard trouve autant de difficultés que leur part dans la "
                   f"population ({pct(base)}) : c'est l'étalon commun à toutes les méthodes. L'AUC-PR note tout le "
                   "classement, de la première à la dernière commune : 1 = parfait, le hasard obtient le taux de base.")

    ic = lire(REPORTS / "bootstrap_ic.csv")
    if ic is not None:
        st.markdown("### 2. L'avance du modèle est-elle due à la chance ?")
        v = ic[(ic["métrique"] == "AUC-PR") & (ic["modèle"] != "LightGBM")].copy()
        st.markdown(
            "Non. On a rejoué l'évaluation **500 fois** en tirant au sort, avec remise, les années de test "
            "(bootstrap). À chaque tirage, on mesure l'écart de note globale entre le modèle et chaque autre méthode. "
            f"Dans **les {len(v)} comparaisons** (3 méthodes × 2 horizons × 2 populations), toute la fourchette des "
            "écarts reste au-dessus de zéro : l'avance du modèle ne s'explique pas par la chance d'une année "
            "favorable. Elle est la plus nette face au barème expert et à la situation actuelle, plus faible mais "
            "certaine face à la régression logistique.")
        with st.expander("Voir le détail des 12 comparaisons"):
            tableau_html(pd.DataFrame({
                "Horizon": v["horizon"],
                "Communes évaluées": v["population"].map(lambda x: "Toutes" if x.startswith("toutes") else "Encore saines"),
                "Comparé à": v["modèle"].map(NOMS),
                "Avance du modèle (AUC-PR)": [f"+{virg(x, 3)}" for x in v["écart_LightGBM"]],
                "Fourchette à 95 %": [f"{virg(a, 3)} à {virg(b, 3)}" for a, b in zip(v["écart_IC95_bas"], v["écart_IC95_haut"])],
                "Conclusion": np.where(v["écart_significatif"], "avance certaine", "non significatif")}), texte=True)

    cal = lire(REPORTS / "calibration_tranches.csv")
    if cal is not None:
        st.markdown("### 3. Les risques annoncés sont-ils honnêtes ?")
        st.markdown(
            "Si l'outil annonce « 30 % de risque », environ 3 communes sur 10 de ce type doivent effectivement "
            "basculer. Pour le vérifier, on reprend **toutes les prévisions faites lors des campagnes simulées** "
            "(une par commune et par année, soit environ 380 000 à 1 an), on les regroupe selon ce que l'outil "
            "aurait dit : **« environ 1 sur 10 »** (risque de 5 à 15 %), **« environ 2 sur 10 »** (15 à 25 %), et ainsi "
            "de suite. Dans chaque groupe, on compare cette promesse à la part des communes réellement en difficulté "
            "l'année visée.")
        hc = st.radio("Horizon   ", [1, 3], format_func=lambda x: "1 an" if x == 1 else "3 ans", horizontal=True)
        c = cal[cal["horizon"] == hc].copy()
        g1, g2 = st.columns([3, 2], gap="large")
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#929292").encode(x="x:Q", y="y:Q")
        barres = alt.Chart(c).mark_rule(color="#6A8BFF", strokeWidth=2).encode(x="centre:Q", y="IC95_bas:Q", y2="IC95_haut:Q")
        points = alt.Chart(c).mark_line(point=alt.OverlayMarkDef(size=60, color="#000091"), color="#000091").encode(
            x=alt.X("centre:Q", title="ce que dit l'outil (chances sur 10)", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(values=[i / 10 for i in range(11)], labelExpr="round(datum.value * 10)")),
            y=alt.Y("observe:Q", title="part réellement en difficulté", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("annonce_en_clair:N", title="L'outil dit"), alt.Tooltip("tranche:N", title="Risque"),
                     alt.Tooltip("n:Q", title="Prévisions", format=",d"),
                     alt.Tooltip("risque_annonce:Q", title="Annoncé", format=".1%"), alt.Tooltip("observe:Q", title="Observé", format=".1%")])
        g1.altair_chart((diag + barres + points).properties(height=320), width="stretch")
        g1.caption("Axe vertical : part réellement en difficulté. Diagonale en pointillé : promesse parfaitement tenue. Trait bleu clair : fourchette à 95 %, "
                   "plus large quand la tranche contient peu de communes.")
        with g2:
            tableau_html(pd.DataFrame({
                "L'outil dit": c["annonce_en_clair"],
                "Risque annoncé": c["tranche"],
                "Prévisions": [f"{int(x):,}".replace(",", " ") for x in c["n"]],
                "Réellement en difficulté": [f"{x:.0%}".replace("%", " %") for x in c["observe"]]}))
        ecart = (c["risque_annonce"] - c["observe"])
        haut = c[c["centre"] >= 0.4]
        st.markdown(
            f"**Ce qu'on lit.** Jusqu'à « 3 sur 10 », là où se trouvent l'immense majorité des communes, la promesse "
            f"est tenue. Au-delà, le modèle **surestime un peu** : de {virg((haut['risque_annonce'] - haut['observe']).min() * 100, 0)} "
            f"à {virg((haut['risque_annonce'] - haut['observe']).max() * 100, 0)} points selon la tranche"
            + (", un écart qui grandit à 3 ans" if hc == 1 else "") + ". "
            "Pour rester honnête, la fiche commune ne traduit donc pas le chiffre brut : elle affiche la fréquence "
            "réellement observée dans la tranche (par exemple, pour un risque annoncé de 87 % à 1 an, « environ 8 "
            "communes sur 10 » et non 9). Le classement des communes, lui, n'est pas affecté : une commune à 80 % "
            "reste plus risquée qu'une commune à 60 %.")
        st.markdown(
            "**À quoi cela sert pour décider ?**\n"
            "- **Dimensionner la campagne** : en additionnant les fréquences observées des communes retenues, on "
            "obtient le nombre de vraies difficultés à attendre, et donc la charge d'analyse, avant de lancer la "
            "campagne.\n"
            "- **Fixer des seuils en connaissance de cause** : à 1 an, les communes au-delà de 50 % de risque annoncé "
            "ont été en difficulté environ une fois sur deux à trois fois sur quatre ; le seuil d'« Alerte » se règle "
            "selon les moyens disponibles, en sachant ce qu'il implique.\n"
            "- **Parler juste aux élus** : le conseiller peut dire « sur 10 communes comme la vôtre, environ 3 ont "
            "basculé », une phrase fondée sur ce qui s'est réellement produit.\n"
            "- **Comparer d'une année sur l'autre** : une même tranche de risque garde le même sens d'une année à "
            "l'autre, ce qui permet de suivre l'évolution d'une commune.")

    fd = lire(REPORTS / "fondation_par_date.csv")
    st.markdown("### 4. Et les modèles de fondation ?")
    if fd is not None:
        fd = fd[fd["AUC-PR"].notna()].copy()
        fd["Méthode"] = fd["méthode"].map({"LightGBM": "Modèle (LightGBM)", "Situation actuelle": "Situation actuelle",
                                           "timesfm-2.5": "TimesFM 2.5", "chronos-2": "Chronos-2", "naif": "Référence naïve"})
        n_ech = int(fd["n"].iloc[0])
        gagne = (fd.pivot_table(index=["horizon", "origine"], columns="Méthode", values="AUC-PR")
                 .pipe(lambda p: sum(int((p["Modèle (LightGBM)"] > p[m]).sum()) for m in ["TimesFM 2.5", "Chronos-2"])))
        st.markdown(
            "Les modèles de fondation (TimesFM 2.5 de Google, Chronos-2 d'Amazon) sont pré-entraînés sur des milliards "
            "de points de séries temporelles. On les utilise **sans aucun entraînement** : pour chaque commune, ils "
            "prolongent son historique d'épargne brute et de dette, et le risque est lu sur leur prévision. Ils sont "
            f"comparés au modèle sur **4 dates par horizon**, avec à chaque date les mêmes {n_ech} communes tirées au hasard. "
            f"Le **modèle entraîné (LightGBM)** obtient une meilleure note que TimesFM et que Chronos-2 dans **{gagne} "
            "comparaisons sur 16** (2 modèles de fondation × 4 dates × 2 horizons). La seule exception : Chronos-2 "
            "le dépasse de peu pour la prévision de 2025 à 3 ans. Les modèles de fondation battent pourtant les "
            "références simples : ils captent un vrai signal dans l'historique de chaque commune. Mais comparer les "
            "communes entre elles, ce que fait le modèle entraîné sur les 35 000 communes, apporte bien plus.")
        st.markdown(
            "**Comment lire la note globale (AUC-PR) ?** Imaginez qu'on parcoure le classement de la commune la plus "
            "risquée à la moins risquée. À chaque fois qu'on rencontre une commune réellement en difficulté, on "
            "regarde quelle part des communes déjà parcourues l'était aussi ; la note est la moyenne de ces parts. "
            "**1** : toutes les difficultés sont en tête de liste. **0,11** : c'est ce qu'obtient un classement au "
            "hasard (la part des communes en difficulté). **0,51** pour le modèle à 1 an : en moyenne, au moment où "
            "l'on tombe sur une vraie difficulté, une commune examinée sur deux l'était, soit près de 5 fois mieux "
            "que le hasard. La note juge tout le classement, pas seulement les 100 premières communes.")
        synth = fd.groupby(["Méthode", "horizon"])["AUC-PR"].mean().unstack()
        base_h = fd.groupby("horizon")["taux_de_base"].mean()
        synth.loc["Hasard (référence)"] = base_h
        ordre_f = ["Modèle (LightGBM)", "Chronos-2", "TimesFM 2.5", "Référence naïve", "Situation actuelle", "Hasard (référence)"]
        synth = synth.reindex([m for m in ordre_f if m in synth.index])
        g1, g2 = st.columns([2, 3], gap="large")
        with g1:
            tableau_html(pd.DataFrame({"Méthode": synth.index,
                                       "Note globale à 1 an": [virg(x) for x in synth[1]],
                                       "Note globale à 3 ans": [virg(x) for x in synth[3]]}), "Modèle (LightGBM)")
            st.caption("AUC-PR moyenne sur 4 dates. Référence naïve : dernière valeur connue, avec une incertitude "
                       "tirée des variations passées.")
        h_f = g2.radio("Horizon  ", [1, 3], format_func=lambda x: "1 an" if x == 1 else "3 ans", horizontal=True)
        d = fd[fd["horizon"] == h_f].assign(**{"Année prévue": lambda x: x["origine"] + h_f})
        ordre_g = [m for m in ordre_f if m != "Hasard (référence)"]
        g2.altair_chart(alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("Année prévue:O", title=None), y=alt.Y("AUC-PR:Q", title="note globale (AUC-PR)", scale=alt.Scale(zero=False)),
            color=alt.Color("Méthode:N", sort=ordre_g, scale=alt.Scale(domain=ordre_g, range=[COUL[m] for m in ordre_g]),
                            legend=alt.Legend(orient="top", title=None, columns=3)),
            tooltip=["Année prévue:O", "Méthode:N", alt.Tooltip("AUC-PR:Q", format=".2f")]).properties(height=300), width="stretch")
        st.caption(f"À noter : faire tourner les modèles de fondation sur les 35 000 communes à chaque date aurait "
                   f"demandé plusieurs heures de calcul ; ce test porte donc sur {n_ech} communes tirées au hasard à "
                   "chaque date, les mêmes pour toutes les méthodes. Ses notes servent à **comparer les méthodes entre "
                   "elles** ; elles ne se comparent pas aux chiffres de la partie 1, calculés sur toutes les communes "
                   "et sur 11 années.")
        st.markdown(
            "**Pourquoi toutes les méthodes font moins bien à 3 ans, et de moins en moins ces dernières années ?**\n"
            "- **L'avenir lointain dépend de ce qui n'est pas encore dans les comptes** : décisions de la commune "
            "(hausse d'impôts, report d'un investissement, nouvel emprunt), décisions de l'État (dotations) et chocs "
            "extérieurs. Plus l'horizon est lointain, plus ces événements pèsent face à la situation de départ.\n"
            "- **Les difficultés ne durent pas toujours** : une commune en difficulté aujourd'hui a souvent corrigé sa "
            "trajectoire trois ans plus tard, et une commune saine peut basculer ; le lien entre aujourd'hui et "
            "dans trois ans est donc plus faible.\n"
            "- **Le modèle apprend sur des données plus anciennes** : pour prévoir à 3 ans depuis 2022, il ne peut "
            "apprendre que sur des cas dont l'issue était connue en 2022, donc observés jusqu'en 2019, avant "
            "l'inflation. Les prévisions de 2023 et 2025 ont traversé le choc de l'énergie et de l'inflation, "
            "imprévisible dans les comptes de départ, et la hausse récente des difficultés dans les petites communes.\n\n"
            "C'est pourquoi l'outil distingue les deux horizons : à 1 an pour choisir les communes à examiner, à 3 ans "
            "comme signal de vigilance à confirmer.")
    hy = lire(REPORTS / "hybride_par_date.csv")
    if hy is not None:
        piv = hy.pivot(index="origine", columns="méthode", values="AUC-PR")
        ecart = piv.iloc[:, 1] - piv.iloc[:, 0]
        st.markdown(
            "**Et en combinant les deux ?** On a donné au modèle, comme variables supplémentaires, les prévisions de "
            f"TimesFM pour chaque commune et chaque année (1 000 communes, {len(piv)} dates de test). Résultat : "
            f"aucun gain. La note globale varie de {virg(ecart.mean(), 3)} en moyenne, et le modèle combiné ne gagne "
            f"qu'à {int((ecart > 0).sum())} dates sur {len(piv)}. Les prévisions de TimesFM n'apportent pas "
            "d'information que les ratios financiers du modèle ne contiennent déjà. Conclusion : on garde le modèle "
            "seul, plus simple à maintenir et à expliquer.")

# ================================================================ 5. MISE À JOUR
with onglets[4]:
    pour_qui("Bureau métier GP2A, avec l'appui de la DTNum",
             "Intégrer une nouvelle année de comptes et relancer les prévisions, sans écrire de code.", "gris")
    st.markdown(
        "Importer les comptes d'une nouvelle année (ou corriger une année) au format OFGL, par exemple "
        "l'export filtré :  \n`https://data.ofgl.fr/api/explore/v2.1/catalog/datasets/ofgl-base-communes/"
        "exports/csv?use_labels=true&refine=exer:2026&refine=type_de_budget:Budget%20principal`")
    if EN_LIGNE:
        st.info("Dans la version en ligne, l'import est désactivé : il demande les données complètes et les "
                "bibliothèques de calcul, installées sur le poste de travail. Voir le README pour l'utiliser en local.")
        st.stop()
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
            st.cache_resource.clear()
            statut.update(label="Mise à jour terminée : rechargez la page.", state="complete")
