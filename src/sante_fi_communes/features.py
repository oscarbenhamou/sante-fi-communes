"""Ratios financiers, cible « en difficulté » et table d'apprentissage.

Règle anti-fuite : pour une prévision faite depuis l'exercice t (l'« origine »),
les variables n'utilisent que les exercices <= t et la cible porte sur t + h.
"""
import numpy as np
import pandas as pd

COMMUNE, ANNEE = "Code Insee 2025 Commune", "Exercice"

# Agrégats OFGL utilisés (présents toutes les années 2012-2025).
RRF = "Recettes de fonctionnement"
DRF = "Dépenses de fonctionnement"
EB = "Epargne brute"
DETTE = "Encours de dette"

SEUIL_DESENDETTEMENT = 12  # ans : art. 29 de la loi n° 2018-32 (LPFP 2018-2022)


def _part(num, den):
    """Division protégée : NaN si le dénominateur est nul ou négatif."""
    return num / den.where(den > 0)


def calculer_ratios(panel):
    """Ratios regroupés par mécanisme économique (jamais de montants bruts)."""
    p = panel
    r = pd.DataFrame({COMMUNE: p[COMMUNE], ANNEE: p[ANNEE]})
    # Marge de fonctionnement
    r["taux_epargne_brute"] = _part(p[EB], p[RRF])
    r["taux_epargne_nette"] = _part(p["Epargne nette"], p[RRF])
    r["taux_epargne_gestion"] = _part(p["Epargne de gestion"], p[RRF])
    # Poids de la dette
    r["dette_sur_recettes"] = _part(p[DETTE], p[RRF])
    r["capacite_desendettement"] = _part(p[DETTE], p[EB])  # NaN si épargne brute <= 0
    r["annuite_sur_recettes"] = _part(p["Annuité de la dette"], p[RRF])
    r["charges_financieres_sur_recettes"] = _part(p["Charges financières"], p[RRF])
    # Rigidité des dépenses
    r["part_frais_personnel"] = _part(p["Frais de personnel"], p[DRF])
    # Dépendance à l'État et ressources fiscales
    r["part_dgf"] = _part(p["Dotation globale de fonctionnement"], p[RRF])
    r["part_concours_etat"] = _part(p["Concours de l'Etat"], p[RRF])
    r["part_impots_locaux"] = _part(p["Impôts locaux"], p[RRF])
    # Investissement et trésorerie
    r["equipement_sur_recettes"] = _part(p["Dépenses d'équipement"], p[RRF])
    r["fonds_roulement_jours"] = 365 * _part(p["Fonds de roulement"], p[DRF])
    # Taille et dette par habitant
    r["log_population"] = np.log1p(p["population"])
    r["dette_par_habitant"] = _part(p[DETTE], p["population"])
    # Cible au même exercice
    r["en_difficulte"] = en_difficulte(p[EB], p[DETTE])
    return r


def en_difficulte(epargne_brute, dette, seuil=SEUIL_DESENDETTEMENT):
    """Épargne brute négative, ou capacité de désendettement > seuil.

    Écrit sans division : dette > seuil x épargne brute. Une épargne nulle
    avec de la dette compte comme une capacité de désendettement infinie.
    """
    eb, d = epargne_brute, dette.fillna(0)
    resultat = ((eb < 0) | ((eb == 0) & (d > 0)) | ((eb > 0) & (d > seuil * eb))).astype(float)
    # Épargne brute inconnue (année incomplète) : état inconnu, et non « sain ».
    return resultat.where(eb.notna())


CONTEXTE_OUI_NON = ["Commune rurale", "Commune de montagne", "Commune touristique",
                    "Présence QPV", "Outre-mer"]
CONTEXTE_NUM = ["Strate population 2025", "Tranche revenu par habitant",
                "nb_communes_avant_fusion"]
DYNAMIQUES = ["taux_epargne_brute", "dette_sur_recettes", "part_frais_personnel",
              "part_dgf", "equipement_sur_recettes"]


def construire_table(panel, horizons=(1, 3), seuil=SEUIL_DESENDETTEMENT, cible="annuelle"):
    """Une ligne par (commune, origine t) : variables connues en t, cibles en t + h.

    Les décalages se font par jointure sur l'année (et non par position),
    ce qui reste correct quand une année manque pour une commune.

    cible = "annuelle" : en difficulté en t + h.
    cible = "durable"  : en difficulté en t + h ET en t + h + 1 (deux années de suite),
    ce qui retire le bruit des franchissements de seuil ponctuels. Elle n'est connue
    qu'en t + h + 1 : la colonne fin_cible_{h}an le dit au découpage temporel.
    """
    ratios = calculer_ratios(panel)
    if seuil != SEUIL_DESENDETTEMENT:
        ratios["en_difficulte"] = en_difficulte(panel[EB], panel[DETTE], seuil)
    table = ratios.copy()

    # Contexte (caractéristiques 2025, stables dans le temps)
    ctx = panel[[COMMUNE, ANNEE] + CONTEXTE_OUI_NON + CONTEXTE_NUM].copy()
    for c in CONTEXTE_OUI_NON:
        ctx[c] = (ctx[c] == "Oui").astype(int)
    for c in CONTEXTE_NUM:  # robustesse : valeurs vides ou textuelles -> NaN
        ctx[c] = pd.to_numeric(ctx[c], errors="coerce")
    table = table.merge(ctx, on=[COMMUNE, ANNEE], how="left")

    # Dynamiques passées : variation entre t - k et t (k = 1 et 3)
    for k in (1, 3):
        passe = ratios[[COMMUNE, ANNEE, "en_difficulte"] + DYNAMIQUES].copy()
        passe[ANNEE] = passe[ANNEE] + k  # la valeur de t - k est rattachée à t
        passe = passe.rename(columns={c: f"{c}_t-{k}" for c in passe.columns
                                      if c not in (COMMUNE, ANNEE)})
        table = table.merge(passe, on=[COMMUNE, ANNEE], how="left")
        for c in DYNAMIQUES:
            table[f"var_{c}_{k}an"] = table[c] - table[f"{c}_t-{k}"]
            table = table.drop(columns=f"{c}_t-{k}")

    # Cibles : état en t + h, et « nouvelle entrée » (saine en t, en difficulté en t + h)
    decalages = (0, 1) if cible == "durable" else (0,)
    for h in horizons:
        etats = []
        for d in decalages:
            futur = ratios[[COMMUNE, ANNEE, "en_difficulte"]].copy()
            futur[ANNEE] = futur[ANNEE] - (h + d)  # la valeur de t + h + d est rattachée à t
            futur = futur.rename(columns={"en_difficulte": f"_etat_{d}"})
            table = table.merge(futur, on=[COMMUNE, ANNEE], how="left")
            etats.append(f"_etat_{d}")
        # Produit des états : 1 seulement si en difficulté à chaque année ; NaN si une année est inconnue
        table[f"cible_{h}an"] = table[etats].prod(axis=1, min_count=len(etats))
        table = table.drop(columns=etats)
        table[f"fin_cible_{h}an"] = table[ANNEE] + h + decalages[-1]
        table[f"nouvelle_entree_{h}an"] = np.where(
            table[f"cible_{h}an"].isna(), np.nan,
            ((table["en_difficulte"] == 0) & (table[f"cible_{h}an"] == 1)).astype(float))
    return table


def colonnes_variables(table):
    """Colonnes utilisables comme variables explicatives (ni clés, ni cibles)."""
    exclues = {COMMUNE, ANNEE}
    return [c for c in table.columns if c not in exclues
            and not c.startswith(("cible_", "nouvelle_entree_", "fin_cible_"))]
