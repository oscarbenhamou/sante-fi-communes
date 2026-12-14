"""Chargement et mise en forme des comptes des communes publiés par l'OFGL.

Fonctionne sur les deux formats de livraison :
- archives annuelles 2012-2017 (.zip) : décimales à virgule, agrégats mal encodés ;
- export 2018-2025 (.csv.gz) : décimales à point, BOM en début de fichier.
"""
import pandas as pd

COLONNES = [
    "Exercice", "Code Insee 2025 Commune", "Nom 2025 Commune",
    "Code Insee Collectivité", "Code Insee 2025 Département",
    "Code Insee 2025 Région", "Outre-mer", "Type de budget", "Nomenclature",
    "Agrégat", "Montant", "Population totale", "Strate population 2025",
    "Commune rurale", "Commune de montagne", "Commune touristique",
    "Tranche revenu par habitant", "Présence QPV",
]
CLES = ["Code Insee 2025 Commune", "Exercice"]
INFOS_COMMUNE = [
    "Nom 2025 Commune", "Code Insee 2025 Département", "Code Insee 2025 Région",
    "Outre-mer", "Nomenclature", "Strate population 2025", "Commune rurale",
    "Commune de montagne", "Commune touristique",
    "Tranche revenu par habitant", "Présence QPV",
]


def corriger_encodage(texte):
    """Répare un texte UTF-8 relu à tort en latin-1 ('DÃ©pÃ´ts' -> 'Dépôts').

    Un texte déjà correct est renvoyé tel quel.
    """
    try:
        return texte.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return texte


def lire_fichier(chemin, taille_bloc=1_000_000):
    """Lit un fichier OFGL (.zip, .csv ou .csv.gz) par blocs et garde le budget principal."""
    morceaux = []
    for bloc in pd.read_csv(
        chemin, sep=";", encoding="utf-8-sig", usecols=COLONNES,
        chunksize=taille_bloc,
        dtype={"Code Insee 2025 Commune": str, "Code Insee Collectivité": str,
               "Code Insee 2025 Département": str, "Montant": str,
               "Tranche revenu par habitant": str, "Strate population 2025": str},
    ):
        morceaux.append(bloc[bloc["Type de budget"] == "Budget principal"])
    long = pd.concat(morceaux, ignore_index=True)
    # Décimales à virgule (archives) ou à point (export récent) : on unifie.
    long["Montant"] = pd.to_numeric(long["Montant"].str.replace(",", ".", regex=False))
    corrections = {a: corriger_encodage(a) for a in long["Agrégat"].unique()}
    long["Agrégat"] = long["Agrégat"].map(corrections)
    # Codes de strate et de tranche : parfois vides dans l'export récent.
    for c in ("Tranche revenu par habitant", "Strate population 2025"):
        long[c] = pd.to_numeric(long[c], errors="coerce")
    return long


def construire_panel(long):
    """Une ligne par (commune 2025, exercice) et une colonne par agrégat.

    Les communes fusionnées depuis sont additionnées sur le périmètre 2025.
    """
    montants = long.pivot_table(index=CLES, columns="Agrégat",
                                values="Montant", aggfunc="sum")
    une_ligne_par_ancienne_commune = long.drop_duplicates(CLES + ["Code Insee Collectivité"])
    population = (une_ligne_par_ancienne_commune
                  .groupby(CLES)["Population totale"].sum().rename("population"))
    nb_fusionnees = (long.groupby(CLES)["Code Insee Collectivité"]
                     .nunique().rename("nb_communes_avant_fusion"))
    infos = long.drop_duplicates(CLES).set_index(CLES)[INFOS_COMMUNE]
    panel = montants.join([population, nb_fusionnees, infos]).reset_index()
    panel.columns.name = None
    return panel
