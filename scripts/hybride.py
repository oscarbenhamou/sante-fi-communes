"""Modèle hybride : les prévisions de TimesFM deviennent des variables de LightGBM.

Idée : TimesFM prévoit bien les niveaux (épargne brute) mais ne compare pas les communes
entre elles ; LightGBM fait l'inverse. On donne à LightGBM, pour chaque commune et chaque
année t, ce que TimesFM prévoit pour t + 1 à partir des seules années <= t (aucune fuite).

Pour tenir sur un ordinateur portable, le test porte sur un sous-ensemble fixe de communes
(--n, 3 000 par défaut) : les deux versions de LightGBM (avec et sans TimesFM) sont
entraînées et testées sur exactement les mêmes communes, aux mêmes dates.

Usage : uv run python scripts/hybride.py [--n 3000] [--modele timesfm-2.5]
Sorties : reports/hybride_par_date.csv, reports/hybride_synthese.csv
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sante_fi_communes.evaluation import decouper, mesurer
from sante_fi_communes.features import ANNEE, COMMUNE, RRF, construire_table

RACINE = Path(__file__).resolve().parents[1]
CACHE = RACINE / "data/interim/fondation"
ORIGINES_FONDATION = range(2014, 2025)   # au moins 3 années d'historique
ORIGINES_TEST = [2019, 2020, 2021, 2022, 2023, 2024]
H = 1


def communes_retenues(panel, n):
    toutes = pd.Series(sorted(panel[COMMUNE].unique()))
    return toutes.sample(n=min(n, len(toutes)), random_state=42).tolist()


def fichier(modele, n):
    return CACHE / f"hybride_{modele}_n{n}.parquet"


def phase_prevision(a):
    """Processus séparé (PyTorch seul) : prévisions à t + 1 pour chaque année t."""
    from sante_fi_communes.fondation import risque_fondation
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    communes = communes_retenues(panel, a.n)
    morceaux = []
    for t in ORIGINES_FONDATION:
        print(f"  prévisions {a.modele} à partir de {t}...", flush=True)
        morceaux.append(risque_fondation(a.modele, panel, communes, t, H))
    pd.concat(morceaux, ignore_index=True).to_parquet(fichier(a.modele, a.n), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--modele", default="timesfm-2.5")
    p.add_argument("--phase", default="tout")
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.phase == "prevision":
        phase_prevision(a)
        return

    from sante_fi_communes.evaluation import entrainer_lgbm   # LightGBM seulement dans ce processus
    if not fichier(a.modele, a.n).exists():
        subprocess.run([sys.executable, __file__, "--phase", "prevision", "--modele", a.modele, "--n", str(a.n)],
                       check=True)
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    communes = communes_retenues(panel, a.n)
    table = construire_table(panel)
    table = table[table[COMMUNE].isin(communes)]

    # Variables issues du modèle de fondation, ramenées aux recettes pour être comparables entre communes
    prev = pd.read_parquet(fichier(a.modele, a.n))
    rrf = panel[[COMMUNE, ANNEE, RRF]]
    prev = prev.merge(rrf, on=[COMMUNE, ANNEE], how="left")
    den = prev[RRF].where(prev[RRF] > 0)
    nouvelles = pd.DataFrame({COMMUNE: prev[COMMUNE], ANNEE: prev[ANNEE],
                              "fondation_risque": prev["risque"],
                              "fondation_taux_eb_prevu": prev["eb_prevue"] / den,
                              "fondation_variation_eb": (prev["eb_prevue"] - prev["eb_derniere"]) / den,
                              "fondation_dette_prevue_sur_recettes": prev["dette_prevue"] / den})
    hybride = table.merge(nouvelles, on=[COMMUNE, ANNEE], how="left")

    lignes = []
    for t in ORIGINES_TEST:
        y_connu = table.loc[table[ANNEE] == t, f"cible_{H}an"].notna().sum()
        if y_connu == 0:
            continue
        for nom, tab in [("LightGBM", table), (f"LightGBM + {a.modele}", hybride)]:
            train, test = decouper(tab, t, H)
            modele, X = entrainer_lgbm(train, H)
            s = modele.predict_proba(test[X])[:, 1]
            lignes.append({"origine": t, "méthode": nom, **mesurer(test[f"cible_{H}an"], s)})
        print(f"{t} -> {t + 1} : " + " | ".join(f"{l['méthode']} {l['AUC-PR']:.3f}" for l in lignes[-2:]))

    res = pd.DataFrame(lignes)
    res.to_csv(RACINE / "reports/hybride_par_date.csv", index=False)
    piv = res.pivot(index="origine", columns="méthode", values="AUC-PR")
    ecart = piv[f"LightGBM + {a.modele}"] - piv["LightGBM"]
    synth = res.groupby("méthode")[["AUC-PR", "P@100", "Brier"]].mean().reset_index()
    synth["dates_ou_hybride_gagne"] = int((ecart > 0).sum())
    synth["écart_AUC_PR_moyen"] = ecart.mean()
    synth.to_csv(RACINE / "reports/hybride_synthese.csv", index=False)
    print("\n" + synth.round(4).to_string(index=False))
    print(f"\nÉcart d'AUC-PR (hybride - LightGBM) par date : {ecart.round(3).to_dict()}")


if __name__ == "__main__":
    main()
