"""Modèles de fondation (TimesFM 2.5, Chronos-2) contre LightGBM, sur plusieurs dates de prévision.

Répond à la critique « une seule date ne suffit pas » : même protocole que le backtest
(rien du futur), même échantillon de communes pour toutes les méthodes à une date donnée.

Usage (depuis la racine du projet) :
    uv run python scripts/comparer_fondation.py                       # 1 000 communes, 4 dates, 1 et 3 ans, 2 modèles
    uv run python scripts/comparer_fondation.py --n 300 --modeles timesfm-2.5   # test rapide
Sorties : reports/fondation_par_date.csv et reports/fondation_synthese.csv
Les prévisions sont mises en cache dans data/interim/fondation/ : une relance ne refait que ce qui manque.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sante_fi_communes.evaluation import decouper, mesurer, persistance
from sante_fi_communes.features import ANNEE, COMMUNE, EB, construire_table

RACINE = Path(__file__).resolve().parents[1]
CACHE = RACINE / "data/interim/fondation"
ORIGINES = {1: [2018, 2020, 2022, 2024], 3: [2016, 2018, 2020, 2022]}


def echantillon(table, origine, h, n):
    _, test = decouper(table, origine, h)
    test = test[test["en_difficulte"].notna()]
    return test.sample(n=min(n, len(test)), random_state=42).reset_index(drop=True)


def fichier(modele, origine, h, n):
    return CACHE / f"{modele}_o{origine}_h{h}_n{n}.parquet"


def phase_prevision(a):
    """Processus séparé (PyTorch seul) : prévisions d'un modèle pour une date et un horizon."""
    from sante_fi_communes.fondation import risque_fondation
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    table = construire_table(panel)
    ech = echantillon(table, a.origine, a.h, a.n)
    res = risque_fondation(a.modele, panel, ech[COMMUNE].tolist(), a.origine, a.h)
    res.to_parquet(fichier(a.modele, a.origine, a.h, a.n), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--modeles", nargs="+", default=["timesfm-2.5", "chronos-2", "naif"])
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 3])
    p.add_argument("--phase", default="tout")
    p.add_argument("--modele"); p.add_argument("--origine", type=int); p.add_argument("--h", type=int)
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.phase == "prevision":
        phase_prevision(a)
        return

    from sante_fi_communes.evaluation import entrainer_lgbm   # LightGBM seulement dans ce processus
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    table = construire_table(panel)
    lignes = []
    for h in a.horizons:
        for origine in ORIGINES[h]:
            if table.loc[table[ANNEE] == origine, f"cible_{h}an"].notna().sum() == 0:
                print(f"  {origine} -> {origine + h} : cible inconnue, date ignorée")
                continue
            ech = echantillon(table, origine, h, a.n)
            train, _ = decouper(table, origine, h)
            y = ech[f"cible_{h}an"].to_numpy()
            lgbm, X = entrainer_lgbm(train, h)
            scores = {"LightGBM": lgbm.predict_proba(ech[X])[:, 1],
                      "Situation actuelle": persistance(train, ech, h)}
            vrai_eb = panel[panel[ANNEE] == origine + h].set_index(COMMUNE)[EB].reindex(ech[COMMUNE]).to_numpy()
            erreurs = {}
            for m in a.modeles:
                f = fichier(m, origine, h, a.n)
                if not f.exists():
                    print(f"  {m}, {origine} -> {origine + h} : prévisions en cours...")
                    subprocess.run([sys.executable, __file__, "--phase", "prevision", "--modele", m,
                                    "--origine", str(origine), "--h", str(h), "--n", str(a.n)], check=True)
                prev = pd.read_parquet(f).set_index(COMMUNE).reindex(ech[COMMUNE])
                scores[m] = prev["risque"].to_numpy()
                ok = ~np.isnan(vrai_eb)
                erreurs[m] = np.mean(np.abs(vrai_eb[ok] - prev["eb_prevue"].to_numpy()[ok]))
                erreurs["dernière valeur"] = np.mean(np.abs(vrai_eb[ok] - prev["eb_derniere"].to_numpy()[ok]))
            for nom, s in scores.items():
                lignes.append({"horizon": h, "origine": origine, "méthode": nom, **mesurer(y, s),
                               "MAE_epargne_brute": erreurs.get(nom, np.nan)})
            if erreurs:
                lignes.append({"horizon": h, "origine": origine, "méthode": "dernière valeur (niveaux)",
                               "MAE_epargne_brute": erreurs["dernière valeur"]})
            print(f"h={h} {origine} -> {origine + h} : " + ", ".join(
                f"{k} {mesurer(y, v)['AUC-PR']:.3f}" for k, v in scores.items()))

    res = pd.DataFrame(lignes)
    res.to_csv(RACINE / "reports/fondation_par_date.csv", index=False)
    synth = (res.groupby(["horizon", "méthode"])
             .agg(dates=("origine", "nunique"), AUC_PR=("AUC-PR", "mean"), AUC_PR_min=("AUC-PR", "min"),
                  AUC_PR_max=("AUC-PR", "max"), P100=("P@100", "mean"), MAE_EB=("MAE_epargne_brute", "mean"),
                  taux_de_base=("taux_de_base", "mean"))
             .reset_index().sort_values(["horizon", "AUC_PR"], ascending=[True, False]))
    # Combien de dates LightGBM gagne-t-il contre chaque modèle de fondation ?
    piv = res.pivot_table(index=["horizon", "origine"], columns="méthode", values="AUC-PR")
    for m in a.modeles:
        if m in piv:
            synth.loc[synth["méthode"] == m, "dates_ou_LightGBM_gagne"] = [
                int((piv.xs(h)["LightGBM"] > piv.xs(h)[m]).sum()) for h in synth.loc[synth["méthode"] == m, "horizon"]]
    synth.to_csv(RACINE / "reports/fondation_synthese.csv", index=False)
    print("\n" + synth.round(3).to_string(index=False))
    print("\nRésultats : reports/fondation_par_date.csv, reports/fondation_synthese.csv")


if __name__ == "__main__":
    main()
