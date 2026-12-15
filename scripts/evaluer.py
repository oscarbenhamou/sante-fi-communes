"""Évalue les modèles en validation temporelle glissante (backtesting).

Usage (depuis la racine du projet) :
    uv run python scripts/evaluer.py                  # cible annuelle
    uv run python scripts/evaluer.py --cible durable  # en difficulté deux années de suite

Pour chaque horizon h (1 et 3 ans) et chaque origine de test T possible,
on entraîne sur les origines t telles que t + h <= T, puis on prédit
l'état des communes en T + h. Résultats : reports/resultats_backtest[_durable].csv
"""
import sys
from pathlib import Path

import pandas as pd

from sante_fi_communes.evaluation import evaluer
from sante_fi_communes.features import ANNEE, construire_table

RACINE = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 250)


def main():
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    cible = "durable" if "durable" in sys.argv else "annuelle"
    table = construire_table(panel, cible=cible)
    print(f"Cible : {cible}")
    premiere, derniere = int(table[ANNEE].min()), int(table[ANNEE].max())

    resultats, scores = [], []
    for h in (1, 3):
        # Il faut au moins deux années d'origines d'entraînement avant T.
        for origine in range(premiere + h + 1, derniere - h + 1):
            if table.loc[table[ANNEE] == origine, f"cible_{h}an"].notna().sum() == 0:
                continue  # cible pas encore connue pour cette origine
            res = evaluer(table, origine, h, scores)
            resultats.append(res)
            lgbm = res[(res["modèle"] == "LightGBM") & (res["population"] == "toutes les communes")]
            print(f"h={h} origine {origine} -> {origine + h} : AUC-PR LightGBM {lgbm['AUC-PR'].iloc[0]:.3f}")

    tout = pd.concat(resultats, ignore_index=True)
    (RACINE / "reports").mkdir(exist_ok=True)
    suffixe = "" if cible == "annuelle" else "_durable"
    tout.to_csv(RACINE / f"reports/resultats_backtest{suffixe}.csv", index=False)
    # Prédictions hors échantillon commune par commune : bootstrap, calibration, niveaux d'alerte
    pd.concat(scores, ignore_index=True).to_parquet(
        RACINE / f"data/interim/scores_backtest{suffixe}.parquet", index=False)

    colonnes = ["taux_de_base", "AUC-PR", "Brier", "P@100", "P@500", "P@1000"]
    synthese = (tout.groupby(["horizon", "population", "modèle"], sort=False)[colonnes]
                .mean().round(3))
    print("\nMoyenne sur toutes les origines de test :\n")
    print(synthese.to_string())


if __name__ == "__main__":
    main()
