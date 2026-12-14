"""Évalue les modèles en validation temporelle glissante (backtesting).

Usage (depuis la racine du projet) :
    uv run python scripts/evaluer.py

Pour chaque horizon h (1 et 3 ans) et chaque origine de test T possible,
on entraîne sur les origines t telles que t + h <= T, puis on prédit
l'état des communes en T + h. Résultats : reports/resultats_backtest.csv
"""
from pathlib import Path

import pandas as pd

from sante_fi_communes.evaluation import evaluer
from sante_fi_communes.features import ANNEE, construire_table

RACINE = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 250)


def main():
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    table = construire_table(panel)
    premiere, derniere = int(table[ANNEE].min()), int(table[ANNEE].max())

    resultats = []
    for h in (1, 3):
        # Il faut au moins deux années d'origines d'entraînement avant T.
        for origine in range(premiere + h + 1, derniere - h + 1):
            res = evaluer(table, origine, h)
            resultats.append(res)
            lgbm = res[(res["modèle"] == "LightGBM") & (res["population"] == "toutes les communes")]
            print(f"h={h} origine {origine} -> {origine + h} : AUC-PR LightGBM {lgbm['AUC-PR'].iloc[0]:.3f}")

    tout = pd.concat(resultats, ignore_index=True)
    (RACINE / "reports").mkdir(exist_ok=True)
    tout.to_csv(RACINE / "reports/resultats_backtest.csv", index=False)

    colonnes = ["AUC-PR", "Brier", "P@100", "P@500", "P@1000"]
    synthese = (tout.groupby(["horizon", "population", "modèle"], sort=False)[colonnes]
                .mean().round(3))
    print("\nMoyenne sur toutes les origines de test :\n")
    print(synthese.to_string())


if __name__ == "__main__":
    main()
