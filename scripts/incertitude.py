"""Intervalles de confiance, calibration et niveaux d'alerte, à partir du backtesting.

Usage (depuis la racine du projet, après scripts/evaluer.py) :
    uv run python scripts/incertitude.py            # 500 tirages bootstrap
    uv run python scripts/incertitude.py --B 200    # plus rapide

Sorties dans reports/ : bootstrap_ic.csv, calibration.csv, calibration_courbes.csv,
niveaux_alerte.csv ; et data/interim/scores_recalibres.parquet.
"""
import argparse
from pathlib import Path

import pandas as pd

from sante_fi_communes.incertitude import (SEUILS_NIVEAUX, bilan_calibration, bilan_niveaux,
                                           bootstrap_apparie, recalibrer_temporel)

RACINE = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 250)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--B", type=int, default=500)
    args = a.parse_args()

    scores = pd.read_parquet(RACINE / "data/interim/scores_backtest.parquet")

    print(f"1. Bootstrap apparié ({args.B} tirages)…")
    ic = bootstrap_apparie(scores, B=args.B)
    ic.to_csv(RACINE / "reports/bootstrap_ic.csv", index=False)
    vue = ic[ic["métrique"] == "AUC-PR"][["horizon", "population", "modèle", "valeur", "IC95_bas",
                                          "IC95_haut", "écart_LightGBM", "écart_IC95_bas",
                                          "écart_IC95_haut", "écart_significatif"]]
    print(vue.round(3).to_string(index=False))

    print("\n2. Recalibrage isotonique en validation temporelle…")
    recal = recalibrer_temporel(scores)
    recal.to_parquet(RACINE / "data/interim/scores_recalibres.parquet", index=False)
    bilan, courbes = bilan_calibration(recal)
    bilan.to_csv(RACINE / "reports/calibration.csv", index=False)
    courbes.to_csv(RACINE / "reports/calibration_courbes.csv", index=False)
    print(bilan.round(4).to_string(index=False))

    print(f"\n3. Niveaux d'alerte (probabilité recalibrée ; seuils {SEUILS_NIVEAUX})…")
    niv = bilan_niveaux(recal)
    niv.to_csv(RACINE / "reports/niveaux_alerte.csv", index=False)
    synthese = (niv.groupby(["h", "niveau"])
                .apply(lambda d: pd.Series({
                    "communes_par_an": d["communes"].mean(),
                    "précision_moyenne": (d["communes"] * d["part_en_difficulte"]).sum() / d["communes"].sum(),
                    "précision_min_annuelle": d["part_en_difficulte"].min()}), include_groups=False))
    print(synthese.round(3).to_string())


if __name__ == "__main__":
    main()
