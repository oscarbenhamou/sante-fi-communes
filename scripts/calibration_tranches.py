"""Calibration par tranches de risque centrées sur 1 chance sur 10, 2 sur 10, ... (5-15 %, 15-25 %, ...).

Chaque tranche correspond à une phrase de la fiche commune (« environ k sur 10 ») : on compare directement
cette promesse à ce qui s'est réellement passé.

Pour chaque tranche : nombre de prévisions, risque moyen annoncé, part réellement en difficulté et
intervalle de confiance à 95 % (Wilson), qui s'élargit quand une tranche contient peu de cas.
Usage : uv run python scripts/calibration_tranches.py  ->  reports/calibration_tranches.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - demi, centre + demi


def main():
    s = pd.read_parquet(RACINE / "data/interim/scores_backtest.parquet")
    s = s[(s["modèle"] == "LightGBM") & s["y"].notna()]
    lignes = []
    for h, d in s.groupby("h"):
        d = d.assign(centre=np.clip(np.floor(d["score"] * 10 + 0.5), 0, 10).astype(int))
        # Tranches extrêmes trop petites (moins de 50 cas) : regroupées avec la précédente
        effectifs = d["centre"].value_counts().sort_index()
        dernier_solide = max(c for c, n in effectifs.items() if n >= 50)
        d["centre"] = d["centre"].clip(upper=dernier_solide)
        for c, g in d.groupby("centre"):
            n, k = len(g), int(g["y"].sum())
            bas, haut = wilson(k, n)
            b0, b1 = max(c * 10 - 5, 0), (100 if c == dernier_solide else min(c * 10 + 5, 100))
            clair = "moins de 1 sur 10" if c == 0 else f"environ {c} sur 10"
            lignes.append({"horizon": h, "centre": c / 10, "annonce_en_clair": clair,
                           "tranche": f"{b0} à {b1} %", "borne_basse": b0 / 100, "borne_haute": b1 / 100,
                           "n": n, "risque_annonce": g["score"].mean(), "observe": k / n,
                           "IC95_bas": bas, "IC95_haut": haut})
    res = pd.DataFrame(lignes)
    res.to_csv(RACINE / "reports/calibration_tranches.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
