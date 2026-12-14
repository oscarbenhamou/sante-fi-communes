"""Construit le panel commune x exercice à partir des fichiers bruts de l'OFGL.

Usage (depuis la racine du projet) :
    uv run python scripts/construire_panel.py            # archives 2012-2017
    uv run python scripts/construire_panel.py --recent   # + export 2018-2025 (une fois téléchargé)

Chaque fichier brut produit un panel intermédiaire dans data/interim/ ;
un fichier déjà traité n'est pas retraité. Le panel complet est écrit
dans data/processed/panel.parquet.
"""
import sys
import time
from pathlib import Path

import pandas as pd

from sante_fi_communes.data import construire_panel, lire_fichier

RACINE = Path(__file__).resolve().parents[1]
BRUT, INTERIM, FINAL = RACINE / "data/raw", RACINE / "data/interim", RACINE / "data/processed"


def main():
    sources = [BRUT / f"ofgl_base_communes_{a}_pj.zip" for a in range(2012, 2018)]
    if "--recent" in sys.argv:
        sources.append(BRUT / "ofgl-base-communes.csv.gz")
    INTERIM.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)

    panels = []
    for source in sources:
        cible = INTERIM / (source.name.split(".")[0] + ".parquet")
        if cible.exists():
            print(f"{source.name} : déjà traité")
        else:
            debut = time.time()
            panel = construire_panel(lire_fichier(source))
            panel.to_parquet(cible, index=False)
            print(f"{source.name} : {panel.shape[0]} lignes, {panel.shape[1]} colonnes "
                  f"({time.time() - debut:.0f} s)")
        panels.append(pd.read_parquet(cible))

    complet = pd.concat(panels, ignore_index=True)
    complet.to_parquet(FINAL / "panel.parquet", index=False)
    print("\nPanel complet :", complet.shape)
    print(complet.groupby("Exercice").size().to_string())


if __name__ == "__main__":
    main()
