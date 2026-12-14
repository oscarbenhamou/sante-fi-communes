"""Construit le panel commune x exercice à partir des fichiers bruts de l'OFGL.

Usage (depuis la racine du projet) :
    uv run python scripts/construire_panel.py            # archives 2012-2017
    uv run python scripts/construire_panel.py --recent   # + export 2018-2025

L'export 2018-2025 téléchargé le 14/12/2026 est tronqué sur 2018 : si le fichier
data/raw/ofgl-base-communes-2018.csv.gz (export filtré sur 2018) est présent,
il remplace l'année 2018 de l'export complet.

Chaque fichier brut produit un panel intermédiaire dans data/interim/ ;
un fichier déjà traité n'est pas retraité. Le panel complet est écrit
dans data/processed/panel.parquet, après un contrôle de complétude par année.
"""
import sys
import time
from pathlib import Path

import pandas as pd

from sante_fi_communes.data import construire_panel, lire_fichier

RACINE = Path(__file__).resolve().parents[1]
BRUT, INTERIM, FINAL = RACINE / "data/raw", RACINE / "data/interim", RACINE / "data/processed"
EXPORT_2018 = BRUT / "ofgl-base-communes-2018.csv.gz"


def panel_de(source):
    cible = INTERIM / (source.name.split(".")[0] + ".parquet")
    if cible.exists():
        print(f"{source.name} : déjà traité")
    else:
        debut = time.time()
        panel = construire_panel(lire_fichier(source))
        panel.to_parquet(cible, index=False)
        print(f"{source.name} : {panel.shape[0]} lignes, {panel.shape[1]} colonnes "
              f"({time.time() - debut:.0f} s)")
    return pd.read_parquet(cible)


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)

    panels = [panel_de(BRUT / f"ofgl_base_communes_{a}_pj.zip") for a in range(2012, 2018)]
    if "--recent" in sys.argv:
        recent = panel_de(BRUT / "ofgl-base-communes.csv.gz")
        if EXPORT_2018.exists():
            recent = recent[recent["Exercice"] != 2018]
            panels.append(panel_de(EXPORT_2018))
        panels.append(recent)

    complet = pd.concat(panels, ignore_index=True).sort_values(["Exercice", "Code Insee 2025 Commune"])
    complet.to_parquet(FINAL / "panel.parquet", index=False)

    # Contrôle de complétude : part des communes avec une épargne brute renseignée.
    controle = complet.groupby("Exercice").agg(
        communes=("Code Insee 2025 Commune", "size"),
        epargne_brute_renseignee=("Epargne brute", lambda s: s.notna().mean()),
    )
    print("\nPanel complet :", complet.shape)
    print(controle.round(3).to_string())
    incompletes = controle.index[controle["epargne_brute_renseignee"] < 0.95].tolist()
    if incompletes:
        print(f"\nATTENTION : années incomplètes {incompletes} (traitées comme manquantes).")


if __name__ == "__main__":
    main()
