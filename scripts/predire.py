"""Produit les prédictions de l'année à venir, le top 100 et les explications SHAP.

Usage (depuis la racine du projet) :
    uv run python scripts/predire.py

Sorties :
    data/processed/predictions.parquet   toutes les communes, horizons 1 et 3 ans
    reports/top100_h1.csv, top100_h3.csv les 100 communes les plus à risque, avec leurs facteurs
    reports/importance_shap_h1.csv, _h3   importance globale des variables
    data/processed/shap.parquet          contributions SHAP par commune (pour l'application)
"""
from pathlib import Path

import pandas as pd

from sante_fi_communes.features import COMMUNE, construire_table
from sante_fi_communes.prediction import predire

RACINE = Path(__file__).resolve().parents[1]


def main():
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    table = construire_table(panel)
    noms = panel.sort_values("Exercice").drop_duplicates(COMMUNE, keep="last").set_index(COMMUNE)[
        ["Nom 2025 Commune", "Code Insee 2025 Département", "population"]]

    toutes, shaps = [], []
    (RACINE / "reports").mkdir(exist_ok=True)
    for h in (1, 3):
        res, importance, fin, sv = predire(table, h)
        shaps.append(sv)
        res = res.join(noms, on=COMMUNE)
        toutes.append(res)
        colonnes = ["rang", COMMUNE, "Nom 2025 Commune", "Code Insee 2025 Département",
                    "population", "en_difficulte", "proba_difficulte", "facteurs_principaux"]
        res.head(100)[colonnes].to_csv(RACINE / f"reports/top100_h{h}.csv", index=False)
        importance.to_csv(RACINE / f"reports/importance_shap_h{h}.csv", index=False)
        annee = int(res["annee_prevue"].iloc[0])
        print(f"\nHorizon {h} an(s) : prévision pour {annee} (modèle entraîné sur les origines <= {fin})")
        print("Variables les plus influentes :")
        print(importance.head(8)[["libelle", "importance_shap"]].round(3).to_string(index=False))
        print("\nTop 10 :")
        print(res.head(10)[["rang", "Nom 2025 Commune", "Code Insee 2025 Département",
                            "proba_difficulte"]].round(3).to_string(index=False))

    pd.concat(toutes, ignore_index=True).to_parquet(
        RACINE / "data/processed/predictions.parquet", index=False)
    pd.concat(shaps, ignore_index=True).to_parquet(RACINE / "data/processed/shap.parquet", index=False)
    print("\nÉcrit : data/processed/predictions.parquet, reports/top100_h*.csv, reports/importance_shap_h*.csv")


if __name__ == "__main__":
    main()
