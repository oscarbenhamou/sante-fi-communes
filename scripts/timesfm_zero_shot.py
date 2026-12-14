"""Compare TimesFM (zero-shot, commune par commune) à LightGBM (entraîné sur toutes les communes).

Usage (depuis la racine du projet) :
    uv run python scripts/timesfm_zero_shot.py                 # TimesFM 2.5, 1 000 communes, 2023 -> 2024
    uv run python scripts/timesfm_zero_shot.py --n 200         # test rapide
    uv run python scripts/timesfm_zero_shot.py --modele 3      # TimesFM 3 (licence non commerciale)
    uv run python scripts/timesfm_zero_shot.py --origine 2022 --h 3

Principe. TimesFM prévoit deux séries par commune, l'épargne brute (EB) et l'encours
de dette, à partir des seules années <= origine. La définition de la difficulté
(EB < 0, ou dette > 12 x EB) équivaut à : EB < dette / 12. La probabilité de difficulté
est donc lue sur la distribution prévue de l'EB (quantiles 10 % à 90 %), au seuil
dette prévue / 12. LightGBM et la persistance sont évalués sur le même échantillon.

Sur macOS, PyTorch et LightGBM ne peuvent pas cohabiter dans le même processus
(conflit entre leurs bibliothèques OpenMP, plantage « Segmentation fault ») :
le script se relance lui-même avec --phase timesfm pour les prévisions TimesFM,
qui sont écrites dans un fichier, puis fait LightGBM dans le processus principal.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sante_fi_communes.evaluation import decouper, entrainer_lgbm, mesurer, persistance
from sante_fi_communes.features import ANNEE, COMMUNE, DETTE, EB, SEUIL_DESENDETTEMENT, construire_table

RACINE = Path(__file__).resolve().parents[1]
NIVEAUX = np.linspace(0.1, 0.9, 9)


def series(panel, communes, origine, colonne):
    """Série annuelle 2012..origine par commune ; une année manquante est interpolée."""
    large = (panel[panel[ANNEE] <= origine]
             .pivot(index=COMMUNE, columns=ANNEE, values=colonne)
             .reindex(communes))
    large = large.interpolate(axis=1, limit_direction="both")
    return [ligne.to_numpy(dtype=float) for _, ligne in large.iterrows()]


def prevoir_25(contextes, h):
    import timesfm
    import torch
    torch.set_float32_matmul_precision("high")
    modele = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    modele.compile(timesfm.ForecastConfig(
        max_context=512, max_horizon=128, normalize_inputs=True,
        use_continuous_quantile_head=True, force_flip_invariance=True,
        infer_is_positive=False, fix_quantile_crossing=True))
    point, quantiles = modele.forecast(horizon=h, inputs=contextes)
    # quantiles : (n, h, 10) = moyenne puis quantiles 10 % ... 90 %
    return np.asarray(point)[:, h - 1], np.asarray(quantiles)[:, h - 1, 1:]


def prevoir_3(contextes, h):
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    config = ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                         per_core_batch_size=32, device="cpu")
    sorties = list(TimesFM3Evaluator(config).predict_batch(contextes, horizon=h, return_quantiles=True))
    point = np.array([o.forecast[h - 1] for o in sorties])
    quantiles = np.array([np.sort(o.quantiles[h - 1]) for o in sorties])
    return point, quantiles


def proba_sous_seuil(quantiles, seuil):
    """P(X < seuil) lue sur les quantiles 10 %...90 % (bornée à 5 % et 95 % hors de l'intervalle)."""
    q = np.sort(quantiles, axis=1)
    return np.array([np.interp(s, qi, NIVEAUX, left=0.05, right=0.95) for qi, s in zip(q, seuil)])


def smape(vrai, prevu):
    den = (np.abs(vrai) + np.abs(prevu)) / 2
    return np.nanmean(np.where(den > 0, np.abs(vrai - prevu) / den, 0)) * 100


def preparer(a):
    """Échantillon reproductible (graine fixe) : identique dans les deux processus."""
    panel = pd.read_parquet(RACINE / "data/processed/panel.parquet")
    table = construire_table(panel)
    train, test = decouper(table, a.origine, a.h)
    test = test[test["en_difficulte"].notna()]
    echantillon = test.sample(n=min(a.n, len(test)), random_state=42).reset_index(drop=True)
    return panel, train, echantillon


def phase_timesfm(a, fichier):
    """Processus séparé : prévisions TimesFM seulement (PyTorch, sans LightGBM)."""
    panel, _, echantillon = preparer(a)
    communes = echantillon[COMMUNE].tolist()
    prevoir = prevoir_25 if a.modele == "2.5" else prevoir_3
    eb_ctx, dette_ctx = series(panel, communes, a.origine, EB), series(panel, communes, a.origine, DETTE)
    eb_point, eb_q = prevoir(eb_ctx, a.h)
    dette_point, _ = prevoir(dette_ctx, a.h)
    seuil = np.maximum(dette_point, 0) / SEUIL_DESENDETTEMENT
    pd.DataFrame({COMMUNE: communes, "eb_prevue": eb_point, "dette_prevue": dette_point,
                  "eb_derniere": [c[-1] for c in eb_ctx],
                  "score": proba_sous_seuil(eb_q, seuil)}).to_parquet(fichier, index=False)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--modele", default="2.5", choices=["2.5", "3"])
    args.add_argument("--n", type=int, default=1000)
    args.add_argument("--origine", type=int, default=2023)
    args.add_argument("--h", type=int, default=1)
    args.add_argument("--phase", default="tout", choices=["tout", "timesfm"])
    a = args.parse_args()

    (RACINE / "reports").mkdir(exist_ok=True)
    suffixe = f"{a.modele}_origine{a.origine}_h{a.h}_n{a.n}"
    fichier_prev = RACINE / f"data/interim/prevision_timesfm_{suffixe}.parquet"
    if a.phase == "timesfm":
        phase_timesfm(a, fichier_prev)
        return

    panel, train, echantillon = preparer(a)
    communes = echantillon[COMMUNE].tolist()
    y = echantillon[f"cible_{a.h}an"].to_numpy()
    print(f"Échantillon : {len(echantillon)} communes, origine {a.origine}, horizon {a.h} an(s), "
          f"taux de base {y.mean():.3f}")

    # 1. TimesFM dans un processus séparé
    print("Prévisions TimesFM (processus séparé)...")
    subprocess.run([sys.executable, __file__, "--phase", "timesfm", "--modele", a.modele,
                    "--n", str(a.n), "--origine", str(a.origine), "--h", str(a.h)], check=True)
    prev = pd.read_parquet(fichier_prev).set_index(COMMUNE).reindex(communes)

    # 2. LightGBM et persistance, sur le même échantillon
    lgbm, X = entrainer_lgbm(train, a.h)
    scores = {
        f"TimesFM {a.modele} (zero-shot)": prev["score"].to_numpy(),
        "LightGBM": lgbm.predict_proba(echantillon[X])[:, 1],
        "Persistance": persistance(train, echantillon, a.h),
    }
    res = pd.DataFrame([{"modèle": nom, **mesurer(y, s)} for nom, s in scores.items()])

    # 3. Qualité de la prévision de l'épargne brute elle-même (régression)
    vrai_eb = (panel[panel[ANNEE] == a.origine + a.h].set_index(COMMUNE)[EB].reindex(communes).to_numpy())
    eb_point, naif = prev["eb_prevue"].to_numpy(), prev["eb_derniere"].to_numpy()
    ok = ~np.isnan(vrai_eb)
    print(f"\nPrévision de l'épargne brute en {a.origine + a.h} : MAE TimesFM "
          f"{np.mean(np.abs(vrai_eb[ok] - eb_point[ok])):,.0f} € (sMAPE {smape(vrai_eb[ok], eb_point[ok]):.1f} %) ; "
          f"MAE « dernière valeur » {np.mean(np.abs(vrai_eb[ok] - naif[ok])):,.0f} € "
          f"(sMAPE {smape(vrai_eb[ok], naif[ok]):.1f} %)")

    print("\n" + res.round(3).to_string(index=False))
    nom = f"reports/timesfm_{suffixe}.csv"
    res.to_csv(RACINE / nom, index=False)
    print(f"\nRésultats : {nom}")


if __name__ == "__main__":
    main()
