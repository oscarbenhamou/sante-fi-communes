"""Modèles de fondation pour séries temporelles, appliqués commune par commune, sans entraînement.

Deux modèles, avec la même interface :
    prevoir(nom, contextes, h) -> (prévision centrale à t + h, quantiles 10 %...90 % à t + h)

- "timesfm-2.5" : Google TimesFM 2.5 (200 M de paramètres, licence Apache 2.0) ;
- "chronos-2"   : Amazon Chronos-2 (120 M de paramètres, licence Apache 2.0).

PyTorch ne doit pas être chargé dans le même processus que LightGBM sous macOS
(conflit OpenMP) : les scripts appellent ces fonctions dans un processus séparé.
"""
import numpy as np
import pandas as pd

from .features import ANNEE, COMMUNE, DETTE, EB, SEUIL_DESENDETTEMENT

NIVEAUX = np.round(np.linspace(0.1, 0.9, 9), 1)
MODELES_FONDATION = ("timesfm-2.5", "chronos-2", "naif")


def series(panel, communes, origine, colonne):
    """Série annuelle 2012..origine par commune, dans l'ordre de `communes` ; trous interpolés."""
    large = (panel[panel[ANNEE] <= origine]
             .pivot(index=COMMUNE, columns=ANNEE, values=colonne)
             .reindex(communes))
    large = large.interpolate(axis=1, limit_direction="both").fillna(0.0)
    return [ligne.to_numpy(dtype=float) for _, ligne in large.iterrows()]


_CHARGES = {}   # un modèle n'est chargé qu'une fois par processus


def _timesfm(contextes, h):
    if "timesfm" not in _CHARGES:
        import timesfm
        import torch
        torch.set_float32_matmul_precision("high")
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        m.compile(timesfm.ForecastConfig(
            max_context=512, max_horizon=128, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=False, fix_quantile_crossing=True))
        _CHARGES["timesfm"] = m
    modele = _CHARGES["timesfm"]
    point, quantiles = modele.forecast(horizon=h, inputs=contextes)
    # quantiles : (n, h, 10) = moyenne puis quantiles 10 % ... 90 %
    return np.asarray(point)[:, h - 1], np.asarray(quantiles)[:, h - 1, 1:]


def _chronos2(contextes, h, premiere_annee=2012):
    if "chronos" not in _CHARGES:
        from chronos import BaseChronosPipeline
        _CHARGES["chronos"] = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    pipeline = _CHARGES["chronos"]
    lignes = []
    for i, c in enumerate(contextes):
        dates = pd.date_range(f"{premiere_annee}-01-01", periods=len(c), freq="YS")
        lignes.append(pd.DataFrame({"id": i, "date": dates, "valeur": c}))
    contexte = pd.concat(lignes, ignore_index=True)
    prev = pipeline.predict_df(contexte, prediction_length=h, quantile_levels=list(NIVEAUX),
                               id_column="id", timestamp_column="date", target="valeur")
    prev = prev.sort_values(["id", "date"]).groupby("id").tail(1).set_index("id").reindex(range(len(contextes)))
    colonnes_q = [c for c in prev.columns if _est_niveau(c)]
    colonnes_q = sorted(colonnes_q, key=float)
    centrale = prev["predictions"] if "predictions" in prev.columns else prev[colonnes_q[len(colonnes_q) // 2]]
    return centrale.to_numpy(dtype=float), prev[colonnes_q].to_numpy(dtype=float)


def _est_niveau(c):
    try:
        return 0 < float(c) < 1
    except (TypeError, ValueError):
        return False


def _naif(contextes, h):
    """Référence statistique sans apprentissage : dernière valeur, incertitude = variations passées."""
    from scipy.stats import norm
    point = np.array([c[-1] for c in contextes])
    ecart = np.array([np.nanstd(np.diff(c)) if len(c) > 2 else abs(c[-1]) * 0.2 for c in contextes]) * np.sqrt(h)
    z = norm.ppf(NIVEAUX)
    return point, point[:, None] + ecart[:, None] * z[None, :]


def prevoir(nom, contextes, h):
    if nom == "naif":
        return _naif(contextes, h)
    if nom == "timesfm-2.5":
        return _timesfm(contextes, h)
    if nom == "chronos-2":
        return _chronos2(contextes, h)
    raise ValueError(f"modèle inconnu : {nom}")


def proba_sous_seuil(quantiles, seuil):
    """P(X < seuil) lue sur les quantiles 10 %...90 % (bornée à 5 % et 95 % hors de l'intervalle)."""
    q = np.sort(quantiles, axis=1)
    return np.array([np.interp(s, qi, NIVEAUX, left=0.05, right=0.95) for qi, s in zip(q, seuil)])


def risque_fondation(nom, panel, communes, origine, h):
    """Prévoit EB et dette, puis P(EB < dette / 12) : exactement la définition de la difficulté."""
    eb_ctx, dette_ctx = series(panel, communes, origine, EB), series(panel, communes, origine, DETTE)
    eb_point, eb_q = prevoir(nom, eb_ctx, h)
    dette_point, _ = prevoir(nom, dette_ctx, h)
    seuil = np.maximum(dette_point, 0) / SEUIL_DESENDETTEMENT
    return pd.DataFrame({COMMUNE: communes, ANNEE: origine, "eb_prevue": eb_point, "dette_prevue": dette_point,
                         "eb_derniere": [c[-1] for c in eb_ctx], "risque": proba_sous_seuil(eb_q, seuil)})
