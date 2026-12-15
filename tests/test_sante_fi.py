"""Tests des règles qui, si elles cassaient, fausseraient silencieusement les résultats.

Lancer : uv run pytest -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sante_fi_communes.evaluation import decouper, precision_rappel_k
from sante_fi_communes.features import ANNEE, COMMUNE, en_difficulte
from sante_fi_communes.fondation import NIVEAUX, prevoir, proba_sous_seuil, series

PANEL = Path(__file__).resolve().parents[1] / "data/processed/panel.parquet"


# --- Définition de la difficulté -------------------------------------------------------------
def test_definition_difficulte():
    eb = pd.Series([-1.0, 10.0, 10.0, 0.0, 0.0, np.nan])
    dette = pd.Series([0.0, 121.0, 119.0, 5.0, 0.0, 50.0])
    r = en_difficulte(eb, dette)
    # EB négative ; 12,1 ans ; 11,9 ans ; EB nulle avec dette ; EB nulle sans dette ; EB inconnue
    assert r.iloc[:5].tolist() == [1.0, 1.0, 0.0, 1.0, 0.0]
    assert np.isnan(r.iloc[5]), "une épargne brute inconnue ne doit pas compter comme « sain »"


def test_seuil_parametrable():
    eb, dette = pd.Series([10.0]), pd.Series([110.0])
    assert en_difficulte(eb, dette, seuil=12).iloc[0] == 0.0
    assert en_difficulte(eb, dette, seuil=10).iloc[0] == 1.0


# --- Absence de fuite d'information du futur -------------------------------------------------
def _table_jouet():
    lignes = [{COMMUNE: c, ANNEE: a, "cible_1an": float((c + a) % 2), "en_difficulte": 0.0}
              for c in range(5) for a in range(2015, 2025)]
    return pd.DataFrame(lignes)


@pytest.mark.parametrize("h", [1, 3])
def test_decouper_sans_fuite(h):
    t = _table_jouet()
    t[f"cible_{h}an"] = 1.0
    t.loc[t[ANNEE] + h > 2024, f"cible_{h}an"] = np.nan
    train, test = decouper(t, 2020, h)
    assert (train[ANNEE] + h).max() <= 2020, "l'entraînement contient une cible connue après la date de prévision"
    assert set(test[ANNEE]) == {2020}


def test_decouper_cible_durable():
    t = _table_jouet()
    t["fin_cible_1an"] = t[ANNEE] + 2          # cible durable : connue un an plus tard
    train, _ = decouper(t, 2020, 1)
    assert train["fin_cible_1an"].max() <= 2020


# --- Indicateurs ----------------------------------------------------------------------------
def test_precision_rappel_k():
    y = np.array([1, 0, 1, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    p, r = precision_rappel_k(y, score, 2)
    assert p == 0.5 and r == 0.5


# --- Modèles de fondation : lecture du risque sur les quantiles -------------------------------
def test_proba_sous_seuil_monotone():
    q = np.tile(np.arange(1, 10, dtype=float), (3, 1))     # quantiles 10 %...90 % = 1...9
    p = proba_sous_seuil(q, np.array([0.0, 5.0, 100.0]))
    assert p.tolist() == pytest.approx([0.05, 0.5, 0.95])


def test_reference_naive_coherente():
    point, q = prevoir("naif", [np.array([1.0, 2.0, 3.0, 4.0])], 1)
    assert point[0] == 4.0 and q.shape == (1, len(NIVEAUX))
    assert np.all(np.diff(q[0]) >= 0), "quantiles non croissants"


def test_series_sans_annee_future():
    panel = pd.DataFrame({COMMUNE: [1] * 4, ANNEE: [2020, 2021, 2022, 2023], "x": [1.0, np.nan, 3.0, 99.0]})
    s = series(panel, [1], 2022, "x")[0]
    assert s.tolist() == [1.0, 2.0, 3.0], "la série d'entrée ne doit contenir que les années <= origine"


# --- Données réelles (ignoré si le panel n'a pas été construit) --------------------------------
@pytest.mark.skipif(not PANEL.exists(), reason="panel non construit")
def test_panel_complet():
    p = pd.read_parquet(PANEL, columns=[COMMUNE, ANNEE, "Epargne brute"])
    assert not p.duplicated([COMMUNE, ANNEE]).any(), "doublon commune × année"
    remplissage = p.groupby(ANNEE)["Epargne brute"].apply(lambda s: s.notna().mean())
    assert (remplissage > 0.95).all(), f"année incomplète : {remplissage[remplissage <= 0.95].to_dict()}"
    assert p.groupby(ANNEE)[COMMUNE].nunique().min() > 34000
