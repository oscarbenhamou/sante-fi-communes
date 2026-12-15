"""Découpage temporel, modèles et métriques.

Règle anti-fuite : pour tester des prévisions faites depuis l'origine T,
on n'entraîne que sur des origines t dont la cible (en t + h) était
déjà connue en T, c'est-à-dire t + h <= T.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from sante_fi_communes.features import ANNEE, colonnes_variables

GRAINE = 42
K_LISTE = (100, 500, 1000)


def decouper(table, origine_test, h):
    """Renvoie (entraînement, test) sans fuite d'information du futur."""
    cible = f"cible_{h}an"
    connu = table[cible].notna()
    # Année à laquelle la cible est connue : t + h (cible annuelle) ou t + h + 1 (cible durable)
    fin = table.get(f"fin_cible_{h}an", table[ANNEE] + h)
    train = table[connu & (fin <= origine_test)]
    test = table[connu & (table[ANNEE] == origine_test)]
    assert fin[train.index].max() <= origine_test, "fuite : cible future dans l'entraînement"
    return train, test


# --- Modèles : chacun renvoie une probabilité d'être en difficulté en t + h ---

def persistance(train, test, h):
    """Baseline : P(difficulté en t+h | difficulté en t), estimée sur l'entraînement.

    À l'intérieur de chaque groupe, on départage par le taux d'épargne brute
    (le plus faible d'abord), pour pouvoir classer les communes.
    """
    cible = f"cible_{h}an"
    taux = train.groupby("en_difficulte")[cible].mean()
    proba = test["en_difficulte"].map(taux).astype(float)
    departage = test["taux_epargne_brute"].rank(pct=True, ascending=False).fillna(0.5)
    return (proba + 1e-6 * departage).clip(0, 1).to_numpy()


def points_expert(df):
    """Barème par points inspiré de l'analyse financière classique (transparent, sans apprentissage).

    Ce n'est pas SCORE (dont la méthode n'est pas publique) : c'est une reconstitution
    du type de règles à seuils qu'utilise l'analyse financière des collectivités.
    """
    teb, cd = df["taux_epargne_brute"], df["capacite_desendettement"]
    pts = np.select([teb < 0, teb < 0.05, teb < 0.10, teb < 0.15], [4, 3, 2, 1], 0)
    endettee = df["dette_sur_recettes"].fillna(0) > 0
    pts += np.select([cd.isna() & endettee, cd > 12, cd > 10, cd > 8], [4, 3, 2, 1], 0)
    pts += np.select([df["fonds_roulement_jours"] < 0, df["fonds_roulement_jours"] < 30], [2, 1], 0)
    pts += (df["part_frais_personnel"] > 0.60).astype(int)
    pts += (df["dette_sur_recettes"] > 1.5).astype(int)
    pts += (df["var_taux_epargne_brute_1an"] < -0.05).astype(int)
    return pts


def score_expert(train, test, h):
    """Barème expert, converti en probabilité : fréquence observée à l'entraînement par nombre de points."""
    cible = f"cible_{h}an"
    freq = train.groupby(points_expert(train))[cible].mean()
    proba = pd.Series(points_expert(test)).map(freq).fillna(train[cible].mean()).to_numpy()
    departage = test["taux_epargne_brute"].rank(pct=True, ascending=False).fillna(0.5).to_numpy()
    return np.clip(proba + 1e-6 * departage, 0, 1)


def logistique(train, test, h):
    """Régression logistique régularisée (L2) sur les ratios rendus gaussiens."""
    X = colonnes_variables(train)
    modele = make_pipeline(
        SimpleImputer(strategy="median"),
        QuantileTransformer(output_distribution="normal", random_state=GRAINE),
        LogisticRegression(C=0.1, max_iter=2000),
    )
    modele.fit(train[X], train[f"cible_{h}an"])
    return modele.predict_proba(test[X])[:, 1]


def entrainer_lgbm(train, h):
    # Import tardif : sur macOS, charger LightGBM avant PyTorch provoque un conflit
    # entre leurs bibliothèques OpenMP (plantage au chargement de TimesFM).
    import lightgbm as lgb

    X = colonnes_variables(train)
    modele = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=GRAINE, verbose=-1,
    )
    modele.fit(train[X], train[f"cible_{h}an"])
    return modele, X


def lightgbm(train, test, h):
    modele, X = entrainer_lgbm(train, h)
    return modele.predict_proba(test[X])[:, 1]


MODELES = {"Persistance": persistance, "Score expert": score_expert,
           "Logistique": logistique, "LightGBM": lightgbm}


# --- Métriques ---

def precision_rappel_k(y, score, k):
    ordre = np.argsort(-score, kind="stable")[:k]
    vrais = np.asarray(y)[ordre].sum()
    return vrais / k, vrais / max(np.asarray(y).sum(), 1)


def mesurer(y, score):
    y = np.asarray(y).astype(int)
    res = {"n": len(y), "taux_de_base": y.mean(),
           "AUC-PR": average_precision_score(y, score),
           "Brier": brier_score_loss(y, score)}
    for k in K_LISTE:
        res[f"P@{k}"], res[f"R@{k}"] = precision_rappel_k(y, score, k)
    return res


def evaluer(table, origine_test, h, scores=None):
    """Compare les modèles sur toutes les communes et sur les seules communes saines en T.

    Si une liste `scores` est fournie, on y ajoute les prédictions commune par commune
    (pour le bootstrap et la calibration, sans réentraîner).
    """
    train, test = decouper(table, origine_test, h)
    lignes = []
    for nom, f in MODELES.items():
        score = f(train, test, h)
        y = test[f"cible_{h}an"]
        if scores is not None:
            scores.append(pd.DataFrame({
                "Code Insee 2025 Commune": test["Code Insee 2025 Commune"].to_numpy(),
                "origine": origine_test, "h": h, "modèle": nom, "score": score,
                "y": y.to_numpy(), "saine": (test["en_difficulte"] == 0).to_numpy()}))
        lignes.append({"modèle": nom, "population": "toutes les communes", **mesurer(y, score)})
        saines = (test["en_difficulte"] == 0).to_numpy()
        lignes.append({"modèle": nom, "population": "saines en T (nouvelles entrées)",
                       **mesurer(y[saines], score[saines])})
    res = pd.DataFrame(lignes)
    res.insert(0, "horizon", f"{h} an" if h == 1 else f"{h} ans")
    res.insert(0, "origine_test", origine_test)
    res.insert(0, "n_entrainement", len(train))
    return res
