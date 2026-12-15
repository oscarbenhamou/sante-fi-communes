"""Incertitude et calibration, à partir des prédictions hors échantillon du backtesting.

Tout ici réutilise les scores déjà produits par la validation temporelle :
aucun modèle n'est réentraîné, et aucune information du futur n'est utilisée.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

GRAINE = 42


def precision_k(y, s, k=100):
    return y[np.argsort(-s, kind="stable")[:k]].mean()


METRIQUES = {"AUC-PR": average_precision_score, "P@100": precision_k}


def bootstrap_apparie(scores, reference="LightGBM", B=500, graine=GRAINE):
    """Intervalles de confiance à 95 % par bootstrap apparié.

    Pour chaque horizon et chaque population (toutes communes / saines), on tire B fois
    les communes avec remise, indépendamment dans chaque année de test, puis on calcule
    la métrique moyenne sur les années pour chaque modèle. Le tirage est le même pour
    tous les modèles (apparié) : l'écart avec la référence est donc mesuré proprement.
    """
    rng = np.random.default_rng(graine)
    lignes = []
    populations = {"toutes les communes": None, "saines en T (nouvelles entrées)": True}
    for h, sh in scores.groupby("h"):
        for nom_pop, filtre in populations.items():
            s = sh if filtre is None else sh[sh["saine"]]
            modeles = list(s["modèle"].unique())
            annees = {o: so for o, so in s.groupby("origine")}
            # matrices (communes x modèles) par année, même ordre de communes pour tous les modèles
            blocs = {}
            for o, so in annees.items():
                large = so.pivot(index="Code Insee 2025 Commune", columns="modèle", values="score")[modeles]
                y = so.drop_duplicates("Code Insee 2025 Commune").set_index("Code Insee 2025 Commune")["y"]
                blocs[o] = (large.to_numpy(), y.reindex(large.index).to_numpy().astype(int))
            for nom_m, f in METRIQUES.items():
                point = np.mean([[f(y, S[:, j]) for j in range(len(modeles))] for S, y in blocs.values()], axis=0)
                tirages = np.empty((B, len(modeles)))
                for b in range(B):
                    par_annee = []
                    for S, y in blocs.values():
                        i = rng.integers(0, len(y), len(y))
                        par_annee.append([f(y[i], S[i, j]) for j in range(len(modeles))])
                    tirages[b] = np.mean(par_annee, axis=0)
                jr = modeles.index(reference)
                for j, m in enumerate(modeles):
                    ecart = tirages[:, jr] - tirages[:, j]
                    lignes.append({
                        "horizon": f"{h} an" if h == 1 else f"{h} ans", "population": nom_pop,
                        "métrique": nom_m, "modèle": m, "valeur": point[j],
                        "IC95_bas": np.percentile(tirages[:, j], 2.5),
                        "IC95_haut": np.percentile(tirages[:, j], 97.5),
                        f"écart_{reference}": point[jr] - point[j],
                        "écart_IC95_bas": np.percentile(ecart, 2.5),
                        "écart_IC95_haut": np.percentile(ecart, 97.5),
                        "écart_significatif": bool(m != reference and
                                                   (np.percentile(ecart, 2.5) > 0 or np.percentile(ecart, 97.5) < 0)),
                    })
    return pd.DataFrame(lignes)


def recalibrer_temporel(scores):
    """Recalibrage isotonique en validation temporelle.

    Pour l'année de test T, la fonction de recalibrage est apprise sur les prédictions
    hors échantillon des années < T uniquement (au moins deux années), puis appliquée à T.
    """
    sorties = []
    for (h, m), s in scores.groupby(["h", "modèle"]):
        origines = sorted(s["origine"].unique())
        for o in origines[2:]:
            passe, present = s[s["origine"] < o], s[s["origine"] == o].copy()
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(passe["score"], passe["y"])
            present["score_calibre"] = iso.predict(present["score"])
            sorties.append(present)
    return pd.concat(sorties, ignore_index=True)


def courbe_calibration(df, colonne, n_classes=10):
    """Probabilité moyenne prédite contre fréquence observée, par déciles de score."""
    d = df.copy()
    d["classe"] = pd.qcut(d[colonne].rank(method="first"), n_classes, labels=False)
    c = d.groupby("classe").agg(predit=(colonne, "mean"), observe=("y", "mean"), n=("y", "size"))
    ece = (c["n"] * (c["predit"] - c["observe"]).abs()).sum() / c["n"].sum()
    return c.reset_index(), ece


def bilan_calibration(recal):
    lignes, courbes = [], []
    for (h, m), d in recal.groupby(["h", "modèle"]):
        for col, nom in (("score", "brut"), ("score_calibre", "recalibré")):
            c, ece = courbe_calibration(d, col)
            lignes.append({"horizon": h, "modèle": m, "probabilités": nom,
                           "Brier": brier_score_loss(d["y"], d[col]), "ECE": ece})
            courbes.append(c.assign(horizon=h, modèle=m, probabilités=nom))
    return pd.DataFrame(lignes), pd.concat(courbes, ignore_index=True)


SEUILS_NIVEAUX = {"Alerte": 0.50, "À surveiller": 0.25}


def niveau(proba):
    return np.select([proba >= SEUILS_NIVEAUX["Alerte"], proba >= SEUILS_NIVEAUX["À surveiller"]],
                     ["Alerte", "À surveiller"], "Pas d'alerte")


def bilan_niveaux(recal, modele="LightGBM"):
    """Pour chaque niveau d'alerte (sur probabilités recalibrées) : effectif et précision réalisée."""
    d = recal[recal["modèle"] == modele].copy()
    d["niveau"] = niveau(d["score_calibre"])
    return (d.groupby(["h", "origine", "niveau"])
            .agg(communes=("y", "size"), part_en_difficulte=("y", "mean")).reset_index())
