"""Modèle final, prédictions pour l'année à venir et explications SHAP.

Le modèle final est entraîné sur toutes les origines dont la cible est connue,
puis appliqué à la dernière année disponible. SHAP décompose chaque score en
contributions des variables : il explique le modèle, pas la causalité.
"""
import numpy as np
import pandas as pd

from sante_fi_communes.evaluation import entrainer_lgbm
from sante_fi_communes.features import ANNEE, COMMUNE

LIBELLES = {
    "taux_epargne_brute": "Taux d'épargne brute",
    "taux_epargne_nette": "Taux d'épargne nette",
    "taux_epargne_gestion": "Taux d'épargne de gestion",
    "dette_sur_recettes": "Dette / recettes de fonctionnement",
    "capacite_desendettement": "Capacité de désendettement (ans)",
    "annuite_sur_recettes": "Annuité / recettes",
    "charges_financieres_sur_recettes": "Charges financières / recettes",
    "part_frais_personnel": "Part des frais de personnel",
    "part_dgf": "Part de la DGF dans les recettes",
    "part_concours_etat": "Part des concours de l'État",
    "part_impots_locaux": "Part des impôts locaux",
    "equipement_sur_recettes": "Dépenses d'équipement / recettes",
    "fonds_roulement_jours": "Fonds de roulement (jours de dépenses)",
    "log_population": "Taille (log population)",
    "dette_par_habitant": "Dette par habitant (€)",
    "en_difficulte": "En difficulté cette année",
    "en_difficulte_t-1": "En difficulté l'an dernier",
    "en_difficulte_t-3": "En difficulté il y a 3 ans",
    "Commune rurale": "Commune rurale",
    "Commune de montagne": "Commune de montagne",
    "Commune touristique": "Commune touristique",
    "Présence QPV": "Quartier prioritaire",
    "Outre-mer": "Outre-mer",
    "Strate population 2025": "Strate de population",
    "Tranche revenu par habitant": "Tranche de revenu par habitant",
    "nb_communes_avant_fusion": "Nombre de communes fusionnées",
}


def libelle(variable):
    if variable.startswith("var_"):
        base, duree = variable[4:].rsplit("_", 1)
        return f"Évolution sur {duree.replace('an', ' an(s)')} : {LIBELLES.get(base, base).lower()}"
    return LIBELLES.get(variable, variable)


def valeur_lisible(variable, valeur):
    if pd.isna(valeur):
        if variable == "capacite_desendettement":
            return "non calculable (épargne brute négative ou nulle)"
        return "non disponible"
    return f"{valeur:.3g}"


def entrainer_final(table, h):
    """Entraîne sur toutes les lignes dont la cible à h ans est connue."""
    train = table[table[f"cible_{h}an"].notna()]
    modele, X = entrainer_lgbm(train, h)
    return modele, X, int(train[ANNEE].max())


def valeurs_shap(modele, donnees):
    import shap
    sv = shap.TreeExplainer(modele).shap_values(donnees)
    if isinstance(sv, list):  # anciennes versions : une matrice par classe
        sv = sv[1]
    return np.asarray(sv)


def predire(table, h, origine=None, nb_facteurs=4):
    """Score de risque à h ans pour toutes les communes de l'année d'origine,
    avec les principaux facteurs SHAP qui poussent le risque à la hausse."""
    modele, X, derniere_origine_entrainement = entrainer_final(table, h)
    origine = origine or int(table[ANNEE].max())
    courant = table[(table[ANNEE] == origine) & table["en_difficulte"].notna()].reset_index(drop=True)
    proba = modele.predict_proba(courant[X])[:, 1]
    sv = valeurs_shap(modele, courant[X])

    res = courant[[COMMUNE, ANNEE, "en_difficulte"]].copy()
    res["horizon"] = h
    res["annee_prevue"] = origine + h
    res["proba_difficulte"] = proba
    res["rang"] = res["proba_difficulte"].rank(ascending=False, method="first").astype(int)
    facteurs = []
    for i in range(len(courant)):
        ordre = np.argsort(-sv[i])[:nb_facteurs]
        facteurs.append(" ; ".join(
            f"{libelle(X[j])} = {valeur_lisible(X[j], courant.at[i, X[j]])}" for j in ordre if sv[i, j] > 0))
    res["facteurs_principaux"] = facteurs

    importance = (pd.DataFrame({"variable": X, "importance_shap": np.abs(sv).mean(axis=0)})
                  .assign(libelle=lambda d: d["variable"].map(libelle))
                  .sort_values("importance_shap", ascending=False))
    shap_communes = pd.DataFrame(sv, columns=X)
    shap_communes.insert(0, COMMUNE, courant[COMMUNE].to_numpy())
    shap_communes.insert(1, "horizon", h)
    return res.sort_values("rang"), importance, derniere_origine_entrainement, shap_communes
