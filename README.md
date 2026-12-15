# Prédire la santé financière des communes

Projet personnel d'Oscar Benhamou, préparé pour la candidature au stage DGFiP « Prédire la santé financière des collectivités » (DTNum, pôle données et IA, en appui du bureau GP2A).

**Question.** Classer les communes selon leur risque d'être en difficulté financière à 1 an et à 3 ans, expliquer chaque alerte, et dire avec quelle fiabilité.

**Définition.** Une commune est en difficulté si son épargne brute est négative ou si sa capacité de désendettement dépasse 12 ans, plafond national de référence des communes (art. 29 de la loi n° 2018-32 de programmation des finances publiques 2018-2022). Les deux conditions reviennent à : épargne brute < encours de dette / 12.

## Résultats principaux

Validation temporelle glissante sans fuite d'information : pour chaque année T, les modèles ne sont entraînés que sur ce qui était connu en T. Moyennes sur 11 années de test (prévisions 2015 à 2025), horizon 1 an, environ 34 800 communes par an.

| Modèle | AUC-PR (hasard ≈ 0,11) | Précision des 100 premières alertes | AUC-PR sur les communes encore saines |
|---|---|---|---|
| Persistance (situation actuelle) | 0,29 | 0,30 | 0,14 |
| Régression logistique | 0,38 | 0,64 | 0,21 |
| **LightGBM** | **0,42** | **0,78** | **0,24** |

- LightGBM arrive premier **chaque année**, y compris pendant le Covid et le choc de l'énergie : la précision des 100 premières alertes reste entre 0,67 et 0,88, soit environ 4 fois le hasard.
- **Modèle de fondation** : TimesFM 2.5 en zero-shot, commune par commune (1 000 communes) : AUC-PR 0,28 contre 0,39 pour LightGBM à 1 an, et 0,18 contre 0,22 à 3 ans. Avec 8 à 14 points annuels par série, un modèle entraîné sur toutes les communes l'emporte. TimesFM bat en revanche la prévision naïve des montants d'épargne brute.
- **Score expert** (barème par points sur les ratios classiques, reconstitution du type de règles d'un outil de cotation, pas l'outil SCORE lui-même) : nettement battu par LightGBM. Écart d'AUC-PR de 0,11, intervalle de confiance bootstrap à 95 % [0,106 ; 0,118] sur quatre années de test.
- **Cible « difficulté durable »** (deux années de suite) : 6 fois le hasard, contre 3,9 pour la cible annuelle. La difficulté mesurée sur une seule année est bruitée, surtout pour les petites communes.
- **Validation externe** : les totaux d'épargne brute des communes reconstitués par le pipeline (13,45 / 14,65 / 14,21 / 14,62 Md€ de 2022 à 2025) coïncident avec les annexes du rapport 2026 de l'OFGL.
- **Explicabilité (SHAP)** : capacité de désendettement, épargne de gestion, taille, taux d'épargne brute et son évolution, part des impôts locaux et de la DGF. Cohérent avec l'analyse financière classique. SHAP explique le modèle, pas la causalité.

## Données

Comptes des communes de l'OFGL (agrégats calculés à partir des balances comptables de la DGFiP), 2012 à 2025, budget principal, au périmètre communal 2025. Sources, URL et empreintes SHA-256 : `docs/data_manifest.md`. Les données ne sont pas versionnées.

## Reproduire

```bash
uv sync
# télécharger les données (commandes dans docs/data_manifest.md) dans data/raw/
uv run python scripts/construire_panel.py --recent   # panel commune x année, contrôle de complétude
uv run python scripts/evaluer.py                     # backtesting : persistance, score expert, logistique, LightGBM
uv run python scripts/incertitude.py                 # bootstrap, calibration, niveaux d'alerte
uv run python scripts/timesfm_zero_shot.py --n 1000  # TimesFM 2.5 contre LightGBM
uv run python scripts/predire.py                     # prédictions 2026 et 2028, top 100, SHAP
uv run streamlit run app/app.py                      # application
```

## Application

Classement filtrable (horizon, département, taille, communes encore saines), fiche commune (comptes, comparaison aux communes de même taille, seuil de 12 ans, facteurs SHAP), vue macro (épargne, besoin de financement, dépendance à la DGF, chocs), performance des modèles, import d'une nouvelle année avec contrôle de complétude, méthode et limites.

## Structure

```
src/sante_fi_communes/   data.py (lecture des deux formats OFGL), features.py (ratios, cibles),
                         evaluation.py (découpage temporel, modèles, métriques), incertitude.py,
                         prediction.py (modèle final, SHAP)
scripts/                 pipeline en commandes
app/app.py               application Streamlit
docs/                    journal des décisions et constats, manifest des données
reports/                 résultats
```

## Limites et usages à éviter

- Budget principal seulement ; la fusion de communes dilue une difficulté antérieure.
- La difficulté sur une seule année est instable ; la cible durable est fournie en sensibilité.
- Le score expert est une reconstitution, pas l'outil SCORE de la DGFiP.
- À ne pas utiliser pour une décision automatique concernant une commune, ni pour une interprétation causale des facteurs SHAP.

## Prochaines étapes

Comparaison à l'outil SCORE réel, modèle hybride (prévisions TimesFM comme variables de LightGBM), TimesFM 2.5 avec variables externes, prédiction conforme, analyse par strate, application recentrée sur la préparation de la campagne du réseau d'alerte.

Journal complet des décisions et des constats : `docs/journal.md`.
