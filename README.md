# Prédire la santé financière des communes

**Version pilote d'un outil d'aide à la décision pour le réseau d'alerte des finances locales.**
Un modèle prévoit quelles communes seront en difficulté financière l'année suivante et dans trois ans.
Il est comparé à des méthodes classiques et à des modèles de fondation pour séries temporelles
(TimesFM 2.5, Chronos-2), puis livré dans une application qui traduit chaque chiffre en langage clair.

Projet personnel d'**Oscar Benhamou** (élève-ingénieur, CentraleSupélec), préparé pour le stage DGFiP
« Prédire la santé financière des collectivités » (DTNum, pôle données et IA, en appui du bureau GP2A).
Version pilote, non officielle, construite uniquement sur des données publiques.

- **Rapport de synthèse (2 pages)** : [`reports/rapport_2_pages.pdf`](reports/rapport_2_pages.pdf)
- **Journal des décisions et des constats** : [`docs/journal.md`](docs/journal.md)
- **Lancer l'application** : voir [Démarrage rapide](#5-démarrage-rapide)

---

## Sommaire

1. [Le problème](#1-le-problème)
2. [Résultats en bref](#2-résultats-en-bref)
3. [L'application](#3-lapplication)
4. [Démarche](#4-démarche)
5. [Démarrage rapide](#5-démarrage-rapide)
6. [Reproduire tous les résultats](#6-reproduire-tous-les-résultats)
7. [Organisation du dépôt](#7-organisation-du-dépôt)
8. [Limites et bons usages](#8-limites-et-bons-usages)
9. [Pistes](#9-pistes)

---

## 1. Le problème

**Le réseau d'alerte des finances locales, en bref.** Chaque année, les services de la DGFiP, en lien avec
les préfectures, repèrent les collectivités dont les finances se dégradent. Ce dispositif, interne à
l'administration, a été créé par une circulaire du 20 mars 2001 et rénové par une circulaire du 4 janvier 2013.
Son but est la prévention : identifier tôt les communes qui risquent de ne plus pouvoir équilibrer leurs
comptes ou rembourser leur dette, pour analyser leur situation et les accompagner avant que la difficulté ne
devienne grave.

Les moyens d'analyse sont limités et il y a près de 35 000 communes : tout l'enjeu est de bien choisir celles
à examiner. Deux questions se posent donc :

- **Pour le bureau métier** : quelles communes examiner en priorité, et combien de vraies difficultés
  attendre selon le nombre de communes examinées ?
- **Pour le conseiller** : que dit le modèle d'une commune précise, pourquoi, et que vérifier ?

**Définition retenue.** Une commune est *en difficulté* si son épargne brute est négative, ou s'il lui
faudrait plus de 12 années d'épargne pour rembourser sa dette : c'est le plafond national de référence des
communes (art. 29 de la loi n° 2018-32 de programmation des finances publiques). Les deux conditions
reviennent à une seule : **épargne brute < encours de dette / 12**. Environ 12 % des communes sont dans ce
cas chaque année.

## 2. Résultats en bref

Toutes les mesures reposent sur une **validation temporelle sans fuite d'information** : pour chaque année
passée, les méthodes n'utilisent que ce qui était connu à cette date, puis leurs alertes sont comparées à
ce qui s'est réellement passé. On simule ainsi 11 campagnes (prévisions 2015 à 2025, environ 34 800
communes par an).

| Méthode | Note globale (AUC-PR) | Justes sur 100 alertes | Justes sur 500 alertes | Communes encore saines (AUC-PR) | Justes sur 100, à 3 ans |
|---|---|---|---|---|---|
| Hasard (référence) | 0,12 | 12 % | 12 % | 0,08 | 11 % |
| Situation actuelle | 0,29 | 30 % | 36 % | 0,14 | 25 % |
| Barème expert | 0,30 | 46 % | 45 % | 0,15 | 32 % |
| Régression logistique | 0,38 | 64 % | 61 % | 0,21 | 41 % |
| **LightGBM** | **0,42** | **78 %** | **70 %** | **0,24** | **56 %** |

*AUC-PR : qualité de tout le classement, de 0 à 1 ; le hasard obtient la part des communes en difficulté.
« Justes sur 100 alertes » : part des 100 communes jugées les plus à risque qui ont réellement été en difficulté.*

![Sur 100 alertes, nombre de communes réellement en difficulté l'année suivante](docs/img/precision_par_annee.png)

**Ce qu'il faut retenir**

- **LightGBM est le plus performant chaque année**, Covid et choc de l'énergie compris : sur 100 alertes,
  78 se confirment en moyenne, contre 46 avec un barème expert. L'écart est certain : 32 vraies difficultés
  de plus, intervalle de confiance à 95 % de 29 à 37 (bootstrap apparié, 500 tirages).
- **Il repère les communes encore saines qui vont basculer** : sur 300 alertes de ce type, environ 125 se
  confirment, contre 69 avec le barème. Aucune règle appliquée aux comptes actuels ne peut les voir.
- **Les modèles de fondation font moins bien.** TimesFM 2.5 et Chronos-2, utilisés sans entraînement,
  prolongent l'historique de chaque commune. Ils battent les références simples mais pas LightGBM, premier
  dans 15 comparaisons sur 16 (4 dates × 2 horizons × 2 modèles) :

  | AUC-PR moyenne sur 4 dates (300 communes par date) | À 1 an | À 3 ans |
  |---|---|---|
  | Hasard | 0,11 | 0,11 |
  | Situation actuelle | 0,38 | 0,25 |
  | Référence naïve (dernière valeur connue) | 0,37 | 0,26 |
  | TimesFM 2.5 | 0,42 | 0,28 |
  | Chronos-2 | 0,43 | 0,30 |
  | **LightGBM** | **0,51** | **0,35** |

  Avec 8 à 14 années de comptes par commune, l'information utile est surtout **transversale** : comparer
  les communes entre elles. Un modèle qui lit une commune à la fois ne la voit pas.
- **Les combiner n'apporte rien** : donner les prévisions de TimesFM comme variables à LightGBM ne change
  pas la note (−0,004 en moyenne sur 6 dates, 1 000 communes).
- **Les risques annoncés sont honnêtes jusqu'à 30 %**, là où se trouvent plus de 90 % des prévisions, et
  un peu surestimés au-delà (4 à 11 points à 1 an). L'application affiche donc la fréquence réellement
  observée : un risque de 87 % se lit « environ 8 communes sur 10 de profil comparable ».
- **Contrôle des données** : l'épargne brute totale reconstituée (13,45 / 14,65 / 14,21 / 14,62 Md€ de 2022
  à 2025) coïncide avec le rapport 2026 de l'OFGL.

## 3. L'application

Une application Streamlit, organisée par public : cinq onglets, chacun indiquant en tête à qui il s'adresse
et à quelle question il répond.

| Onglet | Pour qui | À quoi il sert |
|---|---|---|
| Préparer la campagne | Bureau GP2A, services d'analyse financière | Choisir combien de communes examiner ; voir combien de vraies difficultés attendre ; mode « anticipation » (communes encore saines) ; liste téléchargeable |
| Fiche commune | Conseillers aux décideurs locaux | Niveau d'alerte, risque en clair, situation comparée aux communes de même taille (épargne, dette, trésorerie, rigidité, dépendance à l'État, sensibilité), courbes, points à vérifier |
| Vue nationale | Bureau GP2A | Contexte : épargne, besoin de financement, part des communes en difficulté, dépendance à la DGF |
| Fiabilité du modèle | DTNum, bureau GP2A | Comparaison des méthodes, intervalles de confiance, calibration, modèles de fondation |
| Mettre à jour les données | Bureau GP2A, avec la DTNum | Importer une nouvelle année de comptes et relancer les prévisions, avec contrôle de complétude |

**Préparer la campagne** (mode anticipation, 300 communes) :

![Onglet Préparer la campagne](docs/img/campagne.png)

**Fiche commune** (exemple : Lavaur, Tarn) :

![Fiche commune](docs/img/fiche_commune.png)
![Courbes de la fiche commune](docs/img/fiche_courbes.png)

## 4. Démarche

**Données.** Comptes des communes publiés par l'OFGL (agrégats calculés à partir des balances comptables de
la DGFiP), 2012 à 2025, budget principal, au périmètre communal de 2025 : 488 000 comptes commune × année.
Les communes fusionnées sont additionnées. Sources, adresses et empreintes SHA-256 :
[`docs/data_manifest.md`](docs/data_manifest.md).

**Variables.** 16 ratios regroupés par mécanisme économique (marge, dette, rigidité des charges, dotations,
trésorerie), leur évolution sur 1 et 3 ans, et le contexte (taille, commune rurale, de montagne, touristique).

**Méthodes comparées.**

| Méthode | Principe |
|---|---|
| Situation actuelle | Les communes en difficulté aujourd'hui le resteront |
| Barème expert | Points selon des règles d'analyse financière (reconstitution, ce n'est pas l'outil SCORE) |
| Régression logistique | Modèle linéaire simple et transparent |
| LightGBM | Ensemble d'arbres de décision : seuils et combinaisons de ratios |
| TimesFM 2.5, Chronos-2 | Modèles de fondation, sans entraînement : prévoient épargne brute et dette, le risque est P(épargne < dette / 12) |
| Référence naïve | Dernière valeur connue, incertitude tirée des variations passées |

**Évaluation.** Validation temporelle glissante ; AUC-PR, précision sur les 100 et 500 premières alertes,
score de Brier ; résultats séparés pour les communes encore saines ; bootstrap apparié pour les
intervalles de confiance ; calibration par tranches de risque ; robustesse aux chocs de 2020 et 2022.

**Explicabilité.** Valeurs SHAP, traduites en questions d'analyste dans la fiche commune. Elles expliquent le
modèle, pas les causes.

Le raisonnement complet, y compris les erreurs corrigées en chemin, est dans [`docs/journal.md`](docs/journal.md).

## 5. Démarrage rapide

Prérequis : Python 3.12 et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/oscarbenhamou/sante-fi-communes.git
cd sante-fi-communes
uv sync                      # installe l'environnement figé par uv.lock
uv run pytest -q             # 10 tests
```

L'application se lance tout de suite, sur une copie allégée des résultats versionnée dans `data_app/`
(comptes 2012-2025, prévisions, facteurs SHAP, scores des campagnes simulées ; environ 70 Mo) :

```bash
uv run streamlit run app/app.py    # ouvre http://localhost:8501
```

Les données brutes (plusieurs gigaoctets) ne sont pas versionnées. Pour tout recalculer, ou pour importer une
nouvelle année depuis l'application, il faut d'abord les télécharger et construire le panel (section suivante) :
l'application utilise alors `data/processed/` à la place de `data_app/`.

**Version en ligne.** L'application peut être hébergée gratuitement sur Streamlit Community Cloud : fichier
principal `app/app.py`, dépendances dans `app/requirements.txt` (légères, sans PyTorch). L'import de nouvelles
données y est désactivé.

## 6. Reproduire tous les résultats

| Étape | Commande | Produit |
|---|---|---|
| 1. Télécharger les données | commandes dans `docs/data_manifest.md` (environ 1 h 15) | `data/raw/` |
| 2. Construire le panel | `uv run python scripts/construire_panel.py --recent` | `data/processed/panel.parquet` |
| 3. Validation temporelle | `uv run python scripts/evaluer.py` | `reports/resultats_backtest.csv` |
| 4. Incertitude et calibration | `uv run python scripts/incertitude.py` puis `uv run python scripts/calibration_tranches.py` | `reports/bootstrap_ic.csv`, `reports/calibration_tranches.csv` |
| 5. Modèles de fondation | `uv run python scripts/comparer_fondation.py --n 300` | `reports/fondation_*.csv` |
| 6. Modèle hybride | `uv run python scripts/hybride.py --n 1000` | `reports/hybride_*.csv` |
| 7. Prévisions 2026 et 2028 | `uv run python scripts/predire.py` | `data/processed/predictions.parquet`, `reports/top100_*.csv` |

Les étapes 5 et 6 sont les plus longues (plusieurs dizaines de minutes sur un portable) ; leurs prévisions
sont mises en cache dans `data/interim/fondation/`, une relance ne refait que ce qui manque.

Notes pratiques :

- Sous macOS, PyTorch (modèles de fondation) et LightGBM ne peuvent pas cohabiter dans le même processus
  (conflit OpenMP) : les scripts lancent les prévisions des modèles de fondation dans un processus séparé.
- Les modèles de fondation sont téléchargés depuis Hugging Face au premier lancement (quelques centaines de Mo chacun).
  TimesFM 3 n'est pas utilisé : sa licence n'autorise pas un usage commercial.
- L'export complet de l'OFGL est tronqué sur 2018 : cette année provient d'un export filtré, décrit dans le
  manifest. Le script de construction vérifie la complétude de chaque année.
- `scripts/timesfm_zero_shot.py` est le premier test de TimesFM sur une seule date, conservé pour mémoire ;
  `scripts/comparer_fondation.py` le remplace.
- `scripts/construire_note.py` met en page le rapport PDF ; il attend la police Fira Sans et les images
  du rapport dans le dossier courant.

## 7. Organisation du dépôt

```
app/app.py                     application Streamlit (dépendances en ligne : app/requirements.txt)
data_app/                      copie allégée des données et résultats, lue par l'application
src/sante_fi_communes/
    data.py                    lecture des deux formats OFGL, panel commune × année
    features.py                ratios, définition de la difficulté, cibles à 1 et 3 ans
    evaluation.py              découpage temporel sans fuite, méthodes, métriques
    incertitude.py             bootstrap, calibration, niveaux d'alerte
    fondation.py               TimesFM 2.5, Chronos-2, référence naïve
    prediction.py              modèle final, prévisions, SHAP
scripts/                       une commande par étape (tableau ci-dessus)
tests/test_sante_fi.py         définition, absence de fuite, quantiles, complétude des données
reports/                       résultats chiffrés et rapport PDF
docs/                          journal des décisions, manifest des données, images
notebooks/01_exploration.ipynb exploration initiale des données
```

## 8. Limites et bons usages

**Ce que l'outil ne fait pas**

- **L'outil ne décide pas.** Une alerte est un signal à vérifier par une analyse financière. Les scores ne
  doivent pas être publiés : une inscription au réseau d'alerte a des conséquences pour une commune.
- **Champ limité** : budget principal seulement, comptes passés seulement (ni projets en cours, ni budgets
  annexes, ni décisions récentes).
- **Horizon à 3 ans** : signal de vigilance, moins précis. L'avenir dépend de décisions et de chocs absents
  des comptes.
- **Petites communes** : leurs ratios sont volatils d'une année sur l'autre ; une cible « difficulté durable »
  (deux années de suite) est fournie en sensibilité (`scripts/evaluer.py --cible durable`).
- **Barème expert** : reconstitution d'un barème à règles, pas l'outil SCORE de la DGFiP, dont la méthode
  n'est pas publique.
- **SHAP** explique le modèle, pas la causalité.

**Limites de cette version pilote**

- **Données publiques seulement.** L'outil n'a pas accès aux données internes de la DGFiP (outil SCORE,
  historique des inscriptions au réseau d'alerte, analyses des conseillers). Il prévoit donc la définition
  retenue ici, pas les inscriptions réelles au réseau.
- **Pas encore de validation par le métier.** La définition de la difficulté, les seuils d'alerte et la
  présentation n'ont pas été discutés avec le bureau GP2A ni avec des conseillers.
- **Comparaison partielle des modèles de fondation** : 300 communes par date et 4 dates par horizon, faute
  de puissance de calcul pour les 35 000 communes ; deux modèles testés (TimesFM 2.5, Chronos-2).
- **Risques élevés un peu surestimés** au-delà de 30 % ; corrigé à l'affichage par la fréquence observée,
  pas encore dans le modèle lui-même.
- **Application de démonstration** : pas d'authentification ni de gestion des droits, mise à jour des
  données sur un seul poste, aucun test de charge.

## 9. Pistes

Comparaison avec l'outil SCORE réel ; recalibration des risques élevés ; modèles de fondation avec
variables explicatives ; prédiction conforme ; analyse des erreurs par strate et par région.

---

Données : OFGL, licence ouverte. Code : licence MIT (voir `LICENSE`). Contact : Oscar Benhamou.
