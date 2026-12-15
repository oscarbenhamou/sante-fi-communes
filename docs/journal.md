# Journal du projet

Fichier tenu à jour au fil du projet : décisions, constats sur les données, modifications du code.
Les entrées les plus récentes sont en haut de chaque section.

## Contexte métier : le bureau GP2A (vérifié le 15/12/2026)

- GP2A = bureau « Gestion et valorisation financières et fiscales locales et hospitalières » de la DGFiP. Une de ses divisions assure la maîtrise d'ouvrage des outils de valorisation financière du secteur public local : fiches financières AEFF, **SCORE (réseau d'alerte des collectivités)**, CCL-LOC (publication des comptes). Elle accompagne les utilisateurs du réseau (conseillers aux décideurs locaux, chargés de mission d'analyse financière) et **pilote la campagne du réseau d'alerte**. Source : offre d'emploi GP2A (choisirleservicepublic.gouv.fr, réf. MEF_2026-31739, dépubliée ; lue via un extrait de moteur de recherche).
- Réseau d'alerte des finances locales : circulaires du 20 mars 2001 et du 4 janvier 2013 (rénovation). Une inscription a des conséquences : priorité du contrôle de légalité (circulaire du 25 janvier 2012), critère repris dans des textes législatifs. La Cour des comptes a relevé la confidentialité du dispositif.
- **Non vérifié** : la méthode de calcul de SCORE (indicateurs, seuils). À demander en entretien.
- Conséquence pour le projet : l'utilisateur est le pilote national d'un dispositif d'alerte existant. Le modèle doit être jugé contre les règles actuelles (approchées ici par la persistance), sur la précision des listes (une inscription n'est pas anodine), l'anticipation, la stabilité d'une année sur l'autre et la charge de travail par département.

## Décisions

| Date | Décision | Raison | Alternative écartée |
|---|---|---|---|
| 15/12/2026 | app/app.py, .streamlit/config.toml | Refonte orientée décision : onglet « Préparer la campagne » (capacité du réseau → vraies difficultés attendues avec fourchette historique, comparaison au barème expert et à la situation actuelle, mode anticipation, renouvellement, charge par département et par taille) ; fiche commune pour les conseillers (niveau d'alerte, risque « X sur 10 », situation en phrases comparée aux pairs, effet de ciseaux, plafond de 12 ans, points à vérifier issus de SHAP) ; style sobre de type service public sans éléments réservés aux sites officiels de l'État, mention « démonstrateur non officiel » |
| 15/12/2026 | reports/rapport_2_pages.pdf | Mini-rapport de 2 pages : résultats, graphique annuel, tableau comparatif, captures de l'application, mode d'emploi, limites |
| 15/12/2026 | evaluation.py, evaluer.py | Score expert ajouté aux modèles ; le backtesting enregistre les prédictions hors échantillon commune par commune (data/interim/scores_backtest.parquet) |
| 15/12/2026 | src/sante_fi_communes/incertitude.py, scripts/incertitude.py | Création : bootstrap apparié (IC 95 % des métriques moyennes sur les années et des écarts avec LightGBM), recalibrage isotonique en validation temporelle (appris sur les années < T), courbes de calibration et ECE, précision réalisée par niveau d'alerte |
| 15/12/2026 | Ajout d'un « score expert » (barème par points : taux d'épargne brute, capacité de désendettement, fonds de roulement, frais de personnel, dette / recettes, dégradation de l'épargne) comme baseline | GP2A pilote un outil de cotation à règles (SCORE) : il faut battre ce type de règle, pas seulement la persistance. Ce n'est pas SCORE (méthode non publique) mais une reconstitution du type de barème de l'analyse financière | Comparer à la persistance seule |
| 15/12/2026 | Niveaux d'alerte sur probabilité : Alerte ≥ 0,50 ; À surveiller ≥ 0,25 | Lisibles pour le bureau, précision réalisée mesurée par année dans le backtesting | Probabilités brutes |
| 15/12/2026 | Utilisateur principal de l'application : le bureau GP2A (pilotage national) | C'est le commanditaire du stage ; ses décisions : où concentrer l'analyse et l'accompagnement, quels critères d'alerte retenir, quel bilan national présenter | Réseau local, préfectures, élus (risque de stigmatisation) |
| 15/12/2026 | Synthèse : note administrative de 2 pages adressée à GP2A, exportable en Word ou PDF | Livrable demandé par le brief, joignable à la candidature | Onglet de l'application seulement |
| 15/12/2026 | app/app.py | Application Streamlit : classement filtrable (horizon, département, taille, nouvelles entrées), fiche commune (comptes, comparaison à la strate, capacité de désendettement et seuil, SHAP), vue macro (chocs annotés), performance des modèles, import d'une nouvelle année avec contrôle de complétude, méthode et limites. Testée avec AppTest |
| 15/12/2026 | features.py, evaluation.py, evaluer.py | Option --cible durable ; colonne fin_cible_{h}an pour que le découpage n'utilise que des cibles connues à la date de test |
| 15/12/2026 | prediction.py, predire.py | Contributions SHAP par commune enregistrées (data/processed/shap.parquet) ; population de la dernière année (et non de la première) |
| 15/12/2026 | src/sante_fi_communes/prediction.py, scripts/predire.py | Création : modèle final (toutes les cibles connues), prédictions 2026 et 2028 pour toutes les communes, top 100 avec 4 facteurs SHAP lisibles, importance globale ; « non calculable » quand l'épargne brute est négative ou nulle |
| 14/12/2026 | timesfm_zero_shot.py | Conflit OpenMP confirmé (TimesFM passe, puis LightGBM plante dans le même processus) : TimesFM tourne dans un processus séparé (--phase timesfm) qui écrit ses prévisions dans data/interim ; LightGBM dans le processus principal. Même échantillon garanti par la graine fixe |
| 14/12/2026 | evaluation.py, timesfm_zero_shot.py | Plantage (code 139) au chargement de TimesFM : conflit OpenMP présumé entre LightGBM et PyTorch sur macOS. PyTorch importé en premier, LightGBM importé seulement dans entrainer_lgbm |
| 14/12/2026 | Exports filtrés à la source (année, budget, colonnes) pour les prochains téléchargements | 20 fois plus rapide et sans risque de troncature d'un flux d'une heure | Export complet |
| 14/12/2026 | TimesFM 2.5 comme modèle de fondation de référence | Poids sous licence Apache-2.0 ; les poids de TimesFM 3.0 sont sous licence non commerciale, incompatibles avec un outil de production à la DGFiP | TimesFM 3 (testé en comparaison seulement) |
| 14/12/2026 | Cible TimesFM : P(EB < dette / 12) | Équivalence exacte avec la définition (EB < 0 ou dette > 12 × EB) ; TimesFM prévoit des séries, pas des classes | Seuil sur la prévision ponctuelle seule |
| 14/12/2026 | scripts/timesfm_zero_shot.py | Création : TimesFM zero-shot sur un échantillon (2.5 par défaut, 3 en option) ; prévision de l'épargne brute et de la dette, probabilité de difficulté = P(EB < dette / 12) lue sur les quantiles ; comparaison à LightGBM et à la persistance sur le même échantillon ; MAE et sMAPE de la prévision d'EB contre « dernière valeur » |
| 14/12/2026 | scripts/construire_panel.py | Remplacement de 2018 par un export filtré s'il est présent ; contrôle de complétude par année (part d'épargne brute renseignée, alerte sous 95 %) |
| 14/12/2026 | pyproject.toml, uv.lock | Ajout de timesfm[torch] (timesfm 3.0.2, torch 2.15.0) |
| 14/12/2026 | features.py | en_difficulte renvoie « inconnu » (NaN) quand l'épargne brute manque, au lieu de « sain » : sans ce correctif, 2018 apparaissait sans aucune commune en difficulté |
| 14/12/2026 | data.py, features.py | « Tranche revenu par habitant » et « Strate population 2025 » lues en texte puis converties en nombres (valeurs vides dans l'export 2018-2025, signalées par un DtypeWarning) |
| 14/12/2026 | src/sante_fi_communes/evaluation.py, scripts/evaluer.py | Création : découpage temporel sans fuite (assertion t + h <= T), persistance, logistique L2, LightGBM (graine 42), métriques AUC-PR, Brier, P@k et R@k sur toutes les communes et sur les communes saines ; backtesting sur toutes les origines possibles |
| 14/12/2026 | docs/data_manifest.md | Empreinte de l'export 2018-2025 ajoutée |
| 14/12/2026 | scripts/construire_panel.py | Création : construit le panel en une commande ; un panel intermédiaire par fichier brut (reprise possible), panel complet dans data/processed/panel.parquet ; option --recent pour l'export 2018-2025 |
| 14/12/2026 | Seuil de capacité de désendettement : 12 ans | Plafond national de référence des communes, art. 29 de la loi n° 2018-32 du 22/01/2018 (LPFP 2018-2022), vérifié sur Légifrance | 11 ou 13 ans (testés en sensibilité) |
| 14/12/2026 | Le top 100 n'est qu'une liste courte de priorité ; l'évaluation porte aussi sur k = 500 et 1 000, sur l'AUC-PR, et surtout sur les nouvelles entrées en difficulté | En 2017, 4 865 communes (13,9 %) remplissent déjà la définition : un top 100 est trivial pour la persistance | Évaluer seulement sur le top 100 |
| 14/12/2026 | Variables explicatives = ratios regroupés par mécanisme économique, jamais de montants bruts | Éviter que le modèle confonde taille de la commune et risque | Montants bruts |
| 14/12/2026 | Communes fusionnées additionnées sur le périmètre 2025 | Le bureau raisonne sur les communes actuelles ; les montants sont additifs | Modéliser au périmètre historique (limite : une difficulté avant fusion est diluée) |
| 14/12/2026 | Budget principal uniquement | Les ratios officiels sont calculés sur le budget principal ; les budgets annexes (eau, transport…) relèvent d'autres logiques | Comptes consolidés (test de robustesse futur) |
| 14/12/2026 | Seuls les agrégats présents toutes les années servent au modèle | La liste évolue (DETR seulement en 2012 ; TVA et Fonds de soutien aux emprunts à risque absents en 2012) | Tous les agrégats |
| 14/12/2026 | CSV 2018-2025 compressé à la volée (curl | gzip) ; archives jamais décompressées | Disque presque plein ; un an décompressé ≈ 1 Go | Stocker les CSV bruts |

## Constats sur les données

- **Backtesting complet avec le barème expert** (moyennes sur 11 années, 1 an) : AUC-PR situation actuelle 0,29 / barème 0,30 / logistique 0,38 / LightGBM 0,42 ; sur 100 alertes 30 / 46 / 64 / 78 ; sur 500 : 36 / 45 / 61 / 70. À 3 ans, sur 100 alertes : 25 / 32 / 41 / 56. Campagne d'anticipation (communes encore saines, 300 alertes) : environ 125 vraies bascules avec LightGBM (fourchette 101 à 142), 69 avec le barème.
- **Test sur 4 années (prévisions 2021 à 2024, horizon 1 an)** : AUC-PR persistance 0,24, score expert 0,26, logistique 0,33, LightGBM 0,37 ; P@100 0,27 / 0,40 / 0,62 / 0,70. Bootstrap apparié (50 tirages, test) : écart LightGBM − score expert = 0,11 [0,106 ; 0,118], significatif ; LightGBM − logistique = 0,04 [0,035 ; 0,042]. LightGBM est déjà bien calibré (ECE 0,004) : le recalibrage isotonique ne l'améliore pas.
- **Validation externe du pipeline** : nos sommes d'épargne brute des communes (13,45 / 14,65 / 14,21 / 14,62 Md€ de 2022 à 2025), d'épargne nette (7,12 / 8,15 / 7,76 / 8,07) et de dépenses d'investissement hors remboursements (24,91 / 27,25 / 29,85 / 31,78) coïncident avec les annexes du rapport 2026 de l'OFGL (14,63 Md€ d'épargne brute en 2025 ; l'écart de 0,01 correspond aux comptes 2025 encore manquants). Budgets annexes, fusions et encodage sont donc correctement traités.
- **Cible « difficulté durable »** (deux années de suite ; découpage décalé d'un an) : taux de base 4,6 % à 1 an. LightGBM : AUC-PR 0,27 soit 6,0 fois le hasard (contre 3,9 fois pour la cible annuelle) ; P@100 0,59 (12,7 fois le hasard) ; nouvelles entrées 4,2 fois le hasard (contre 3,2). À 3 ans : 3,6 fois (contre 2,4). Le signal est plus net une fois le bruit des franchissements ponctuels retiré : l'hypothèse du bruit est confirmée.
- **Taille des communes et SHAP** : la contribution SHAP de la taille est positive pour les communes de moins de 500 habitants (+0,28 sous 200) et négative au-delà de 2 000 (−0,82 au-delà de 10 000). La volatilité du taux d'épargne brute (écart-type médian 2012-2025) est de 0,122 sous 200 habitants contre 0,033 au-delà de 10 000. Mécanisme probable : petits budgets, une opération ponctuelle fait basculer le ratio. Taux de difficulté 2025 : 16,9 % sous 200 habitants, 7,7 % au-delà de 10 000.
- **Référence statistique naïve probabiliste** (dernière valeur, incertitude tirée des variations passées, sans apprentissage), test de la chaîne sur 1 000 communes et 4 dates par horizon : AUC-PR moyenne à 1 an 0,34 (LightGBM 0,47, situation actuelle 0,31) ; à 3 ans 0,23 (LightGBM 0,28, situation actuelle 0,20). LightGBM gagne aux 4 dates. À vérifier : TimesFM fait-il mieux que cette référence naïve ? Sinon, le modèle de fondation n'apporte rien pour classer le risque.
- **Chaîne hybride testée avec la référence naïve** (3 000 communes, 6 dates) : écart d'AUC-PR quasi nul (+0,0005), attendu puisque la référence naïve n'ajoute aucune information. Le vrai test se fait avec TimesFM.
- **TimesFM 2.5 zero-shot sur 1 000 communes** : à 1 an (2023 → 2024, base 0,108) AUC-PR TimesFM 0,28, LightGBM 0,39, persistance 0,21 ; à 3 ans (2022 → 2025, base 0,118) 0,18 / 0,22 / 0,18. Prévision de l'épargne brute : TimesFM bat « dernière valeur » (1 an : MAE 92 562 € contre 99 991 €, sMAPE 47,7 % contre 54,4 % ; 3 ans : 130 749 € contre 135 490 €). Hypothèse centrale confirmée : le modèle entraîné sur toutes les communes bat le modèle de fondation commune par commune pour classer le risque ; TimesFM reste utile pour prévoir les niveaux.
- **SHAP (modèle final)** : variables les plus influentes à 1 an : capacité de désendettement, taux d'épargne de gestion, taille, taux d'épargne brute, évolution du taux d'épargne brute, part des impôts locaux, part de la DGF, fonds de roulement. Cohérent avec l'analyse financière classique.
- **Premier test TimesFM 2.5 zero-shot** (200 communes, prévision 2023 → 2024, taux de base 0,09) : AUC-PR TimesFM 0,33, LightGBM 0,51, persistance 0,25. Prévision de l'épargne brute 2024 : MAE TimesFM 178 182 € contre 169 631 € pour « dernière valeur », mais sMAPE 44,4 % contre 52,6 %. Échantillon trop petit pour conclure (les P@k n'ont pas de sens sur 200 communes) : à refaire sur 1 000 communes et à 3 ans.
- **Backtesting propre 2012-2025** (moyennes sur 11 années de test à 1 an, 7 à 3 ans) :
  - 1 an, toutes communes (taux de base ≈ 0,11) : AUC-PR persistance 0,29 / logistique 0,38 / LightGBM 0,42 ; P@100 0,30 / 0,64 / 0,78 ; P@500 0,36 / 0,61 / 0,70.
  - 1 an, nouvelles entrées : AUC-PR 0,14 / 0,21 / 0,24 ; P@100 0,27 / 0,41 / 0,48.
  - 3 ans, toutes communes : AUC-PR 0,20 / 0,24 / 0,26 ; P@100 0,25 / 0,41 / 0,56.
  - LightGBM est premier à chaque année de test, y compris 2019 → 2020 (Covid) et 2021 → 2022 (énergie). Les performances baissent à 3 ans, comme attendu.
- **Avertissements bénins** : variables à 3 ans entièrement vides pour les premières origines (imputation ignorée) ; paramètre C de LogisticRegression déprécié (à remplacer par alpha).
- **2018 récupéré par un export filtré** (année 2018, budget principal, 18 colonnes) : 199 Mo bruts en 3 min, contre 5,5 Go en 1 h 13 pour l'export complet. Panel 2012-2025 complet : épargne brute renseignée pour 100 % des communes chaque année.
- **Export 2018-2025 tronqué sur 2018** : 204 465 lignes en 2018 contre environ 2,7 millions pour chaque autre année ; seuls 6 agrégats présents (épargne brute et dette absentes). Le flux du serveur s'est interrompu (ralentissement observé vers 2,1 Go) sans erreur détectable : l'archive gzip reste valide. Leçon : contrôler le nombre de lignes par année, pas seulement l'intégrité du fichier.
- **Panel complet 2012-2025** : 488 127 lignes (commune × exercice), environ 34 870 communes par an ; 2025 : 34 778 (une centaine de comptes 2025 pas encore publiés). Le fichier 2018-2025 (5,5 Go bruts) se traite en 47 s grâce à la lecture par blocs.
- **Troisième différence de format** : dans l'export 2018-2025, « Tranche revenu par habitant » mélange nombres et cases vides (plantage de l'écriture Parquet). Règle retenue : typer explicitement les colonnes à la lecture.
- **Premiers résultats (2012-2017, prévision 2016 → 2017)** : AUC-PR persistance 0,33, logistique 0,43, LightGBM 0,48 (taux de base 0,14) ; P@100 : 0,30 / 0,70 / 0,85. Sur les nouvelles entrées (taux de base 0,09) : AUC-PR 0,17 / 0,24 / 0,27. LightGBM bat nettement la persistance, y compris là où elle ne peut rien.
- **Horizon 3 ans impossible sur 2012-2017 sans fuite** : tester l'origine 2014 exigerait des cibles connues en 2014 pour des origines <= 2011. Il faut les données 2018-2025.
- **La difficulté est instable d'une année sur l'autre** (2016 → 2017) : seules 44 % des communes en difficulté en 2016 le sont encore en 2017, et 9,2 % des communes saines basculent. Environ 7,9 % des communes sont de « nouvelles entrées » chaque année. La persistance est donc une baseline faible, et la cible est bruitée sur une seule année (hypothèse : petites épargnes brutes très volatiles).
- **Taux de base 2017** (définition provisoire) : épargne brute négative 1 840 communes (5,3 %) ; capacité de désendettement > 12 ans 3 025 (8,7 %) ; au total 4 865 sur 34 917 (13,9 %). Taux voisin dans toutes les strates de population (11 à 16 %).
- **Deux formats de livraison** : archives 2012-2017 (décimale virgule, champs entre guillemets, agrégats mal encodés) ; export 2018-2025 (décimale point, BOM en tête, agrégats bien encodés). Mêmes noms pour les 18 colonnes utilisées.
- **Encodage** : la colonne Agrégat des archives est du UTF-8 relu en latin-1 (« DÃ©pÃ´ts » pour « Dépôts ») ; corrigé par encode('latin-1').decode('utf-8').
- **Budgets annexes** plus nombreux que les principaux dans les lignes (M4, M41, M43, M49…).
- **Fusions** : codes 2025 appliqués aux années passées ; 40 424 couples (commune, agrégat) en plusieurs lignes en 2012 ; 34 871 communes en 2012 au périmètre 2025.
- **Fichier trié par agrégat** : les premières lignes ne sont pas un échantillon représentatif.
- **Fichiers indisponibles** : communes_manquantes_2024 et 2025 (le serveur OFGL répond NotFoundResource).

## Modifications

| Date | Fichier | Modification |
|---|---|---|
| 15/12/2026 | src/sante_fi_communes/fondation.py | Création : interface commune aux modèles de fondation (TimesFM 2.5, Chronos-2) et à une référence naïve probabiliste ; risque = P(EB < dette / 12) lu sur les quantiles ; modèle chargé une fois par processus |
| 15/12/2026 | scripts/comparer_fondation.py | Création : modèles de fondation contre LightGBM sur 4 dates par horizon (1 et 3 ans), même échantillon, prévisions en cache |
| 15/12/2026 | scripts/hybride.py | Création : prévisions du modèle de fondation comme variables de LightGBM, 3 000 communes, 6 dates de test |
| 15/12/2026 | tests/test_sante_fi.py | Création : 10 tests (définition de la difficulté, absence de fuite, P@k, lecture des quantiles, complétude du panel) |
| 15/12/2026 | reports/rapport_2_pages.pdf, scripts/construire_note.py | Note de synthèse 2 pages au format IGF (sans logo), section TimesFM ajoutée ; chiffres non calculés retirés |
| 14/12/2026 | src/sante_fi_communes/features.py | Création : calculer_ratios (16 ratios par mécanisme), en_difficulte (EB < 0 ou dette > 12 × EB), construire_table (dynamiques à 1 et 3 ans, cibles à t+1 et t+3, nouvelles entrées ; décalages par jointure sur l'année). Testé sur 2015-2017 |
| 14/12/2026 | (page de suivi) | Chronomètres automatiques selon le statut ; plan réorganisé autour de l'échéance de midi |
| 14/12/2026 | docs/journal.md | Création du journal |
| 14/12/2026 | src/sante_fi_communes/data.py | Création : lire_fichier (blocs, budget principal, montants virgule ou point, BOM, encodage) et construire_panel (pivot, somme des communes fusionnées, population sans double compte). Testé sur deux faux fichiers aux deux formats |
| 14/12/2026 | docs/data_manifest.md | Sources, URL et empreintes SHA-256 des archives 2012-2017 |
| 14/12/2026 | .gitignore | Version commentée : données, environnement, caches, secrets |
| 14/12/2026 | — | Environnement uv (Python 3.12), arborescence, premier commit 0d56208 |

## Point d'étape (15/12, 0 h 30)

Version 1 validée par Oscar : application lancée et fonctionnelle (Chrome ; page blanche sous Safari, connexion WebSocket probablement bloquée).

## Plan du 15/12 au matin (envoi à midi)

1. GitHub : compte, gh auth login, dépôt en ligne (15 min)
2. Rigueur technique : intervalles de confiance par bootstrap (LightGBM contre persistance et TimesFM), courbes de calibration (30 min)
3. TimesFM sur plusieurs origines de test, pas une seule (20 min, en arrière-plan)
4. Application recentrée sur les décisions de GP2A : capacité d'analyse → précision attendue de la liste (« sur 100 alertes, environ 78 se confirment »), niveaux d'alerte (confirmée, à surveiller), évolution depuis l'an dernier, points à vérifier par commune (60 min)
5. Note de 2 pages à GP2A (45 min)
6. README et fiche modèle (45 min)
7. Si le temps le permet : modèle hybride (prévisions TimesFM comme variables de LightGBM) sur un échantillon
8. Envoi avant midi

## Reste à faire (version 1, échéance 15/12 midi)

1. Panel 2012-2017 puis 2018-2025 en Parquet
2. ~~Ratios et cibles à 1 et 3 ans (features.py)~~ fait
2 bis. Bilan macro des finances communales 2012-2025, comparé aux chiffres officiels (30 min)
3. Persistance et LightGBM, validation temporelle, métriques
4. TimesFM 2.5 zero-shot sur un échantillon
5. ~~SHAP, application Streamlit~~ fait
6. Affiner l'application, README et fiche modèle, mise en ligne GitHub, envoi

## Plan du 15/12 après-midi

1. Envoyer la candidature avant 14 h (note PDF + lien GitHub), après commit et push
2. Comparaison des modèles de fondation sur 4 dates par horizon : TimesFM 2.5, Chronos-2, référence naïve (scripts/comparer_fondation.py)
3. Modèle hybride LightGBM + TimesFM (scripts/hybride.py)
4. Intégrer les résultats dans l'application (onglet Fiabilité) et dans la note
5. Préparation de l'entretien : pitch de 2 minutes, questions techniques
