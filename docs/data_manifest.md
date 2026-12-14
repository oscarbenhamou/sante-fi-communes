# Manifest des données brutes

Source : OFGL, « Comptes des communes 2018-2025 », data.gouv.fr
https://www.data.gouv.fr/datasets/comptes-des-communes-2018-2025

Téléchargement : 14 décembre 2026 (export 2018-2025 : 937 Mo compressés, 5,5 Go bruts, 1 h 13 de téléchargement, intégrité vérifiée par gzip -t). Fichiers stockés dans `data/raw/` (non versionnés).
Les archives annuelles ne sont jamais décompressées : pandas les lit directement.
Le fichier 2018-2025 est compressé pendant le téléchargement :
`curl -fL <URL> | gzip > data/raw/ofgl-base-communes.csv.gz`

| Fichier | URL de téléchargement | SHA-256 |
|---|---|---|
| ofgl_base_communes_2012_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/86729752-2657-47ad-b1d3-761130dd1c00 | 7b7ed641a86e03343292e01e84071f168aa70640b5ffed1a03f158470e53db82 |
| ofgl_base_communes_2013_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/5d974a5a-a00d-4b0d-aa76-5328a14c0738 | 29a6229aaf74e4414ee8d16107571c6468b06376eab80589760f59457e62e4e3 |
| ofgl_base_communes_2014_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/238d7417-d390-4540-84eb-46593f32e687 | 9251774c95f360a23cacf0b178132c3adccd2b702e1aa71bbcc5060e11104db8 |
| ofgl_base_communes_2015_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/6c1b61b2-65bd-4037-a234-7a93da4bc6c4 | 9c5eb5b584a0bdbf72f26bdb38adb87e47ee2806cc5e89e9391b8cd84ed2e86c |
| ofgl_base_communes_2016_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/562a8d3b-ff94-4797-b16a-6f031c95445a | 362176ecad75695d6d759be5e4013a8612e841fc982b21f521788abd2524a720 |
| ofgl_base_communes_2017_pj.zip | https://www.data.gouv.fr/api/1/datasets/r/34133b30-05f6-4089-a286-549a45af6490 | 48872a25225c66e73d623124538330ea8bf9951006dffd6d5f111354a2b6fadb |
| ofgl-base-communes.csv.gz (2018-2025) | https://www.data.gouv.fr/api/1/datasets/r/7701d6a6-97e4-4938-9c38-a852cb14cfba | d32394b9e6e3345f0dbcba56017e2f43be2897e76cbd880e5f32ed4c295d3ca9 |
| ofgl-base-communes-2018.csv.gz (2018, budget principal, 18 colonnes) | https://data.ofgl.fr/api/explore/v2.1/catalog/datasets/ofgl-base-communes/exports/csv?use_labels=true&select=exer,com_code,com_name,insee,dep_code,reg_code,outre_mer,type_de_budget,nomen,agregat,montant,ptot,tranche_population,rural,montagne,touristique,tranche_revenu_imposable_par_habitant,qpv&refine=exer:2018&refine=type_de_budget:Budget%20principal | 4119451b2a36b7f1cdbdbeeeff3dbb00b48b6cac001ddf6f63cac2b73008257f |

L'export complet est tronqué sur 2018 (204 465 lignes au lieu d'environ 2,7 millions) : l'année 2018 provient de l'export filtré ci-dessus (199 Mo bruts, 3 min).

Liste des agrégats : https://data.ofgl.fr/pages/methodologie-agregats-jeux-donnees/?jeu_donnees=ofgl-base-communes

## Fichiers annoncés mais indisponibles

`communes_manquantes_2024.csv` et `communes_manquantes_2025.csv` : le serveur de l'OFGL
répond « NotFoundResource » (vérifié le 14/12/2026). Les communes manquantes seront
identifiées directement en comparant les années dans les données.
