# TP7 — Suivi des expériences avec MLflow et versionnement des données avec DVC

* **Module :** Développement et déploiement d’applications intelligentes
* **Enseignante :** Pr. Soukaina Gouraguine
* **Année universitaire :** 2026 – 2027
* **Projet :** `TP7_HousePrice_AI`

## Présentation

Ce dépôt met en œuvre un flux MLOps reproductible pour l'estimation des prix de logements au Maroc (`price_mad`) à partir de caractéristiques immobilières (`area_m2`, `bedrooms`, `bathrooms`, `age_years`, `distance_center_km`, `neighborhood`) en combinant :
* **MLflow** : suivi des expérimentations (`HousePrice-AI`), comparaison des hyperparamètres/métriques (`mae_mad`, `rmse_mad`, `r2`) et gestion du modèle de référence via le *Model Registry* (`HousePriceRegressor` v1, alias `@champion`).
* **DVC** : versionnement des jeux de données (`data/raw/house_prices.csv.dvc`), restauration déterministe entre versions (`v1` et `v2`) et exécution automatisée du pipeline (`dvc.yaml`, `dvc.lock`).
* **Git** : contrôle de version du code source, des hyperparamètres et des métadonnées de pipeline.

## Structure du dépôt

```text
TP7_HousePrice_AI/
├── data/
│   └── raw/
│       └── house_prices.csv.dvc   # Pointeur DVC vers le jeu de données versionné
├── metrics/
│   └── metrics.json               # Métriques et Run ID du dernier entraînement DVC
├── src/
│   ├── train.py                   # Entraînement et journalisation MLflow
│   ├── register_champion.py       # Sélection et enregistrement du modèle champion
│   └── modify_dataset.py          # Simulation de mise à jour du dataset (+5 %)
├── dvc.yaml                       # Définition du pipeline DVC (étape train)
├── dvc.lock                       # Verrouillage des empreintes MD5, paramètres et sorties
├── params.yaml                    # Hyperparamètres du modèle
└── requirements.txt               # Dépendances Python
