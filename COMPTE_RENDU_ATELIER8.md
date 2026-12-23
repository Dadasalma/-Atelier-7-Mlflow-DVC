# Compte rendu – Atelier 8 : Intégrer un LLM local dans une application intelligente (HousePrice_AI)

- **Module :** Développement et déploiement d'applications intelligentes (Pr. Soukaina Gouraguine, 2026–2027)
- **Projet :** `HousePrice_AI` (`C:\Users\HP\Downloads\TP7_HousePrice_AI\TP7_HousePrice_AI`)
- **Modèle local / Pipeline ML :** `qwen2.5:1.5b` via Ollama (`http://localhost:11434`) + `models/model.joblib` (`sklearn.pipeline.Pipeline`, colonnes `['area_m2', 'bedrooms', 'bathrooms', 'age_years', 'distance_center_km', 'neighborhood']`)

---

## 1. Installation et vérification de l'environnement

- Environnement virtuel `.venv` activé sous PowerShell avec `requests` (2.34.2), `pydantic` (2.14.4), `pandas` (3.1.2) et `joblib` (1.6.0) installés et ajoutés à `requirements.txt`.
- Modèle `qwen2.5:1.5b` (986 MB) vérifié via `ollama list` (avec `llama3.2:latest` également présent).
- Pipeline ML vérifié dans `models/model.joblib` (`132 723` octets).

> *[Capture à insérer : `ollama list` et vérification de `models/model.joblib`]*

---

## 2. Étapes 1 à 4 – Mise en œuvre

- **Étape 1 (`app/llm_test.py`) :** Requête HTTP `POST` vers `http://localhost:11434/api/chat` (`stream=False`) avec `qwen2.5:1.5b` retournant une définition en une phrase.
- **Étape 2 (`app/nlp.py`) :** Extraction structurée au format JSON (`format="json"`, `temperature=0`) avec consigne explicite de ne pas inventer les valeurs absentes (`null`).
- **Étape 3 (`app/schemas.py`) :** Définition de `HouseFeatures` (`extra="forbid"`, `area_m2 > 0`, `0 <= bedrooms <= 20`, `0 <= bathrooms <= 20`, `0 <= age_years <= 200`, `distance_center_km >= 0`, `neighborhood: str | None`) et validation via `model_validate_json` / `model_validate`.
- **Étape 4 (`app/main.py`) :** Chargement de `models/model.joblib`, vérification des champs `None` avant prédiction, construction d'un `DataFrame` sur `REQUIRED_FIELDS` et affichage du prix estimé en `MAD`.

> *[Capture à insérer : exécution complète de `python -m app.main` et prédiction finale en MAD]*

---

## 3. Étape 5 – Expérimentations

### Exercice 1 – Formulations A vs B (`temperature=0`)

- **Formulation A :** `"Maison à Maarif, 120 m², 3 chambres, 2 salles de bain, 10 ans, à 5,5 km du centre."`
  - **Temps :** `6.53 s`
  - **Extrait :** `{'area_m2': 120.0, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 10.0, 'distance_center_km': 5.5, 'neighborhood': 'Maarif'}`
  - **Résultat :** `1,603,636.52 MAD`
- **Formulation B :** `"Je souhaite acheter à Maarif une maison de 120 mètres carrés, comprenant trois chambres et deux salles de bain. Elle a dix ans et se situe à cinq kilomètres et demi du centre."`
  - **Temps :** `4.16 s`
  - **Extrait :** `{'area_m2': 120.0, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 10.0, 'distance_center_km': 0.5, 'neighborhood': None}`
  - **Résultat :** Prédiction annulée (`neighborhood` manquant) ; de plus, `"cinq kilomètres et demi"` a été interprété à tort comme `0.5` au lieu de `5.5`.
- **Analyse :** Les deux formulations ne produisent pas les mêmes valeurs : le passage de chiffres/décimales à des nombres écrits en toutes lettres (`cinq kilomètres et demi`) et une syntaxe plus longue ont provoqué une erreur sur `distance_center_km` (`0.5`) et l'omission de `neighborhood`.

### Exercice 2 – Informations manquantes

- **Cas 1 :** `"Je cherche un appartement de 90 m² avec deux chambres à Casablanca."` (`3.92 s`)
  - **Extrait :** `{'area_m2': 90.0, 'bedrooms': 2, 'bathrooms': None, 'age_years': None, 'distance_center_km': None, 'neighborhood': None}`
  - **Champs manquants :** `bathrooms`, `age_years`, `distance_center_km`, `neighborhood` -> prédiction bloquée.
- **Cas 2 :** `"Je cherche une grande maison familiale dans un quartier calme."` (`3.99 s`)
  - **Extrait :** `{'area_m2': None, 'bedrooms': None, 'bathrooms': None, 'age_years': None, 'distance_center_km': None, 'neighborhood': 'un quartier calme'}`
  - **Champs manquants :** `area_m2`, `bedrooms`, `bathrooms`, `age_years`, `distance_center_km` -> prédiction bloquée.
- **Analyse :** L'application ne doit pas lancer la prédiction lorsqu'il manque des variables requises par le pipeline ML (`None`), afin d'éviter des erreurs ou des imputations non maîtrisées.

### Exercice 3 – Données incohérentes (valeurs négatives)

- `area_m2 = -50` -> Rejeté à l'étape **Pydantic** (`ValidationError` : `Input should be greater than 0`).
- `bedrooms = -2` -> Rejeté à l'étape **Pydantic** (`ValidationError` : `Input should be greater than or equal to 0`).
- `distance_center_km = -3` -> Rejeté à l'étape **Pydantic** (`ValidationError` : `Input should be greater than or equal to 0`).

### Exercice 4 – Température (`temperature=1`, 5 essais)

| Essai | Température | Extraction identique ? | Temps (s) | Observation |
| :---: | :---: | :---: | :---: | :--- |
| 1 | 1 | Oui (référence) | 4.57 | `area_m2=120.0, bedrooms=3, bathrooms=2, age_years=10.0, distance_center_km=5.5, neighborhood='Maarif'` |
| 2 | 1 | Oui | 4.18 | Extraction identique à l'essai 1 |
| 3 | 1 | Oui | 4.21 | Extraction identique à l'essai 1 |
| 4 | 1 | Oui | 4.16 | Extraction identique à l'essai 1 |
| 5 | 1 | Non | 4.06 | Dérive : `neighborhood` devient `None` (`distance_center_km` reste `5.5`) |

---

## 4. Étape 6 – Tests de validation globaux

1. **Description complète :** Extraction des 6 champs et affichage de la prédiction en `MAD` (`1,603,636.52 MAD` sur l'exemple Maarif).
2. **Description incomplète :** Champs manquants listés (`None`) et arrêt avant `model.predict`.
3. **Valeur impossible :** Rejet immédiat par Pydantic (`ValidationError`).
4. **Ollama arrêté :** *[Compléter avec le résultat observé lorsque le service Ollama est arrêté : `Impossible de traiter la demande : ...`]*

---

## 5. Réponses aux questions (1 à 20)

1. **Rôle d'Ollama :** Télécharger, héberger et exécuter localement des modèles de langage (LLM) et exposer une API HTTP locale.
2. **À quoi sert `http://localhost:11434` :** C'est l'adresse et le port par défaut du serveur local Ollama recevant les requêtes HTTP (comme `/api/chat`).
3. **Différence entre message envoyé et réponse reçue :** Le message envoyé est l'entrée (`role: "user"`, consigne + texte utilisateur) ; la réponse reçue est l'objet JSON retourné par Ollama contenant notamment `message.content` (le texte généré par le modèle).
4. **Pourquoi demander un JSON plutôt qu'une phrase :** Un JSON structure les données en paires clé-valeur faciles à analyser et valider automatiquement en Python, contrairement à une phrase libre.
5. **Pourquoi demander de ne pas inventer les valeurs absentes :** Pour éviter les hallucinations qui fausseraient les caractéristiques du logement et la prédiction du prix.
6. **Si la surface ou le quartier manque :** L'application doit renseigner `null` (`None`), signaler les champs manquants et bloquer l'appel au modèle ML tant que la description n'est pas complétée.
7. **JSON syntaxiquement valide = forcément correct :** Non, un JSON peut être bien formé tout en contenant une mauvaise valeur extraite (ex. `0.5` au lieu de `5.5`), une valeur irréaliste ou `null`.
8. **Ce que vérifie / ne vérifie pas Pydantic :** Il vérifie les types, la présence/interdiction de champs (`extra="forbid"`) et les bornes numériques (`gt`, `ge`, `le`) ; il ne vérifie pas la réalité du bien ni la fidélité sémantique au texte (ex. `'un quartier calme'` est accepté comme `str`).
9. **Pourquoi traiter les valeurs manquantes avant la prédiction :** Pour éviter des erreurs d'exécution ou des prédictions trompeuses sur des données incomplètes.
10. **Composant qui comprend la phrase :** Le LLM local (`qwen2.5:1.5b` via Ollama).
11. **Composant qui estime le prix :** Le modèle de régression entraîné dans l'Atelier 7 (`models/model.joblib`).
12. **Pourquoi garder les mêmes variables qu'à l'entraînement :** Le pipeline ML attend des noms, types et structures de colonnes identiques à ceux vus lors de l'apprentissage pour appliquer le prétraitement et prédire correctement.
13. **LLM vs modèle ML de prédiction numérique :** Le LLM traite et génère du langage/texte, tandis qu'un modèle ML tabulaire/de régression apprend une fonction mathématique entre variables explicatives et une cible numérique (le prix en `MAD`).
14. **Pourquoi utiliser JSON pour la réponse du LLM :** Pour obtenir une sortie exploitable par programme (`model_validate_json`) sans parseur fragile de texte naturel.
15. **Pourquoi valider avec Pydantic :** Pour filtrer les types invalides, champs inattendus et valeurs hors bornes avant d'alimenter le modèle ML.
16. **Donnée acceptée par Pydantic = forcément correcte :** Non ; Pydantic contrôle la conformité syntaxique et aux contraintes déclarées, pas la véracité factuelle ni la justesse de l'extraction NLP.
17. **Rôle d'Ollama dans l'architecture :** Faire tourner le LLM en local et servir d'interface HTTP entre le code Python (`app/nlp.py`) et les poids du modèle.
18. **Pourquoi mêmes variables qu'à l'entraînement :** Tout écart de nom ou d'absence de colonne casse le transformateur/pipeline ou dégrade la prédiction.
19. **Risques si le LLM invente une caractéristique :** Une valeur inventée modifie artificiellement le prix estimé et donne une fausse assurance sur la fiabilité de l'estimation.
20. **Intérêt et limites d'un LLM local :** Intérêt : pas de clé API externe, pas d'envoi des requêtes vers un cloud tiers, exécution hors ligne après téléchargement. Limites : consommation RAM/disque, latence plus élevée sans GPU, et capacité d'extraction parfois inférieure à un modèle plus gros sur des formulations ambiguës.

- **Ollama arr?t? (v?rifi?) :** `Impossible de traiter la demande : HTTPConnectionPool(host='localhost', port=11434): Max retries exceeded with url: /api/chat (Caused by NewConnectionError("[WinError 10061] Aucune connexion n?a pu ?tre ?tablie car l?ordinateur cible l?a express?ment refus?e"))`
