# Détection de fraude à l'ouverture de compte bancaire avec PySpark

Projet du cours Algorithmes pour le Big Data (Master Informatique et Big Data, Université Paris 8).
Yohann Bogaert, Bademba Sangare.

## Contexte et objectif

Repérer les demandes d'ouverture de compte frauduleuses sans bloquer trop de vrais clients.
Il s'agit d'une classification binaire très déséquilibrée : environ 1 % des demandes sont frauduleuses.

- Indicateur principal : rappel à 5 % de faux positifs, c'est-à-dire la part de fraudes détectées quand
  5 % des demandes légitimes sont bloquées à tort. C'est l'indicateur de l'article qui présente les données.
- Indicateurs complémentaires : AUC-PR, AUC-ROC, précision, F1-score, temps d'entraînement.
- Méthodes comparées : baseline (classe majoritaire), régression logistique, forêt aléatoire, GBT (Spark MLlib).

## Données

- Source : suite Bank Account Fraud (Feedzai, NeurIPS 2022), fichier `Base.csv`
  https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022
- Volume : 1 million de demandes sur 8 mois, 32 colonnes. Cible : `fraud_bool`.
- Nature : données synthétiques, générées par un CTGAN entraîné sur de vraies demandes anonymisées.
- Valeurs manquantes : codées par des valeurs négatives dans six colonnes (voir `NEGATIVE_IS_MISSING` dans `src/config.py`).
- Documentation (article et fiche technique) : https://github.com/feedzai/bank-account-fraud

## Structure du projet (modèle Cookiecutter Data Science)

```
├── README.md, requirements.txt, Makefile
├── data/
│   ├── raw/                  Base.csv (non versionné)
│   ├── interim/              Parquet nettoyé
│   └── processed/            train.parquet et test.parquet
├── models/                   prétraitement et modèles MLlib entraînés
├── notebooks/01_exploration.ipynb     découverte du CSV brut (à lancer en premier)
├── reports/figures/          graphiques
├── reports/results/          métriques et analyses (CSV, JSON)
├── src/
│   ├── config.py                      chemins, colonnes, paramètres
│   ├── spark_session.py               session Spark locale
│   ├── data/make_dataset.py           CSV -> Parquet nettoyé + rapport qualité
│   ├── features/build_features.py     variables dérivées, découpage temporel, Pipeline MLlib
│   ├── models/train_model.py          entraînement, validation croisée, analyses
│   ├── models/evaluate.py             indicateurs
│   └── visualization/visualize.py     figures
└── tests/make_fake_csv.py    faux Base.csv pour un essai sans données
```

## Installation

Prérequis : Python 3.10 ou plus, Java 17 ou plus.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Relancer le projet

Déposer `Base.csv` dans `data/raw/`, puis, depuis la racine :

```bash
export SPARK_DRIVER_MEMORY=3g               # à adapter à la mémoire disponible
jupyter lab notebooks/01_exploration.ipynb  # 1. découvrir les données
make all                                    # 2. pipeline complet
```

| Commande | Rôle | Sortie principale |
|---|---|---|
| `make data` | Nettoyage, Parquet | `quality_report.json` |
| `make features` | Variables dérivées, découpage temporel | `split_report.json` |
| `make train` | Validation croisée, entraînement, évaluation | `metrics.csv`, `roc_points.csv`, `metrics_by_age.csv`, `error_profile_*.csv`, `feature_importances_*.csv` |
| `make figures` | Graphiques | `reports/figures/` |
| `make demo` | Essai sur un faux fichier (résultats sans signification) | `demo_run/` |

## Choix méthodologiques

- Découpage temporel : mois 0 à 5 pour l'entraînement, mois 6 et 7 pour le test, comme dans l'article.
  Le mois n'est pas une variable explicative.
- Valeurs manquantes : un indicateur de présence par variable, puis imputation par la médiane du jeu d'entraînement.
- Prétraitement (imputation, encodage, standardisation) dans un Pipeline MLlib ajusté sur le jeu d'entraînement.
  Il est ajusté une seule fois avant la validation croisée, pour limiter le temps de calcul.
- Déséquilibre : poids de classe inversement proportionnels aux fréquences (`weightCol`).
- Hyperparamètres : `CrossValidator` (3 plis, AUC-PR) sur 30 % du jeu d'entraînement, puis réentraînement sur sa totalité.
- Précision, rappel, F1 et matrice de confusion sont calculés au seuil qui donne 5 % de faux positifs.
  Ce seuil est lu sur le jeu de test, comme dans l'article. En production, il serait fixé sur des données antérieures.
- Baseline : AUC et rappel à 5 % de faux positifs sont les valeurs théoriques d'un score constant (hasard).
- pandas ne sert qu'à l'exploration d'un échantillon et à la mise en forme de tableaux déjà agrégés par Spark.

## Résultats

Jeu de test : 205 011 demandes (mois 6 et 7), dont 2 878 fraudes. Précision et F1 au seuil de 5 % de faux positifs.

| Modèle | Rappel à 5 % de faux positifs | AUC-PR | AUC-ROC | F1 | Entraînement (s) |
|---|---|---|---|---|---|
| Baseline | 5,0 % | 0,014 | 0,500 | 0 | - |
| Régression logistique | 50,9 % | 0,163 | 0,883 | 0,203 | 13 |
| Forêt aléatoire | 48,2 % | 0,144 | 0,872 | 0,193 | 223 |
| **GBT (retenu)** | **52,2 %** | **0,176** | **0,889** | **0,207** | 69 |

Analyse complète dans `reports/Rapport_Projet_BigData.pdf`.
