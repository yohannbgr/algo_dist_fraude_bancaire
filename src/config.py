"""Configuration centrale du projet : chemins, colonnes et paramètres.

Les colonnes sont celles du fichier Base.csv de la suite Bank Account Fraud
(Feedzai, NeurIPS 2022), décrites dans la fiche technique du jeu de données.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# FRAUD_WORKDIR permet de rediriger data/, models/ et reports/ (utilisé par `make demo`).
WORKDIR = Path(os.environ.get("FRAUD_WORKDIR", PROJECT_ROOT))

# Chemins
DATA_RAW = WORKDIR / "data" / "raw"
DATA_INTERIM = WORKDIR / "data" / "interim"
DATA_PROCESSED = WORKDIR / "data" / "processed"
MODELS_DIR = WORKDIR / "models"
FIGURES_DIR = WORKDIR / "reports" / "figures"
RESULTS_DIR = WORKDIR / "reports" / "results"

RAW_CSV = DATA_RAW / "Base.csv"
CLEAN_PARQUET = DATA_INTERIM / "applications_clean.parquet"
TRAIN_PARQUET = DATA_PROCESSED / "train.parquet"
TEST_PARQUET = DATA_PROCESSED / "test.parquet"

# Colonnes
LABEL_COL = "fraud_bool"
MONTH_COL = "month"  # sert au découpage temporel, jamais utilisée comme variable explicative
AGE_COL = "customer_age"
WEIGHT_COL = "class_weight"

CATEGORICAL_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
BINARY_COLS = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]
# Dans ces colonnes, une valeur négative signifie "manquant" (fiche technique, question 7).
# credit_risk_score et velocity_6h peuvent être négatifs sans être manquants.
NEGATIVE_IS_MISSING = [
    "prev_address_months_count",
    "current_address_months_count",
    "intended_balcon_amount",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
NUMERIC_COLS = [
    "income",
    "name_email_similarity",
    "customer_age",
    "days_since_request",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "proposed_credit_limit",
    "device_fraud_count",
] + NEGATIVE_IS_MISSING
# La fiche technique nomme cette colonne sans le suffixe _8w : les deux noms sont acceptés.
COLUMN_ALIASES = {"device_distinct_emails": "device_distinct_emails_8w"}

ALL_NUMERIC = NUMERIC_COLS + BINARY_COLS
REQUIRED_COLUMNS = [LABEL_COL, MONTH_COL] + ALL_NUMERIC + CATEGORICAL_COLS

# Paramètres expérimentaux
SEED = 42
LAST_TRAIN_MONTH = 5          # mois 0 à 5 : entraînement ; mois 6 et 7 : test (découpage de l'article)
TUNING_SAMPLE_FRACTION = 0.3  # fraction du train utilisée pour la validation croisée
CV_FOLDS = 3
FPR_TARGET = 0.05             # indicateur principal : rappel à 5 % de faux positifs
AGE_THRESHOLD = 50            # groupes d'âge de l'article pour l'analyse d'équité

# Spark
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "3g")
SHUFFLE_PARTITIONS = int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
