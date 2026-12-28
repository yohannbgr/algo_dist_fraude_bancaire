"""Étape 2 : variables explicatives et découpage temporel train / test (PySpark).

Usage : python -m src.features.build_features [--last-train-month 5]
"""
import argparse
import json

from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, functions as F

from src import config
from src.spark_session import get_spark

DERIVED_COLS = ["velocity_ratio_6h_4w", "log_days_since_request", "log_zip_count_4w"]


def add_derived_features(df: DataFrame) -> DataFrame:
    """Accélération récente des demandes et passage au log des variables très étalées."""
    return df.withColumns(
        {
            "velocity_ratio_6h_4w": F.when(
                F.col("velocity_4w") > 0, F.col("velocity_6h") / F.col("velocity_4w")
            ),
            "log_days_since_request": F.log1p(F.greatest(F.col("days_since_request"), F.lit(0.0))),
            "log_zip_count_4w": F.log1p(F.greatest(F.col("zip_count_4w"), F.lit(0.0))),
        }
    )


def temporal_split(df: DataFrame, last_train_month: int):
    """Premiers mois pour l'entraînement, derniers mois pour le test (découpage de l'article)."""
    month = F.col(config.MONTH_COL)
    return df.filter(month <= last_train_month), df.filter(month > last_train_month)


def feature_columns(train: DataFrame):
    """Retourne (catégorielles, numériques, constantes écartées), d'après le train uniquement."""
    flags = [c for c in train.columns if c.endswith("_isnull")]
    numeric = config.ALL_NUMERIC + DERIVED_COLS + flags
    bornes = train.agg(
        *[F.min(c).alias(f"{c}__min") for c in numeric], *[F.max(c).alias(f"{c}__max") for c in numeric]
    ).first()
    constantes = [c for c in numeric if bornes[f"{c}__min"] == bornes[f"{c}__max"]]
    return config.CATEGORICAL_COLS, [c for c in numeric if c not in constantes], constantes


def build_preprocessing_stages(categorical, numeric):
    """Étapes MLlib : imputation par la médiane, indexation, one-hot, assemblage, standardisation.

    Deux vecteurs sont produits :
      - features_raw : non standardisé (forêt aléatoire, GBT),
      - features     : standardisé (régression logistique).
    """
    a_imputer = [c for c in numeric if not c.endswith("_isnull")]
    flags = [c for c in numeric if c.endswith("_isnull")]
    imputer = Imputer(strategy="median", inputCols=a_imputer, outputCols=[f"{c}_imp" for c in a_imputer])
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in categorical
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in categorical], outputCols=[f"{c}_ohe" for c in categorical]
    )
    assembler = VectorAssembler(
        inputCols=[f"{c}_ohe" for c in categorical] + [f"{c}_imp" for c in a_imputer] + flags,
        outputCol="features_raw",
    )
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=False, withStd=True)
    return [imputer, *indexers, encoder, assembler, scaler]


def feature_names(df: DataFrame, column: str = "features_raw"):
    """Noms des composantes du vecteur, lus dans les métadonnées de la colonne."""
    attrs = df.schema[column].metadata.get("ml_attr", {}).get("attrs", {})
    pairs = [(a["idx"], a["name"]) for group in attrs.values() for a in group]
    return [name.replace("_imp", "").replace("_ohe_", " = ") for _, name in sorted(pairs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last-train-month", type=int, default=config.LAST_TRAIN_MONTH)
    args = parser.parse_args()

    spark = get_spark("build_features")
    df = add_derived_features(spark.read.parquet(str(config.CLEAN_PARQUET)))
    train, test = temporal_split(df, args.last_train_month)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train.write.mode("overwrite").parquet(str(config.TRAIN_PARQUET))
    test.write.mode("overwrite").parquet(str(config.TEST_PARQUET))

    report = {}
    for name, path in (("train", config.TRAIN_PARQUET), ("test", config.TEST_PARQUET)):
        rows = (
            spark.read.parquet(str(path))
            .groupBy(config.MONTH_COL)
            .agg(F.count("*").alias("n"), F.sum(config.LABEL_COL).alias("f"))
            .orderBy(config.MONTH_COL)
            .collect()
        )
        n, f = sum(r["n"] for r in rows), sum(r["f"] for r in rows)
        report[name] = {
            "months": [r[config.MONTH_COL] for r in rows],
            "n_rows": n,
            "n_fraud": f,
            "fraud_rate": f / n if n else None,
            "fraud_rate_by_month": {r[config.MONTH_COL]: round(r["f"] / r["n"], 5) for r in rows},
        }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "split_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
