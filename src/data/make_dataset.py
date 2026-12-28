"""Étape 1 : CSV brut -> Parquet nettoyé + rapport de qualité (PySpark).

Usage : python -m src.data.make_dataset [--input chemin.csv] [--sample-fraction 0.1]
"""
import argparse
import json

from pyspark.sql import DataFrame, functions as F

from src import config
from src.spark_session import get_spark


def load_raw(spark, path) -> DataFrame:
    """Lit le CSV en texte, harmonise les noms de colonnes et vérifie leur présence."""
    df = spark.read.csv(str(path), header=True, inferSchema=False)
    for ancien, nouveau in config.COLUMN_ALIASES.items():
        if ancien in df.columns and nouveau not in df.columns:
            df = df.withColumnRenamed(ancien, nouveau)
    absentes = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if absentes:
        raise ValueError(f"Colonnes absentes du CSV : {absentes}. Colonnes trouvées : {df.columns}.")
    return df.select(config.REQUIRED_COLUMNS)


def cast_types(df: DataFrame) -> DataFrame:
    """Convertit les colonnes numériques, la cible et le mois ; nettoie les catégories."""
    numeric = [F.col(c).cast("double").alias(c) for c in config.ALL_NUMERIC]
    entiers = [F.col(c).cast("double").cast("int").alias(c) for c in (config.LABEL_COL, config.MONTH_COL)]
    cats = []
    for c in config.CATEGORICAL_COLS:
        v = F.trim(F.col(c))
        cats.append(F.when(v.isNull() | (v == ""), "unknown").otherwise(v).alias(c))
    return df.select(*entiers, *numeric, *cats)


def negatives_to_null(df: DataFrame) -> DataFrame:
    """Remplace les valeurs négatives qui codent un manquant par des valeurs nulles."""
    remplacees = {c: F.when(F.col(c) >= 0, F.col(c)) for c in config.NEGATIVE_IS_MISSING}
    return df.withColumns(remplacees)


def count_nulls(df: DataFrame) -> dict:
    row = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first()
    return {c: int(v or 0) for c, v in row.asDict().items()}


def add_missing_flags(df: DataFrame, nulls: dict) -> DataFrame:
    """Ajoute un indicateur 0/1 par variable incomplète : l'absence peut être informative.

    L'imputation par la médiane se fait plus tard, dans le Pipeline MLlib, pour que
    la médiane soit calculée sur le jeu d'entraînement uniquement.
    """
    flags = {f"{c}_isnull": F.col(c).isNull().cast("int") for c in config.ALL_NUMERIC if nulls[c] > 0}
    return df.withColumns(flags) if flags else df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(config.RAW_CSV))
    parser.add_argument("--sample-fraction", type=float, default=None,
                        help="Échantillon aléatoire pour un test rapide (ex. 0.1).")
    args = parser.parse_args()

    spark = get_spark("make_dataset")
    raw = load_raw(spark, args.input)
    if args.sample_fraction:
        raw = raw.sample(False, args.sample_fraction, config.SEED)
    n_raw = raw.count()

    typed = negatives_to_null(cast_types(raw))
    typed = typed.filter(F.col(config.LABEL_COL).isin(0, 1) & F.col(config.MONTH_COL).isNotNull())
    n_valid = typed.count()
    dedup = typed.dropDuplicates().cache()
    n_clean = dedup.count()
    nulls = count_nulls(dedup)

    config.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    add_missing_flags(dedup, nulls).write.mode("overwrite").parquet(str(config.CLEAN_PARQUET))

    df = spark.read.parquet(str(config.CLEAN_PARQUET))
    n_fraud = df.filter(F.col(config.LABEL_COL) == 1).count()
    stats = df.select(config.ALL_NUMERIC).summary("count", "mean", "min", "50%", "max").collect()
    report = {
        "n_rows_raw": n_raw,
        "n_invalid_label_or_month": n_raw - n_valid,
        "n_duplicate_rows": n_valid - n_clean,
        "n_rows_clean": n_clean,
        "n_fraud": n_fraud,
        "fraud_rate": n_fraud / n_clean if n_clean else None,
        "missing_pct": {c: round(100 * v / n_clean, 2) for c, v in nulls.items() if v > 0},
        "numeric_summary": {r["summary"]: {c: r[c] for c in config.ALL_NUMERIC} for r in stats},
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "quality_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Lignes brutes : {n_raw}")
    print(f"Lignes dupliquées supprimées : {report['n_duplicate_rows']}")
    print(f"Lignes après nettoyage : {n_clean}")
    print(f"Taux de fraude : {report['fraud_rate']:.4%}")
    print(f"Valeurs manquantes (%) : {report['missing_pct']}")
    print(f"Rapport : {out}")
    spark.stop()


if __name__ == "__main__":
    main()
