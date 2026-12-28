"""Création de la session Spark (mode local, tous les coeurs disponibles)."""
from pyspark.sql import SparkSession

from src import config


def get_spark(app_name: str = "projet_fraude") -> SparkSession:
    spark = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.driver.memory", config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(config.SHUFFLE_PARTITIONS))
        .config("spark.sql.session.timeZone", "UTC")
        # Conversions invalides -> null (comportement attendu pour le nettoyage)
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
