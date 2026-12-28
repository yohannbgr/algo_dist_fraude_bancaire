"""Étape 3 : entraînement, réglage et évaluation des modèles (Spark MLlib).

Modèles comparés sur le même jeu de test temporel :
  baseline (classe majoritaire), régression logistique, forêt aléatoire, GBT.

Usage :
  python -m src.models.train_model
  python -m src.models.train_model --models logistic_regression gbt
  python -m src.models.train_model --no-tuning           # sans validation croisée (test rapide)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from src import config
from src.features.build_features import build_preprocessing_stages, feature_columns, feature_names
from src.models.evaluate import baseline_metrics, evaluate_scores, metrics_by_age, recall_at_fprs
from src.spark_session import get_spark

MODEL_NAMES = ["baseline", "logistic_regression", "random_forest", "gbt"]
ROC_FPRS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75]


def add_class_weights(df):
    """Poids inversement proportionnels à la fréquence de chaque classe (équilibrage)."""
    n = df.count()
    n_pos = df.filter(F.col(config.LABEL_COL) == 1).count()
    if n_pos in (0, n):
        raise ValueError("Une seule classe présente dans le jeu d'entraînement.")
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * (n - n_pos))
    weighted = df.withColumn(
        config.WEIGHT_COL,
        F.when(F.col(config.LABEL_COL) == 1, F.lit(w_pos)).otherwise(F.lit(w_neg)),
    )
    return weighted, n, n_pos


def prepare_features(train, test):
    """Ajuste le prétraitement sur le train uniquement, puis l'applique au train et au test."""
    categorical, numeric, constantes = feature_columns(train)
    if constantes:
        print(f"Colonnes constantes écartées : {constantes}")
    prep = Pipeline(stages=build_preprocessing_stages(categorical, numeric)).fit(train)
    keep = [config.LABEL_COL, "features_raw", "features"]
    train_f = prep.transform(train).select(*keep, config.WEIGHT_COL).cache()
    # Le test garde ses variables d'origine pour l'analyse des erreurs
    test_f = prep.transform(test).select(*keep, *config.ALL_NUMERIC).cache()
    return prep, train_f, test_f, feature_names(train_f)


def build_estimators():
    """Estimateurs MLlib et grilles d'hyperparamètres (volontairement petites)."""
    common = dict(labelCol=config.LABEL_COL, weightCol=config.WEIGHT_COL)
    lr = LogisticRegression(featuresCol="features", maxIter=50, **common)
    rf = RandomForestClassifier(featuresCol="features_raw", seed=config.SEED, **common)
    gbt = GBTClassifier(featuresCol="features_raw", seed=config.SEED, **common)
    return {
        "logistic_regression": (
            lr,
            ParamGridBuilder()
            .addGrid(lr.regParam, [0.0, 0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.5])
            .build(),
        ),
        "random_forest": (
            rf,
            ParamGridBuilder()
            .addGrid(rf.numTrees, [50, 100])
            .addGrid(rf.maxDepth, [6, 10])
            .build(),
        ),
        "gbt": (
            gbt,
            ParamGridBuilder().addGrid(gbt.maxIter, [30, 60]).addGrid(gbt.maxDepth, [4, 6]).build(),
        ),
    }


def fit_model(estimator, grid, train_f, tuning_f, tune):
    """Validation croisée sur un échantillon du train, puis réentraînement sur tout le train."""
    info = {"tuning_time_s": 0.0, "best_params": {}}
    if tune:
        evaluator = BinaryClassificationEvaluator(
            labelCol=config.LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderPR"
        )
        cv = CrossValidator(
            estimator=estimator,
            estimatorParamMaps=grid,
            evaluator=evaluator,
            numFolds=config.CV_FOLDS,
            seed=config.SEED,
        )
        t0 = time.perf_counter()
        cv_model = cv.fit(tuning_f)
        info["tuning_time_s"] = time.perf_counter() - t0
        best = int(np.argmax(cv_model.avgMetrics))
        info["best_params"] = {p.name: v for p, v in grid[best].items()}
        info["cv_auc_pr"] = float(cv_model.avgMetrics[best])
        estimator = estimator.copy(grid[best])

    t0 = time.perf_counter()
    model = estimator.fit(train_f)
    info["train_time_s"] = time.perf_counter() - t0
    return model, info


def score_frame(model, test_f):
    return model.transform(test_f).select(
        F.col(config.LABEL_COL).alias("label"),
        vector_to_array("probability")[1].alias("score"),
        F.col("prediction"),
        F.col(config.AGE_COL).alias("age"),
        *config.ALL_NUMERIC,
    )


def error_profile(pred, seuil):
    """Compare le profil moyen des fraudes détectées, des fraudes manquées et des demandes légitimes."""
    groupe = (
        F.when(F.col("label") == 0, "legitime")
        .when(F.col("score") > seuil, "fraude_detectee")
        .otherwise("fraude_manquee")
    )
    rows = (
        pred.groupBy(groupe.alias("groupe"))
        .agg(F.count("*").alias("effectif"), *[F.avg(c).alias(c) for c in config.ALL_NUMERIC])
        .collect()
    )
    table = pd.DataFrame([r.asDict() for r in rows]).set_index("groupe").T
    table.index.name = "variable"
    return table.reset_index()


def importances(model, names):
    """Importance des variables (arbres) ou coefficients (régression logistique)."""
    if hasattr(model, "featureImportances"):
        values = model.featureImportances.toArray()
        table = pd.DataFrame({"feature": names[: len(values)], "importance": values})
    else:
        coefs = model.coefficients.toArray()
        table = pd.DataFrame(
            {"feature": names[: len(coefs)], "importance": np.abs(coefs), "coefficient": coefs}
        )
    return table.sort_values("importance", ascending=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument("--no-tuning", action="store_true")
    parser.add_argument("--tuning-fraction", type=float, default=config.TUNING_SAMPLE_FRACTION)
    args = parser.parse_args()

    spark = get_spark("train_model")
    train = spark.read.parquet(str(config.TRAIN_PARQUET))
    test = spark.read.parquet(str(config.TEST_PARQUET))

    train, n_train, n_pos = add_class_weights(train)
    prep, train_f, test_f, names = prepare_features(train, test)
    tuning_f = (
        train_f.sample(False, args.tuning_fraction, config.SEED)
        if args.tuning_fraction < 1.0
        else train_f
    )
    print(f"Train : {n_train} lignes, {n_pos} fraudes ; {len(names)} variables après encodage")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prep.write().overwrite().save(str(config.MODELS_DIR / "preprocessing"))

    estimators = build_estimators()
    results, ages, roc = [], [], []
    for name in args.models:
        print(f"--- {name}")
        if name == "baseline":
            majority = 1 if n_pos > n_train / 2 else 0
            labels = test_f.select(F.col(config.LABEL_COL).alias("label"))
            row = baseline_metrics(labels, majority, config.FPR_TARGET)
            row.update(train_time_s=0.0, tuning_time_s=0.0, best_params="{}")
        else:
            estimator, grid = estimators[name]
            model, info = fit_model(estimator, grid, train_f, tuning_f, not args.no_tuning)
            pred = score_frame(model, test_f).cache()
            row = evaluate_scores(pred, config.FPR_TARGET)
            seuil = row["threshold_at_fpr"]
            ages += [{"model": name, **g} for g in metrics_by_age(pred, seuil, config.AGE_THRESHOLD)]
            roc += [
                {"model": name, "fpr": f, "recall": rec}
                for f, (rec, _) in zip(ROC_FPRS, recall_at_fprs(pred, ROC_FPRS))
            ]
            error_profile(pred, seuil).to_csv(config.RESULTS_DIR / f"error_profile_{name}.csv", index=False)
            pred.unpersist()
            row.update(
                train_time_s=info["train_time_s"],
                tuning_time_s=info["tuning_time_s"],
                best_params=json.dumps(info["best_params"], default=str),
            )
            if "cv_auc_pr" in info:
                row["cv_auc_pr"] = info["cv_auc_pr"]
            importances(model, names).to_csv(
                config.RESULTS_DIR / f"feature_importances_{name}.csv", index=False
            )
            model.write().overwrite().save(str(config.MODELS_DIR / name))
        row["model"] = name
        results.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    first = ["model", "auc_pr", "recall_at_fpr", "auc_roc", "precision", "recall", "f1", "accuracy"]
    table = pd.DataFrame(results)
    table = table[first + [c for c in table.columns if c not in first]]
    if ages:
        pd.DataFrame(ages).to_csv(config.RESULTS_DIR / "metrics_by_age.csv", index=False)
        pd.DataFrame(roc).to_csv(config.RESULTS_DIR / "roc_points.csv", index=False)
    out = config.RESULTS_DIR / "metrics.csv"
    table.to_csv(out, index=False)
    print(table[["model", "recall_at_fpr", "auc_pr", "auc_roc", "precision", "f1", "train_time_s"]].round(4).to_string(index=False))
    print(f"Résultats : {out}")
    spark.stop()


if __name__ == "__main__":
    main()
