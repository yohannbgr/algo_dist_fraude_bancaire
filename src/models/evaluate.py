"""Indicateurs de performance pour une classification binaire très déséquilibrée.

Un DataFrame de prédictions doit contenir :
  label      : 0 / 1 (réel)
  score      : score continu de fraude (probabilité de la classe 1)
  prediction : classe prédite avec le seuil par défaut du modèle
"""
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import DataFrame, functions as F


def confusion_metrics(pred: DataFrame) -> dict:
    """Matrice de confusion et indicateurs dérivés pour la classe fraude."""
    tp = fp = fn = tn = 0
    for row in pred.groupBy("label", "prediction").count().collect():
        y, p, n = int(row["label"]), int(row["prediction"]), int(row["count"])
        if y == 1 and p == 1:
            tp = n
        elif y == 0 and p == 1:
            fp = n
        elif y == 1 and p == 0:
            fn = n
        else:
            tn = n
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def recall_at_fprs(pred: DataFrame, fprs: list) -> list:
    """Rappel pour chaque taux de faux positifs demandé. Retourne [(rappel, seuil), ...].

    Quand plusieurs demandes ont exactement le score du seuil (ex aequo), le rappel est
    interpolé linéairement, comme sur une courbe ROC. Sans cela, un modèle aux scores
    très groupés obtiendrait à tort un rappel nul.
    """
    neg = pred.filter(F.col("label") == 0)
    seuils = neg.approxQuantile("score", [1.0 - f for f in fprs], 1e-4)
    aggs = []
    for i, s in enumerate(seuils):
        aggs.append(F.avg((F.col("score") > s).cast("double")).alias(f"gt{i}"))
        aggs.append(F.avg((F.col("score") == s).cast("double")).alias(f"eq{i}"))
    rows = {r["label"]: r for r in pred.groupBy("label").agg(*aggs).collect()}
    out = []
    for i, (fpr, s) in enumerate(zip(fprs, seuils)):
        fpr_gt, fpr_eq = rows[0][f"gt{i}"], rows[0][f"eq{i}"]
        part = min(max((fpr - fpr_gt) / fpr_eq, 0.0), 1.0) if fpr_eq > 0 else 0.0
        out.append((float(rows[1][f"gt{i}"] + part * rows[1][f"eq{i}"]), float(s)))
    return out


def evaluate_scores(pred: DataFrame, fpr_target: float) -> dict:
    """Indicateurs complets d'un modèle qui produit un score continu."""
    metrics = {}
    for name, metric in (("auc_roc", "areaUnderROC"), ("auc_pr", "areaUnderPR")):
        evaluator = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="score", metricName=metric
        )
        metrics[name] = float(evaluator.evaluate(pred))
    recall, seuil = recall_at_fprs(pred, [fpr_target])[0]
    metrics["recall_at_fpr"] = recall
    metrics["threshold_at_fpr"] = seuil
    # Décision au seuil métier (5 % de faux positifs) : précision, F1, matrice de confusion
    metrics.update(confusion_metrics(at_threshold(pred, seuil)))
    # F1 au seuil par défaut de 0,5, pour comparaison
    metrics["f1_seuil_0.5"] = confusion_metrics(pred)["f1"]
    return metrics


def at_threshold(pred: DataFrame, seuil: float) -> DataFrame:
    return pred.withColumn("prediction", (F.col("score") > seuil).cast("double"))


def metrics_by_age(pred: DataFrame, seuil: float, age_threshold: int) -> list:
    """Rappel et taux de faux positifs par groupe d'âge, au même seuil pour tous."""
    groupe = F.when(F.col("age") >= age_threshold, f"{age_threshold} ans et plus").otherwise(
        f"moins de {age_threshold} ans"
    )
    out = []
    for r in (
        at_threshold(pred, seuil)
        .groupBy(groupe.alias("groupe"))
        .agg(
            F.count("*").alias("n"),
            F.avg("label").alias("taux_fraude"),
            F.avg(F.when(F.col("label") == 1, F.col("prediction"))).alias("rappel"),
            F.avg(F.when(F.col("label") == 0, F.col("prediction"))).alias("taux_faux_positifs"),
        )
        .orderBy("groupe")
        .collect()
    ):
        out.append(r.asDict())
    return out


def baseline_metrics(test_labels: DataFrame, majority_class: int, fpr_target: float) -> dict:
    """Baseline : prédire toujours la classe majoritaire.

    Son score est constant et ne classe rien. Ses valeurs sont donc théoriques :
    AUC-ROC = 0,5 ; AUC-PR = taux de fraude ; rappel à 5 % de faux positifs = 5 % (hasard).
    Précision, rappel et F1 sont ceux de la décision "tout est légitime".
    """
    pred = test_labels.select("label", F.lit(float(majority_class)).alias("prediction"))
    metrics = confusion_metrics(pred)
    n = metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"]
    metrics.update(
        auc_roc=0.5,
        auc_pr=(metrics["tp"] + metrics["fn"]) / n if n else 0.0,
        recall_at_fpr=fpr_target,
        threshold_at_fpr=float("nan"),
    )
    metrics["f1_seuil_0.5"] = metrics["f1"]
    return metrics
