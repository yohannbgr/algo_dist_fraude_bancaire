"""Étape 4 : figures de l'analyse exploratoire et des résultats.

Usage :
  python -m src.visualization.visualize              # EDA + résultats
  python -m src.visualization.visualize --eda
  python -m src.visualization.visualize --results
Les agrégats sont calculés avec Spark ; pandas ne reçoit que de petits résultats
ou un échantillon pour tracer.
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from src import config  # noqa: E402
from src.spark_session import get_spark  # noqa: E402


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def _rate_plot(df, col, titre, fichier, horizontal=False):
    """Taux de fraude (%) par modalité de `col`, agrégé avec Spark."""
    t = df.groupBy(col).agg(F.avg(config.LABEL_COL).alias("taux")).orderBy(col).toPandas()
    if horizontal:
        t = t.sort_values("taux")
    fig, ax = plt.subplots(figsize=(7, 4))
    (ax.barh if horizontal else ax.bar)(t[col].astype(str), t["taux"] * 100)
    (ax.set_xlabel if horizontal else ax.set_ylabel)("Taux de fraude (%)")
    ax.set_title(titre)
    _save(fig, fichier)


def plot_eda(sample_fraction: float = 0.05):
    spark = get_spark("eda")
    label = config.LABEL_COL
    df = spark.read.parquet(str(config.CLEAN_PARQUET))

    balance = df.groupBy(label).count().toPandas().sort_values(label)
    fig, ax = plt.subplots(figsize=(5, 4))
    barres = ax.bar(["légitime", "fraude"], balance["count"])
    ax.bar_label(barres, labels=[f"{v:,}".replace(",", " ") for v in balance["count"]])
    ax.set_yscale("log")
    ax.set_ylabel("Demandes (échelle log)")
    ax.set_title("Déséquilibre des classes")
    _save(fig, "eda_class_balance.png")

    _rate_plot(df, config.MONTH_COL, "Taux de fraude par mois", "eda_fraud_rate_by_month.png")
    _rate_plot(
        df.withColumn(config.AGE_COL, F.col(config.AGE_COL).cast("int")),
        config.AGE_COL, "Taux de fraude par âge (décennie)", "eda_fraud_rate_by_age.png",
    )
    for col in config.CATEGORICAL_COLS:
        _rate_plot(df, col, f"Taux de fraude par {col}", f"eda_fraud_rate_by_{col}.png", horizontal=True)

    variables = ["credit_risk_score", "name_email_similarity", "income", "proposed_credit_limit"]
    sample = df.select(label, *variables).sample(False, sample_fraction, config.SEED).toPandas()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, c in zip(axes.ravel(), variables):
        bins = np.linspace(sample[c].min(), sample[c].max(), 30)
        for value, name in ((0, "légitime"), (1, "fraude")):
            ax.hist(sample.loc[sample[label] == value, c].dropna(), bins=bins, alpha=0.6, density=True, label=name)
        ax.set_title(c)
        ax.set_ylabel("Densité")
    axes[0, 0].legend()
    _save(fig, "eda_numeric_by_class.png")
    spark.stop()


def plot_results():
    path = config.RESULTS_DIR / "metrics.csv"
    if not path.exists():
        print(f"Fichier absent : {path} (lancer train_model d'abord)")
        return
    metrics = pd.read_csv(path)
    noms = {"baseline": "Baseline", "logistic_regression": "Rég. logistique",
            "random_forest": "Forêt aléatoire", "gbt": "GBT"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, col, title, fmt in (
        (axes[0], "recall_at_fpr", f"Rappel à {config.FPR_TARGET:.0%} de faux positifs", "%.2f"),
        (axes[1], "auc_pr", "AUC-PR", "%.3f"),
        (axes[2], "train_time_s", "Temps d'entraînement final (s)", "%.0f"),
    ):
        barres = ax.bar(metrics["model"].map(noms), metrics[col])
        ax.bar_label(barres, fmt=fmt)
        ax.margins(y=0.12)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    _save(fig, "results_comparison.png")

    roc_path = config.RESULTS_DIR / "roc_points.csv"
    if roc_path.exists():
        roc = pd.read_csv(roc_path)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for name, part in roc.groupby("model", sort=False):
            ax.plot([0, *part["fpr"], 1], [0, *part["recall"], 1], marker=".", label=noms[name])
        ax.plot([0, 1], [0, 1], "--", color="grey", label="Hasard")
        ax.axvline(config.FPR_TARGET, color="black", lw=0.8, ls=":")
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Rappel (taux de vrais positifs)")
        ax.set_title("Courbes ROC (trait vertical : 5 % de faux positifs)")
        ax.legend(loc="lower right")
        _save(fig, "results_roc.png")

    for name in metrics["model"]:
        csv = config.RESULTS_DIR / f"feature_importances_{name}.csv"
        if not csv.exists():
            continue
        top = pd.read_csv(csv).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top["feature"], top["importance"])
        ax.set_xlabel("|coefficient| (variables standardisées)" if "coefficient" in top else "Importance")
        ax.set_title(f"Variables les plus importantes : {noms[name]}")
        _save(fig, f"importances_{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--eda", action="store_true")
    parser.add_argument("--results", action="store_true")
    parser.add_argument("--sample-fraction", type=float, default=0.05)
    args = parser.parse_args()
    run_all = not (args.eda or args.results)
    if args.eda or run_all:
        plot_eda(args.sample_fraction)
    if args.results or run_all:
        plot_results()
    print(f"Figures : {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
