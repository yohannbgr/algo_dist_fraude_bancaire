"""Génère un faux Base.csv pour tester le pipeline sans télécharger les données.

Usage : python tests/make_fake_csv.py --rows 100000 --out demo_run/data/raw/Base.csv
Les valeurs sont aléatoires : les résultats obtenus dessus n'ont aucune signification.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def manquants(x, part, code=-1):
        return np.where(rng.uniform(size=n) < part, code, x)

    risk = rng.normal(130, 70, n).clip(-170, 389).round()
    sim = rng.uniform(0, 1, n)
    age = rng.choice(np.arange(10, 100, 10), n, p=[.02, .25, .3, .23, .13, .05, .01, .005, .005])
    os_ = rng.choice(["windows", "macintosh", "linux", "x11", "other"], n, p=[.26, .05, .33, .01, .35])
    logit = -6.3 + 0.008 * risk - 1.2 * sim + 0.02 * age + 1.0 * (os_ == "windows")
    fraud = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({
        "fraud_bool": fraud,
        "income": rng.integers(1, 10, n) / 10,
        "name_email_similarity": sim,
        "prev_address_months_count": manquants(rng.integers(0, 380, n), .7),
        "current_address_months_count": manquants(rng.integers(0, 429, n), .005),
        "customer_age": age,
        "days_since_request": rng.exponential(1, n),
        "intended_balcon_amount": manquants(rng.uniform(0, 110, n), .74, -1.2),
        "payment_type": rng.choice(["AA", "AB", "AC", "AD", "AE"], n, p=[.26, .37, .25, .115, .005]),
        "zip_count_4w": rng.integers(1, 6830, n),
        "velocity_6h": rng.normal(5600, 2000, n),
        "velocity_24h": rng.normal(4700, 1000, n),
        "velocity_4w": rng.normal(4800, 600, n),
        "bank_branch_count_8w": rng.integers(0, 2404, n),
        "date_of_birth_distinct_emails_4w": rng.integers(0, 39, n),
        "employment_status": rng.choice(["CA", "CB", "CC", "CD", "CE", "CF", "CG"], n),
        "credit_risk_score": risk,
        "email_is_free": rng.integers(0, 2, n),
        "housing_status": rng.choice(["BA", "BB", "BC", "BD", "BE", "BF", "BG"], n),
        "phone_home_valid": rng.integers(0, 2, n),
        "phone_mobile_valid": rng.integers(0, 2, n),
        "bank_months_count": manquants(rng.integers(0, 32, n), .25),
        "has_other_cards": rng.integers(0, 2, n),
        "proposed_credit_limit": rng.choice([200, 500, 1000, 1500, 2000], n),
        "foreign_request": (rng.uniform(size=n) < .025).astype(int),
        "source": rng.choice(["INTERNET", "TELEAPP"], n, p=[.993, .007]),
        "session_length_in_minutes": manquants(rng.exponential(7, n), .002),
        "device_os": os_,
        "keep_alive_session": rng.integers(0, 2, n),
        "device_distinct_emails_8w": manquants(rng.choice([0, 1, 2], n, p=[.01, .96, .03]), .0004),
        "device_fraud_count": 0,
        "month": rng.integers(0, 8, n),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make(args.rows).to_csv(out, index=False)
    print(f"Fichier écrit : {out}")
