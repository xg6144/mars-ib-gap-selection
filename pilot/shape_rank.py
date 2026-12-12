"""Compare two public MaRs item summaries without person-level data."""
import io
import itertools
import json
from hashlib import sha256
from urllib.request import urlopen

import numpy as np
import pandas as pd


CALIBRATION = ("https://raw.githubusercontent.com/ndawlab/mars-irt/"
               "04eecdaf77d0ee657c65351eab5ed9e744b1ce14/tutorials/stats.csv")
EARLY = "https://osf.io/download/v6hrb/"


def read_summary(url):
    with urlopen(url, timeout=45) as response:
        data = response.read()
    return pd.read_csv(io.BytesIO(data)), sha256(data).hexdigest()


def compare(grouped_rows, column, minimum):
    per_template = []
    for _, rows in grouped_rows:
        if len(rows) != 3 or rows[["N", "Mean.correct"]].isna().any().any() or rows.N.min() < minimum:
            continue
        wins, ties = 0, 0
        for left, right in itertools.combinations(rows.to_dict("records"), 2):
            diff = (left[column] - right[column]) * (right["Mean.correct"] - left["Mean.correct"])
            wins += diff > 0
            ties += diff == 0
        per_template.append([wins, 3 - ties])
    scores = np.asarray(per_template, dtype=int)
    sums = scores.sum(axis=0)
    rng = np.random.default_rng(20261211)
    replicates = scores[rng.integers(len(scores), size=(10000, len(scores)))].sum(axis=1)
    agreement = replicates[:, 0] / replicates[:, 1]
    return {
        "templates": len(scores), "concordant": int(sums[0]), "non_tied": int(sums[1]),
        "ties": int(3 * len(scores) - sums[1]), "agreement": float(sums[0] / sums[1]),
        "template_bootstrap_percentiles_95": np.quantile(agreement, [0.025, 0.975]).tolist(),
    }


def historical_uncertainty(grouped_rows, minimum):
    # Each participant saw at most one shape variant per template. Use the
    # published rounded accuracy SEs for the two disjoint participant groups.
    differences, standard_errors = [], []
    for _, rows in grouped_rows:
        fields = rows[["N", "Mean.correct", "SE.correct"]]
        if len(rows) != 3 or fields.isna().any().any() or rows.N.min() < minimum:
            continue
        for left, right in itertools.combinations(rows.to_dict("records"), 2):
            differences.append(abs(left["Mean.correct"] - right["Mean.correct"]))
            standard_errors.append(np.hypot(left["SE.correct"], right["SE.correct"]))
    return {
        "pairs": len(differences),
        "median_absolute_gap_percentage_points": float(np.median(differences)),
        "median_approximate_standard_error_percentage_points": float(np.median(standard_errors)),
        "note": "Rounded marginal SEs, disjoint groups, conditional on reaching each item. Not the noise floor of the later IRT estimates.",
    }


def run():
    calibration, calibration_hash = read_summary(CALIBRATION)
    early, early_hash = read_summary(EARLY)
    early = early[early.Group.isin(["ss1", "ss2", "ss3"])].copy()
    early["shape_set"] = early.Group.str[2].astype(int)
    early = early.rename(columns={"Item": "item"})
    wide = calibration.pivot(index=["item", "shape_set"], columns="distractor", values="beta")
    wide["mean_beta"] = wide[["md", "pd"]].mean(axis=1)
    joint = early.merge(wide.reset_index(), on=["item", "shape_set"], validate="one_to_one")
    grouped = list(joint.groupby("item"))
    return {
        "files": {CALIBRATION: calibration_hash, EARLY: early_hash},
        "matching": "numeric item and actual shape set; earlier aggregate lacks distractor type",
        "shared_keys": len(joint),
        "shared_keys_with_N_and_accuracy": len(joint.dropna(subset=["N", "Mean.correct"])),
        "primary_N_at_least_20": compare(grouped, "mean_beta", 20),
        "historical_precision_N_at_least_20": historical_uncertainty(grouped, 20),
        "N_sensitivity": {str(n): compare(grouped, "mean_beta", n) for n in [10, 30, 50]},
        "distractor_sensitivity_N_at_least_20": {col: compare(grouped, col, 20) for col in ["md", "pd"]},
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
