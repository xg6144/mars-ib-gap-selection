"""Audit same-template, same-distractor MaRs-IB difficulty contrasts.

Run with Python, pandas, and numpy. The script prints its JSON report to stdout.
All downloads are pinned. Only item-parameter summaries are analysed.
"""

import hashlib
import io
import json
from itertools import combinations
from urllib.request import urlopen

import numpy as np
import pandas as pd


COMMIT = "04eecdaf77d0ee657c65351eab5ed9e744b1ce14"
BASE = f"https://raw.githubusercontent.com/ndawlab/mars-irt/{COMMIT}/"
SOURCES = {}


def read_release_table(path, **kwargs):
    with urlopen(BASE + path, timeout=90) as response:
        payload = response.read()
    SOURCES[path] = hashlib.sha256(payload).hexdigest()
    return pd.read_csv(io.BytesIO(payload), **kwargs)


def item_summaries(model):
    path = f"03_Calibration/stan_results/{model}_summary.tsv"
    table = read_release_table(path, sep="\t")
    beta = table[table.name.str.fullmatch(r"beta\[\d+\]")].copy()
    beta["item_id"] = beta.name.str.extract(r"(\d+)").astype(int)
    return beta.set_index("item_id")[["Mean", "StdDev", "5%", "95%"]]


def observed_table():
    stats = read_release_table("tutorials/stats.csv").set_index("item_id")
    primary = item_summaries("3pl_m2")
    secondary = item_summaries("3pl_m2b")
    data = stats.join(primary.add_prefix("main_"), validate="one_to_one")
    data = data.join(secondary.add_prefix("alt_"), validate="one_to_one")
    assert len(data) == 384 and data.index.nunique() == 384
    assert not data.isna().any().any()
    assert data.groupby(["item", "distractor"]).shape_set.nunique().eq(3).all()
    assert data.item.nunique() == 64
    assert np.max(abs(data.beta - data.main_Mean)) <= 0.00501  # Published precision
    return data


def observed_report(data):
    differences = []
    for _, group in data.groupby(["item", "distractor"]):
        ordered = group.sort_values("shape_set").to_dict("records")
        for a, b in combinations(ordered, 2):
            row = {
                "main": a["beta"] - b["beta"],
                "alt": a["alt_Mean"] - b["alt_Mean"],
            }
            for model in ["main", "alt"]:
                row[model + "_separate"] = (
                    a[model + "_5%"] > b[model + "_95%"]
                    or b[model + "_5%"] > a[model + "_95%"]
                )
            differences.append(row)
    pairs = pd.DataFrame(differences)
    return {
        "items_with_beta_and_both_marginals": len(data),
        "template_count": int(data.item.nunique()),
        "matched_triplets": data.groupby(["item", "distractor"]).ngroups,
        "matched_pairs": len(pairs),
        "tie_predictor_mae_to_main_table": pairs.main.abs().mean(),
        "median_absolute_pair_difference": pairs.main.abs().median(),
        "median_marginal_posterior_sd_one_item": data.main_StdDev.median(),
        "disjoint_marginal_90pct_intervals_main": int(pairs.main_separate.sum()),
        "disjoint_marginal_90pct_intervals_alt": int(pairs.alt_separate.sum()),
        "disjoint_in_both": int((pairs.main_separate & pairs.alt_separate).sum()),
        "main_and_alt_pair_sign_agreement_count": int((pairs.main * pairs.alt > 0).sum()),
        "main_and_alt_pair_sign_ties": int(((pairs.main == 0) | (pairs.alt == 0)).sum()),
        "mae_between_with_and_without_clone_rt_pair_differences": (pairs.main - pairs.alt).abs().mean(),
        "main_and_alt_pair_correlation": pairs.main.corr(pairs.alt),
        "interpretation": (
            "Nonoverlap of 5th/95th marginal quantiles implies at least approximately "
            "90% joint-posterior sign probability by the union bound at published "
            "precision. Overlap is inconclusive. Model sensitivity uses the same people. "
            "These are not joint posterior intervals or an external noise floor."
        ),
    }


def simulation_report():
    recovery = read_release_table(
        "02_Design/stan_results/recovery.tsv.gz",
        compression="gzip", sep="\t", usecols=["model", "seed", "name", "Latent", "Mean"],
    )
    beta = recovery.loc[
        recovery.model.eq("3pl_m2") & recovery.name.str.fullmatch(r"beta\[\d+\]")
    ].copy()
    beta["item_id"] = beta.name.str.extract(r"(\d+)").astype(int)
    beta = beta.sort_values(["seed", "item_id"])
    assert not beta[["Latent", "Mean"]].isna().any().any()
    assert np.array_equal(beta.seed.unique(), np.arange(100))
    assert np.array_equal(beta.item_id.to_numpy().reshape(100, 384),
                          np.tile(np.arange(1, 385), (100, 1)))

    # The generator groups six consecutive positions into a template. Two arbitrary
    # triplets give the empirical layout, but there is no matching distractor label.
    true_beta = beta.Latent.to_numpy().reshape(100, 64, 2, 3)
    fitted_beta = beta.Mean.to_numpy().reshape(true_beta.shape)
    a, b = np.triu_indices(3, k=1)
    true_delta = true_beta[..., a] - true_beta[..., b]
    fitted_delta = fitted_beta[..., a] - fitted_beta[..., b]
    error = fitted_delta - true_delta
    absolute_error = abs(error)
    seed_mae = absolute_error.mean(axis=(1, 2, 3))
    return {
        "model": "3pl_m2",
        "seeds": len(seed_mae),
        "simulated_item_parameter_rows": len(beta),
        "synthetic_differences": true_delta.size,
        "contrast_recovery_mae": absolute_error.mean(),
        "seed_mae_empirical_quantiles_025_975": np.quantile(seed_mae, [0.025, 0.975]).tolist(),
        "contrast_recovery_rmse": np.sqrt((error**2).mean()),
        "contrast_sign_recovery": (true_delta * fitted_delta > 0).mean(),
        "tie_predictor_mae_to_latent": abs(true_delta).mean(),
        "tie_predictor_mae_to_estimates": abs(fitted_delta).mean(),
        "interpretation": (
            "Generated and fitted difficulty differences from the authors' parameter "
            "recovery simulations. Clone-level features are simulated continuous "
            "variables. The empirical process generating images, distractor labels, "
            "and RT is not reproduced. This measures simulation calibration error, "
            "not a bound on the actual unseen-template image prediction MAE."
        ),
    }


if __name__ == "__main__":
    empirical = observed_report(observed_table())
    simulations = simulation_report()
    report = {
        "release_commit": COMMIT,
        "download_sha256": SOURCES,
        "observed": empirical,
        "parameter_recovery_benchmark": simulations,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
