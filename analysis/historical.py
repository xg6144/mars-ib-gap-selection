"""R006/R008: test frozen out-of-template predictions against 2019 aggregate accuracy.

Run beside predictions.csv with: python historical.py [--early-csv /path/to/cache.csv]
"""
import argparse
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
URL = "https://osf.io/download/v6hrb/"
HISTORICAL_HASH = "a100ba1e9febaf5a2f0918e4c7e65dc2c259c96779435e8b1f2be645bf895263"
SEED = 20261211
REPLICATES = 10_000
KEY = ["template", "left_shape", "right_shape"]
SYSTEMS = ["design", "design_encoder", "human_m2"]
TIE_ATOL = 1e-10


def load_accuracy(path):
    if path:
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != HISTORICAL_HASH:
        raise ValueError("2019 item table differs from the audited release")
    original = pd.read_csv(io.BytesIO(raw))
    table = original[original.Group.isin(["ss1", "ss2", "ss3"])].copy()
    table["shape"] = table.Group.str.slice(2).astype(int)
    table = table.rename(columns={"Item": "template", "Mean.correct": "accuracy_pct", "SE.correct": "se_pct"})
    assert len(table) == 240 and not table.duplicated(["template", "shape"]).any()
    return table[["template", "shape", "N", "accuracy_pct", "se_pct"]]


def assemble_pairs(path, early):
    saved = pd.read_csv(path)
    runs = saved.loc[saved.train_label.eq("m2") & saved.method.isin(SYSTEMS[:2])].copy()
    assert len(runs) == 2 * 384 and (runs.template == runs.heldout_template).all()
    assert (runs.left_shape < runs.right_shape).all() and runs[["obs_m2", "pred_signed"]].notna().all().all()
    assert not runs.duplicated(KEY + ["method", "distractor"]).any()
    assert set(runs.distractor) == {"md", "pd"}
    assert runs.groupby(KEY + ["method"]).size().eq(2).all()
    assert runs.groupby(KEY + ["distractor"]).obs_m2.nunique().eq(1).all()

    # Average signed MD and PD differences *before* scoring direction.
    models = runs.pivot(index=KEY, columns=["method", "distractor"], values="pred_signed")
    pairs = pd.DataFrame(index=models.index)
    for name in SYSTEMS[:2]:
        for mode in ["md", "pd"]:
            pairs[f"{name}_{mode}"] = models[(name, mode)]
        pairs[name] = models[name].mean(axis=1)
    observed = runs[runs.method.eq("design")].pivot(index=KEY, columns="distractor", values="obs_m2")
    pairs["human_m2"] = observed.mean(axis=1)
    pairs = pairs.reset_index()

    shared = early[early.template.isin(runs.template.unique())].copy()
    assert len(shared) == 192 and len(shared.dropna(subset=["N", "accuracy_pct"])) == 180
    for side in ["left", "right"]:
        names = {col: f"{side}_{col}" for col in ["shape", "N", "accuracy_pct", "se_pct"]}
        pairs = pairs.merge(shared.rename(columns=names), on=["template", f"{side}_shape"], validate="many_to_one")
    assert len(pairs) == 192 and pairs.groupby("template").size().eq(3).all()
    # Keep invalid shape keys in the trace; support requires valid accuracy and N in all three.
    shared["usable"] = shared[["N", "accuracy_pct"]].notna().all(axis=1)
    per_template = shared.groupby("template").agg(complete=("usable", "all"), min_variant_n=("N", "min"))
    pairs = pairs.join(per_template, on="template")
    pairs["historical_delta_right_minus_left_pct"] = pairs.right_accuracy_pct - pairs.left_accuracy_pct
    diff = pairs.historical_delta_right_minus_left_pct
    for system in SYSTEMS:
        tied = np.isclose(pairs[system], 0.0, atol=TIE_ATOL, rtol=0)
        pairs[f"{system}_credit"] = np.where(tied, 0.5, (pairs[system] * diff > 0).astype(float))
        pairs.loc[diff.isna() | diff.eq(0), f"{system}_credit"] = np.nan
    return pairs.sort_values(KEY)


def summarize(pairs, minimum):
    eligible = pairs[pairs.complete & pairs.min_variant_n.ge(minimum)]
    by = eligible.groupby("template", sort=True)
    n_pairs = by.design_credit.count().to_numpy()
    sampled = np.random.default_rng(SEED).integers(len(n_pairs), size=(REPLICATES, len(n_pairs)))
    denominator = int(n_pairs.sum())
    out = []
    boot_micro, boot_macro = {}, {}
    for name in SYSTEMS:
        credit = by[f"{name}_credit"].sum().to_numpy()
        micro = credit[sampled].sum(axis=1) / n_pairs[sampled].sum(axis=1)
        macro_rates = np.divide(credit, n_pairs, out=np.full(len(credit), np.nan), where=n_pairs > 0)
        macro = np.nanmean(macro_rates[sampled], axis=1)
        boot_micro[name], boot_macro[name] = micro, macro
        out.append({
            "min_responses": minimum, "method": name,
            "eligible_templates": len(n_pairs), "templates_with_evaluable_pairs": int((n_pairs > 0).sum()),
            "eligible_pairs": len(eligible), "observed_ties": len(eligible) - denominator,
            "evaluable_pairs": denominator, "predicted_ties_in_evaluable": int((eligible[f"{name}_credit"] == .5).sum()),
            "direction_credit": float(credit.sum()), "agreement": credit.sum()/denominator,
            "ci_lower": np.quantile(micro,.025), "ci_upper": np.quantile(micro,.975),
            "template_macro_agreement": np.nanmean(macro_rates),
            "macro_ci_lower": np.quantile(macro,.025), "macro_ci_upper": np.quantile(macro,.975),
        })
    diffs = boot_micro["design_encoder"] - boot_micro["design"]
    macro_diffs = boot_macro["design_encoder"] - boot_macro["design"]
    extra = {
        "min_responses": minimum,
        "paired_agreement_difference_design_encoder_minus_design": out[1]["agreement"] - out[0]["agreement"],
        "ci_lower": np.quantile(diffs,.025), "ci_upper": np.quantile(diffs,.975),
        "macro_paired_difference": out[1]["template_macro_agreement"] - out[0]["template_macro_agreement"],
        "macro_ci_lower": np.quantile(macro_diffs,.025), "macro_ci_upper": np.quantile(macro_diffs,.975),
    }
    return out, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-csv", type=Path)
    parser.add_argument("--run-dir", type=Path, default=HERE)
    opts = parser.parse_args()
    start_time = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    source = opts.run_dir / "predictions.csv"
    pairs = assemble_pairs(source, load_accuracy(opts.early_csv))
    metrics, paired = [], []
    for n in [10, 20, 30, 50]:
        rows, difference = summarize(pairs, n)
        metrics.extend(rows)
        paired.append(difference)
    summary = pd.DataFrame(metrics)
    reference = summary[(summary.min_responses == 20) & (summary.method == "human_m2")].iloc[0]
    assert (reference.eligible_templates, reference.eligible_pairs, reference.evaluable_pairs,
            reference.observed_ties, reference.direction_credit) == (31, 93, 89, 4, 65)
    # Resampling sorted clusters in exactly the same order as the earlier audit.
    assert np.allclose([reference.ci_lower, reference.ci_upper], [.622183908045977, .8295454545454546])
    pairs.to_csv(opts.run_dir / "historical_pairs.csv", index=False)
    summary.to_csv(opts.run_dir / "historical_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(opts.run_dir / "historical_paired.csv", index=False)
    metadata = {
        "2019_source": URL, "2019_sha256": HISTORICAL_HASH,
        "predictions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bootstrap": {"unit": "template", "draws": REPLICATES, "seed": SEED,
                      "interval": "paired 2.5th/97.5th percentiles at fixed predictions"},
        "direction": "MD and PD signed predictions averaged, compared to right-minus-left historical accuracy.",
        "denominator": "All evaluable pairs among complete three-variant templates; exclude historical accuracy ties; predicted ties get 0.5.",
        "macro": "Separate sensitivity average across templates with at least one evaluable pair.",
        "primary_minimum": 20, "shared_keys": 192, "shared_keys_with_accuracy_and_n": 180,
        "utc_started": start_time, "elapsed_seconds": round(time.monotonic()-start, 3),
    }
    (opts.run_dir / "historical.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
