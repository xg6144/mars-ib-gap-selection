"""Score frozen out-of-fold predictions. Run beside predictions.csv or pass --directory."""
import argparse
from datetime import datetime
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


GROUP = ["template", "distractor"]
PAIR = GROUP + ["left_shape", "right_shape"]
METHODS = ["null", "design", "design_pixels", "design_encoder", "encoder"]
SCENARIOS = [
    ("primary", "m2", "obs_m2"),
    ("rescore_m2b", "m2", "obs_m2b"),
    ("refit_m2b", "m2b", "obs_m2b"),
]
TOL = 1e-10
SEED = 20261211


def winner_mask(scores):
    return np.isclose(scores, scores.max(), rtol=0, atol=TOL)


def picked_score(gaps, scores):
    chosen = winner_mask(scores)
    observed = winner_mask(gaps)
    hit = observed[chosen].mean()
    regret = gaps.max() - gaps[chosen].mean()
    return hit, max(0., regret), observed, chosen


def members(mask, names):
    return "|".join(names[mask])


def overlap(a, b):
    if np.array_equal(a, b):
        return "same"
    if np.any(a & b):
        return "partial"
    return "disjoint"


def quantize(values, places):
    unit = Decimal(1).scaleb(-places)
    return np.array([float(Decimal(str(v)).quantize(unit, rounding=ROUND_HALF_EVEN)) for v in values])


def summarize_labels(pair_rows):
    """Produce one row per real triple, without counting model copies."""
    label_rows = []
    for (template, distractor), g in pair_rows.groupby(GROUP, sort=True):
        names = g.pair.to_numpy()
        def rounded_diff(left_col, right_col, places):
            return quantize(g[left_col], places) - quantize(g[right_col], places)
        versions = {
            "m2": g.obs_m2.to_numpy(),
            "m2b": g.obs_m2b.to_numpy(),
            "m2_summary": (g.left_summary_m2 - g.right_summary_m2).to_numpy(),
            "m2_summary_2dp": rounded_diff("left_summary_m2", "right_summary_m2", 2),
            "m2b_2dp": rounded_diff("left_beta_m2b", "right_beta_m2b", 2),
            "m2_stats_2dp": rounded_diff("left_beta_m2", "right_beta_m2", 2),
        }
        record = {"template": template, "distractor": distractor}
        masks = {}
        for key, differences in versions.items():
            gaps = np.abs(differences)
            mask = winner_mask(gaps)
            masks[key] = mask
            record[key + "_pairs"] = members(mask, names)
            record[key + "_nmax"] = int(mask.sum())
            record[key + "_max_gap"] = gaps.max()
            record[key + "_margin"] = gaps.max() - np.sort(gaps)[-2]
        for a, b in [("m2", "m2b"), ("m2_summary", "m2b"), ("m2_summary_2dp", "m2b_2dp"),
                     ("m2", "m2_summary"), ("m2", "m2_stats_2dp"),
                     ("m2_stats_2dp", "m2b_2dp"), ("m2_summary", "m2_summary_2dp"),
                     ("m2b", "m2b_2dp")]:
            record[a + "_vs_" + b] = overlap(masks[a], masks[b])
        label_rows.append(record)
    return pd.DataFrame(label_rows)


def validate(pred):
    keys = PAIR + ["method", "train_label"]
    if pred[keys].isna().any().any() or pred.duplicated(keys).any():
        raise ValueError("Missing or duplicate prediction keys")
    if set(pred.method) != set(METHODS) or set(pred.train_label) != {"m2", "m2b"}:
        raise ValueError("Unexpected model or training labels")
    if len(pred) != 384 * len(METHODS) * 2 or (pred.heldout_template != pred.template).any():
        raise ValueError("Unexpected counts or held-out IDs")
    fields = ["obs_m2", "obs_m2b", "pred_signed", "pred_direct", "left_summary_m2", "right_summary_m2"]
    if not np.isfinite(pred[fields].to_numpy()).all() or (pred.pred_direct < 0).any():
        raise ValueError("Invalid continuous input")
    for label in ["m2", "m2b"]:
        np.testing.assert_allclose(pred["left_beta_"+label] - pred["right_beta_"+label],
                                   pred["obs_"+label], rtol=0, atol=TOL)
    label_fields = [c for c in pred if c.startswith(("left_", "right_", "obs_")) and c not in PAIR]
    if (pred.groupby(PAIR)[label_fields].nunique() != 1).any().any():
        raise ValueError("Predictions repeat inconsistent labels")


def group_scores(data, scenarios=SCENARIOS):
    records = []
    for scenario, train, observed_col in scenarios:
        active = data[data.train_label.eq(train)]
        for (method, template, distractor), g in active.groupby(["method", *GROUP]):
            target = g[observed_col].to_numpy()
            gaps = np.abs(target)
            signed = g.pred_signed.to_numpy()
            names = g.pair.to_numpy()
            if len(g) != 3 or set(names) != {"1-2", "1-3", "2-3"}:
                raise ValueError("Incomplete shape triple")
            valid = np.abs(target) > TOL
            direction = np.where(np.abs(signed[valid]) <= TOL, 0.5,
                                 np.sign(signed[valid]) == np.sign(target[valid]))
            for head, predicted_gap in [("abs_signed", np.abs(signed)), ("direct", g.pred_direct.to_numpy())]:
                hit, regret, observed, chosen = picked_score(gaps, predicted_gap)
                records.append({
                    "scenario": scenario, "method": method, "head": head, "template": template,
                    "distractor": distractor, "observed_pairs": members(observed, names),
                    "selected_pairs": members(chosen, names), "n_observed_max": observed.sum(),
                    "n_selected_max": chosen.sum(), "margin": gaps.max()-np.sort(gaps)[-2],
                    "max_gap": gaps.max(), "top1": hit, "regret": regret,
                    "signed_mae": np.abs(signed - target).mean(),
                    "size_mae": np.abs(predicted_gap - gaps).mean(),
                    "direction_hit_credit": direction.sum(), "direction_non_tied": valid.sum(),
                })
    return pd.DataFrame(records)


def estimate(cluster_scores, sample):
    values = np.asarray(cluster_scores)
    estimates = values[sample].mean(axis=1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return float(values.mean()), float(lo), float(hi)


def score_tables(groups, sample):
    means, contrasts = [], []
    for (scenario, head), block in groups.groupby(["scenario", "head"], sort=False):
        for method, rows in block.groupby("method", sort=False):
            summary = {"scenario": scenario, "method": method, "head": head,
                       "hit_credit": rows.top1.sum(), "groups": len(rows),
                       "templates": rows.template.nunique(), "pairs": 3*len(rows)}
            per_template = rows.groupby("template", sort=True)
            for metric in ["top1", "regret", "signed_mae", "size_mae"]:
                summary[metric], summary[metric+"_low"], summary[metric+"_high"] = estimate(
                    per_template[metric].mean(), sample)
            direction_den = rows.direction_non_tied.sum()
            summary.update(direction_hit_credit=rows.direction_hit_credit.sum(),
                           direction_non_tied=direction_den,
                           direction=rows.direction_hit_credit.sum()/direction_den)
            means.append(summary)
        paired = {"scenario": scenario, "head": head}
        for metric in ["top1", "regret", "signed_mae", "size_mae"]:
            wide = block.pivot(index=GROUP, columns="method", values=metric)
            differences = (wide.design_encoder - wide.design).groupby(level="template").mean()
            paired[metric+"_delta"], paired[metric+"_delta_low"], paired[metric+"_delta_high"] = (
                estimate(differences, sample))
        contrasts.append(paired)
    return pd.DataFrame(means), pd.DataFrame(contrasts)


def label_checks(labels, groups):
    comparison_names = [col for col in labels if "_vs_" in col]
    comparisons = {}
    for name in comparison_names:
        left, right = name.split("_vs_")
        counts = labels[name].value_counts().reindex(["same", "partial", "disjoint"], fill_value=0)
        comparisons[name] = {
            **{str(key): int(value) for key, value in counts.items()},
            "max_ties_left": int((labels[left+"_nmax"] > 1).sum()),
            "max_ties_right": int((labels[right+"_nmax"] > 1).sum()),
            "new_max_ties_right": int(((labels[left+"_nmax"] == 1) & (labels[right+"_nmax"] > 1)).sum()),
        }
    primary = groups[groups.scenario.eq("primary") & groups["head"].eq("abs_signed")]
    detail = primary[primary.method.isin(["design","design_encoder"])].pivot(
        index=GROUP, columns="method", values=["selected_pairs", "top1", "regret"])
    detail.columns = ["_".join(col) for col in detail.columns]
    merged = labels.merge(detail.reset_index(), on=GROUP, validate="one_to_one")
    merged["models_disagree"] = merged.selected_pairs_design != merged.selected_pairs_design_encoder
    breakdown = {}
    for label, group in [("all", merged), *merged.groupby("m2_vs_m2b")]:
        d, e = group.top1_design.astype(float), group.top1_design_encoder.astype(float)
        breakdown[label] = {
            "groups": len(group), "both_hit": int(((d == 1) & (e == 1)).sum()),
            "only_design_hit": int(((d == 1) & (e == 0)).sum()),
            "only_design_encoder_hit": int(((d == 0) & (e == 1)).sum()),
            "neither_hit": int(((d == 0) & (e == 0)).sum()),
            "fractional_hits": int((d.between(0,1,inclusive="neither") | e.between(0,1,inclusive="neither")).sum()),
            "different_selections": int(group.models_disagree.sum()),
        }
    return merged, comparisons, breakdown


def run(directory):
    start = perf_counter()
    toy = picked_score(np.array([.5, 1.2, .7]), np.array([0, 1, 1]))
    assert np.allclose(toy[:2], [.5, .25])
    assert np.allclose(picked_score(np.array([0.,1.,1.]), np.ones(3))[:2], [2/3, 1/3])
    filename = directory / "predictions.csv"
    # 'null' is a model name, not a missing observation.
    pred = pd.read_csv(filename, keep_default_na=False, float_precision="round_trip").sort_values(PAIR)
    validate(pred)
    pred["pair"] = pred.left_shape.astype(str) + "-" + pred.right_shape.astype(str)
    sample = np.random.default_rng(SEED).integers(0, 64, size=(10000, 64))
    labels = summarize_labels(pred.drop_duplicates(PAIR))
    groups = group_scores(pred)
    scores, paired = score_tables(groups, sample)
    labels, comparisons, breakdown = label_checks(labels, groups)
    if not (len(labels) == 128 and len(groups) == 3 * 2 * len(METHODS) * len(labels)):
        raise ValueError("Mismatch in group or evaluation cell counts")
    groups.to_csv(directory/"groups.csv", index=False)
    scores.to_csv(directory/"scores.csv", index=False)
    paired.to_csv(directory/"scores_paired.csv", index=False)
    labels.to_csv(directory/"labels.csv", index=False)
    # Fixed main predictions remove any role of training from the precision check.
    precision_data = pred[pred.train_label.eq("m2") & pred.method.isin(["design", "design_encoder"])].copy()
    precision_data["summary_m2"] = precision_data.left_summary_m2 - precision_data.right_summary_m2
    for label, source in [("m2_summary_2dp", "summary_m2"), ("m2b_2dp", "beta_m2b")]:
        precision_data[label] = (quantize(precision_data["left_"+source], 2)
                                 - quantize(precision_data["right_"+source], 2))
    rounded_groups = group_scores(precision_data, [
        (label, "m2", label) for label in ["summary_m2", "m2_summary_2dp", "m2b_2dp"]
    ])
    precision_scores, precision_contrasts = score_tables(rounded_groups, sample)
    precision_scores.to_csv(directory/"scores_precision.csv", index=False)
    precision_contrasts.to_csv(directory/"scores_precision_paired.csv", index=False)
    report = {
        "time_local": datetime.now().astimezone().isoformat(), "seconds": perf_counter()-start,
        "input_predictions_sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
        "precision": "Published stats M2 has at most 3 decimal places. M2/M2b summaries are printed to at most 3 significant digits (so decimal places vary). For common fixed precision use decimal ROUND_HALF_EVEN to 2 places for each item before computing differences. A new tie is a change from one observed winner to multiple winners.",
        "uncertainty": "Percentiles of 10,000 paired resamples of 64 templates, both distractor groups intact, fixed OOF predictions, seed 20261211.",
        "metrics": "Differences are design_encoder minus design. Hit credit is a count in expectation under prediction ties. A higher top1, or lower regret, signed MAE or size MAE, is better. Direction excludes observed ties and awards .5 for a prediction tie; rows marked direct repeat the signed direction/MAE for reference (only selection and size metrics change).",
        "labels": comparisons, "matched_pairs_design_against_combined": breakdown,
        "toy_hit": toy[0], "toy_regret": toy[1],
    }
    (directory/"scoring.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(run(args.directory), indent=2, allow_nan=False))
