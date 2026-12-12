"""Regenerate the revision tables from the archived MaRs-IB item and pair files."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

import historical
import score


PAIR_NAMES = np.array(["1-2", "1-3", "2-3"])
STATS_SHA256 = "8755deb8e680905c89881b15c1d616339baa444f05c584a5e47dc136b1883bbb"


def maxima(values):
    return np.isclose(values, values.max(axis=1, keepdims=True), atol=score.TOL, rtol=0)


def group_metrics(gaps, priorities):
    """Rows are triplets. A predicted tie divides selection probability equally."""
    selected = maxima(priorities)
    weights = selected / selected.sum(axis=1, keepdims=True)
    hits = (weights * maxima(gaps)).sum(axis=1)
    losses = np.maximum(0, gaps.max(axis=1) - (weights * gaps).sum(axis=1))
    return hits, losses, selected


def names(mask):
    return "|".join(PAIR_NAMES[mask])


def read_inputs(run):
    features = pd.read_csv(run / "features.csv").set_index("item_id")
    if not features.index.is_unique:
        raise ValueError("Duplicate feature records for an item")
    data = pd.read_csv(run / "predictions.csv", keep_default_na=False)
    score.validate(data)
    ordered = data[data.train_label.eq("m2")].set_index(score.PAIR + ["method"]).sort_index()
    pairs = ordered.xs("design", level="method").reset_index()
    pair_names = pairs.left_shape.astype(str) + "-" + pairs.right_shape.astype(str)
    if not (pair_names.to_numpy().reshape(-1, 3) == PAIR_NAMES).all():
        raise ValueError("Expected the same three pair orientations for every triplet")
    groups = pairs[score.GROUP].drop_duplicates().reset_index(drop=True)
    rows = features.sort_values(["item", "distractor", "shape_set"])
    physical = rows.groupby(["item", "distractor"])["shape_subset"].agg(tuple)
    if set(physical) != {(1, 4, 7), (2, 5, 8), (3, 6, 9)}:
        raise ValueError("Physical subsets do not follow the archived shape ordering")
    groups["subset_trio"] = ["-".join(map(str, physical.loc[key]))
                             for key in groups[score.GROUP].itertuples(index=False, name=None)]

    indicators = np.eye(9)[features.shape_subset.to_numpy() - 1]
    design = np.column_stack([indicators, indicators * features.distractor.eq("md").to_numpy()[:, None]])
    image = features.filter(regex="^embedding_").to_numpy()
    if image.shape[1] != 10:
        raise ValueError("Expected ten frozen image distances")
    left, right = (features.index.get_indexer(pairs[k]) for k in ("left_id", "right_id"))
    if (left < 0).any() or (right < 0).any():
        raise ValueError("Unknown item identifier")
    matrices = {"design": design[left] - design[right],
                "combined": np.column_stack([design[left] - design[right], image[left] - image[right]])}
    archived = {"design": pairs.pred_signed.to_numpy(),
                "combined": ordered.xs("design_encoder", level="method").pred_signed.to_numpy()}
    return pairs, groups, matrices, archived


def ridge_folds(features, targets, templates, penalties):
    """Fit separately within each training fold; penalties operate on RMS-scaled columns."""
    prediction = np.empty_like(targets)
    for held in np.unique(templates):
        test = templates == held
        train = features[~test]
        rms = np.sqrt(np.mean(train ** 2, axis=0))
        scale = np.where(rms > 1e-10, rms, 1.0)
        x = train / scale
        beta = np.linalg.solve(x.T @ x + np.diag(penalties), x.T @ targets[~test])
        prediction[test] = (features[test] / scale) @ beta
    return prediction


def deletion_and_penalty(pairs, matrices, archived):
    y = pairs.obs_m2.to_numpy()
    templates = pairs.template.to_numpy()
    penalty = {k: np.full(x.shape[1], 10.) for k, x in matrices.items()}
    for method, x in matrices.items():
        fit = ridge_folds(x, y, templates, penalty[method])
        np.testing.assert_allclose(fit, archived[method], rtol=0, atol=score.TOL)
    deleted = []
    for omitted in np.unique(templates):
        keep = templates != omitted
        n = keep.sum() // 3
        row = {"omitted_template": omitted, "n_groups": n, "n_templates": n // 2}
        abs_gaps = abs(y[keep].reshape(-1, 3))
        for method, x in matrices.items():
            refit = ridge_folds(x[keep], y[keep], templates[keep], penalty[method])
            for mode, pred in (("fixed", archived[method][keep]), ("refit", refit)):
                hit, loss, _ = group_metrics(abs_gaps, abs(pred.reshape(-1, 3)))
                row[f"{mode}_{method}_hits"] = hit.sum()
                row[f"{mode}_{method}_loss"] = loss.mean()
        for mode in ("fixed", "refit"):
            row[f"{mode}_hit_delta_pp"] = 100 * (row[f"{mode}_combined_hits"] - row[f"{mode}_design_hits"]) / n
            row[f"{mode}_loss_delta"] = row[f"{mode}_combined_loss"] - row[f"{mode}_design_loss"]
        deleted.append(row)
    block = []
    design_selection = maxima(abs(archived["design"].reshape(-1, 3)))
    group_keys = pairs[score.GROUP].drop_duplicates().reset_index(drop=True)
    for image_alpha in (0.1, 1, 10, 100, 1000, 10000):
        alpha = penalty["combined"].copy()
        alpha[matrices["design"].shape[1]:] = image_alpha
        pred = ridge_folds(matrices["combined"], y, templates, alpha)
        hit, loss, selected = group_metrics(abs(y.reshape(-1, 3)), abs(pred.reshape(-1, 3)))
        changed = group_keys[(selected != design_selection).any(axis=1)]
        block.append({"design_alpha": 10, "image_alpha": image_alpha, "n_groups": len(hit),
                      "hits": hit.sum(), "mean_missed_gap": loss.mean(), "changed_vs_design": len(changed),
                      "changed_triplets": "|".join(f"{t}-{s}" for t, s in changed.itertuples(index=False, name=None))})
    return pd.DataFrame(deleted), pd.DataFrame(block)


def lookup_priorities(groups, gaps, columns, rule):
    """Only other templates contribute to the held-out group's three priorities."""
    if rule == "winner_frequency":
        winners = maxima(gaps)
        votes = winners / winners.sum(axis=1, keepdims=True)
    else:
        votes = gaps
    values = np.empty_like(gaps)
    support = np.empty(len(gaps), dtype=int)
    for i, row in groups.iterrows():
        train = groups.template.ne(row.template)
        for column in columns:
            train &= groups[column].eq(row[column])
        if not train.any():
            raise ValueError("Empty training stratum")
        support[i] = train.sum()
        values[i] = votes[train].mean(axis=0)
    return values, support


def lookup_tables(groups, gaps):
    summaries, fold_rows, candidates = [], [], []
    for _, train, target in score.SCENARIOS:
        target = target.removeprefix("obs_")
        priorities, support = lookup_priorities(groups, gaps[train], ["subset_trio", "distractor"], "winner_frequency")
        hit, loss, selected = group_metrics(gaps[target], priorities)
        reference = maxima(gaps[target])
        summaries.append({"train_label": train, "score_label": target, "n_groups": len(groups),
                          "hits": hit.sum(), "mean_missed_gap": loss.mean(),
                          "prediction_ties": int((selected.sum(axis=1) > 1).sum())})
        fold = groups.assign(train_label=train, score_label=target, training_groups=support,
                             vote_share_12=priorities[:, 0], vote_share_13=priorities[:, 1],
                             vote_share_23=priorities[:, 2], selected_pairs=[names(s) for s in selected],
                             reference_pairs=[names(s) for s in reference], hit=hit, missed_gap=loss)
        fold_rows.append(fold)
    # Disclose the other simple exploratory rules seen during review as context.
    for columns in ([], ["distractor"], ["subset_trio"], ["subset_trio", "distractor"]):
        for rule in ("winner_frequency", "mean_absolute_gap"):
            priorities, _ = lookup_priorities(groups, gaps["m2"], columns, rule)
            hit, loss, selected = group_metrics(gaps["m2"], priorities)
            candidates.append({"stratification": "+".join(columns) or "all_training_templates",
                               "rule": rule, "n_groups": len(groups), "hits": hit.sum(),
                               "mean_missed_gap": loss.mean(), "prediction_ties": int((selected.sum(axis=1) > 1).sum())})
    return pd.DataFrame(summaries), pd.concat(fold_rows, ignore_index=True), pd.DataFrame(candidates)


def stratified_changes(groups, gaps, archived, modal_folds):
    hit_d, loss_d, pick_d = group_metrics(gaps, abs(archived["design"].reshape(-1, 3)))
    hit_c, loss_c, pick_c = group_metrics(gaps, abs(archived["combined"].reshape(-1, 3)))
    winners = maxima(gaps)
    if not (winners.sum(axis=1) == 1).all():
        raise ValueError("Primary M2 winner is no longer unique in all 128 triplets")
    rows = groups.assign(design_hits=hit_d, combined_hits=hit_c, changed=(pick_d != pick_c).any(axis=1),
                         total_excess_loss=loss_c-loss_d, freq_12=winners[:, 0],
                         freq_13=winners[:, 1], freq_23=winners[:, 2])
    primary = modal_folds[modal_folds.train_label.eq("m2") & modal_folds.score_label.eq("m2")]
    rows["design_pair"] = [names(s) for s in pick_d]
    rows = rows.merge(primary[score.GROUP + ["selected_pairs", "hit"]], on=score.GROUP,
                      validate="one_to_one", how="left").rename(columns={"selected_pairs": "modal_pair"})
    by_stratum = rows.groupby(["subset_trio", "distractor"])
    if rows.modal_pair.isna().any() or (by_stratum[["design_pair", "modal_pair"]].nunique() != 1).any().any():
        raise ValueError("A single selected pair per method cannot describe a primary stratum")
    totals = by_stratum.agg(
        n_templates=("template", "nunique"), freq_12=("freq_12", "sum"),
        freq_13=("freq_13", "sum"), freq_23=("freq_23", "sum"), design_hits=("design_hits", "sum"),
        combined_hits=("combined_hits", "sum"), changed=("changed", "sum"),
        total_excess_loss=("total_excess_loss", "sum"), design_pair=("design_pair", "first"),
        modal_pair=("modal_pair", "first"), modal_hits=("hit", "sum")).reset_index()
    per_template = rows.groupby("template")[["design_hits", "combined_hits"]].sum()
    per_template["net_hits"] = per_template.combined_hits - per_template.design_hits
    return totals, per_template.reset_index()


def historical_tables(run):
    pairs = pd.read_csv(run / "historical_pairs.csv")
    calibrated = np.sort(pairs.template.unique())
    rates, distances, coverage = [], [], []
    for minimum in (10, 20, 30, 50):
        measured, _ = historical.summarize(pairs, minimum)
        for row in measured:
            row["threshold_role"] = "primary historical threshold" if minimum == 20 else "planned sensitivity"
        rates.extend(measured)
        qualified = pairs[pairs.complete & pairs.min_variant_n.ge(minimum)]
        delta = qualified.historical_delta_right_minus_left_pct.abs()
        nonties = delta[delta > 0]
        ids = np.sort(qualified.template.unique())
        scored = qualified.loc[nonties.index]
        design, combined = scored.design_credit, scored.design_encoder_credit
        coverage.append({
            "min_responses": minimum,
            "calibrated_templates": len(calibrated),
            "eligible_templates": len(ids),
            "eligible_template_ids": "|".join(map(str, ids)),
            "first_id": ids[0], "last_id": ids[-1],
            "lowest_calibrated_ids_exactly": np.array_equal(ids, calibrated[:len(ids)]),
            "evaluable_pairs": len(scored),
            "design_wrong_combined_correct": (design.eq(0) & combined.eq(1)).sum(),
            "design_correct_combined_wrong": (design.eq(1) & combined.eq(0)).sum(),
            "pairs_with_tied_model_score": (design.eq(0.5) | combined.eq(0.5)).sum(),
        })
        distances.append({"min_responses": minimum, "eligible_pairs": len(delta), "evaluable_pairs": len(nonties),
                          "nonzero_within_2pp": nonties.le(2).sum(), "nonzero_within_5pp": nonties.le(5).sum(),
                          "median_absolute_difference_pp_all_eligible": delta.median()})
    result = pd.DataFrame(rates)
    original = pd.read_csv(run / "historical_metrics.csv")
    pd.testing.assert_frame_equal(result[original.columns].reset_index(drop=True), original,
                                  check_exact=False, rtol=0, atol=1e-12, check_dtype=False)
    return result, pd.DataFrame(distances), pd.DataFrame(coverage)


def historical_contrasts(run, calibration_pairs):
    observed = calibration_pairs.pivot(index=historical.KEY, columns="distractor", values="obs_m2")
    observed = observed[["md", "pd"]].rename(columns={"md": "human_m2_md", "pd": "human_m2_pd"})
    pairs = pd.read_csv(run / "historical_pairs.csv").set_index(historical.KEY)
    if not observed.index.equals(pairs.sort_index().index):
        raise ValueError("Historical and M2 local pair keys differ")
    pairs = pairs.join(observed, validate="one_to_one")
    np.testing.assert_allclose(pairs.human_m2, observed.mean(axis=1).loc[pairs.index], rtol=0, atol=1e-12)
    return pairs.reset_index()


def historical_mixing(pairs):
    sample = pairs[pairs.complete & pairs.min_variant_n.ge(20) & pairs.historical_delta_right_minus_left_pct.ne(0)]
    historical_sign = np.sign(sample.historical_delta_right_minus_left_pct)
    rows = []
    for method in historical.SYSTEMS:
        md, pd_score = sample[method + "_md"], sample[method + "_pd"]
        opposite = ((md * pd_score < 0) & (md.abs() > historical.TIE_ATOL)
                    & (pd_score.abs() > historical.TIE_ATOL))
        for md_weight in (0, 0.5, 1):
            mixed = md_weight * md + (1 - md_weight) * pd_score
            tied = mixed.abs() <= historical.TIE_ATOL
            credit = np.where(tied, 0.5, np.sign(mixed) == historical_sign)
            if md_weight == 0.5:
                np.testing.assert_allclose(credit, sample[method + "_credit"], rtol=0, atol=0)
            rows.append({"method": method, "min_responses": 20, "md_weight": md_weight,
                         "templates": sample.template.nunique(), "evaluable_pairs": len(sample),
                         "opposite_signs": opposite.sum(), "predicted_ties": tied.sum(),
                         "direction_credit": credit.sum()})
    return pd.DataFrame(rows)


def historical_index_rule(pairs):
    # Each local pair contributes one M2 vote after averaging its signed MD and PD contrasts.
    grouped = pairs.groupby("template", sort=True).human_m2
    counts = pd.DataFrame({"higher_index_harder": grouped.agg(lambda x: (x < -historical.TIE_ATOL).sum()),
                           "lower_index_harder": grouped.agg(lambda x: (x > historical.TIE_ATOL).sum()),
                           "tied": grouped.agg(lambda x: (x.abs() <= historical.TIE_ATOL).sum())})
    folds = counts.sum() - counts
    folds["training_templates"] = len(counts) - 1
    folds["predicted_sign"] = np.sign(folds.lower_index_harder - folds.higher_index_harder)
    predictions = pairs.template.map(folds.predicted_sign)
    earlier = pairs.historical_delta_right_minus_left_pct
    index_credit = np.where(predictions.eq(0), 0.5, predictions.eq(np.sign(earlier)))
    scored = pairs.assign(index_credit=index_credit).loc[earlier.notna() & earlier.ne(0)].copy()
    scored["combined_minus_index"] = scored.design_encoder_credit - scored.index_credit
    results = []
    for minimum in (10, 20, 30, 50):
        eligible = scored[scored.complete & scored.min_variant_n.ge(minimum)]
        by_template = eligible.groupby("template", sort=True).combined_minus_index.agg(["sum", "count"])
        draws = np.random.default_rng(historical.SEED).integers(
            len(by_template), size=(historical.REPLICATES, len(by_template)))
        draws_pp = (100 * by_template["sum"].to_numpy()[draws].sum(axis=1)
                    / by_template["count"].to_numpy()[draws].sum(axis=1))
        low, high = np.quantile(draws_pp, [0.025, 0.975])
        results.append({"min_responses": minimum, "templates_with_evaluable_pairs": len(by_template),
                        "evaluable_pairs": len(eligible), "index_credit": eligible.index_credit.sum(),
                        "design_credit": eligible.design_credit.sum(), "combined_credit": eligible.design_encoder_credit.sum(),
                        "combined_minus_index_pp": 100 * eligible.combined_minus_index.mean(),
                        "ci_lower_pp": low, "ci_upper_pp": high})
    return folds.rename_axis("heldout_template").reset_index(), pd.DataFrame(results)


def location_contrasts(pairs, stats_path):
    """Reconstruct locations from the same digest-checked item estimates used for prediction."""
    if sha256(stats_path.read_bytes()).hexdigest() != STATS_SHA256:
        raise ValueError("Unexpected SHA-256 digest for tutorials/stats.csv")
    stats = pd.read_csv(stats_path).set_index("item_id")
    if len(stats) != 384 or not stats.index.is_unique or not stats.alpha.gt(0).all():
        raise ValueError("Invalid source discrimination or item IDs")
    locations = stats.beta / stats.alpha
    if not np.isfinite(locations.to_numpy()).all():
        raise ValueError("Non-finite M2 item locations")
    for side in ("left", "right"):
        items = stats.loc[pairs[side + "_id"]]
        keys = items[["item", "distractor", "shape_set"]].to_numpy()
        if not np.array_equal(keys, pairs[["template", "distractor", side + "_shape"]].to_numpy()):
            raise ValueError("Source item metadata disagree with the archived pairs")
        np.testing.assert_allclose(items.beta, pairs[side + "_beta_m2"], rtol=0, atol=score.TOL)
    return locations.loc[pairs.left_id].to_numpy() - locations.loc[pairs.right_id].to_numpy()


def scale_sensitivity(pairs, groups, matrices, archived, stats_path):
    beta = pairs.obs_m2.to_numpy()
    location = location_contrasts(pairs, stats_path)
    templates = pairs.template.to_numpy()
    predictions = {"beta": archived, "b": {
        method: ridge_folds(x, location, templates, np.full(x.shape[1], 10.0))
        for method, x in matrices.items()}}
    n_templates = groups.template.nunique()
    draws = np.random.default_rng(score.SEED).integers(n_templates, size=(10000, n_templates))
    baseline_winners = maxima(abs(beta.reshape(-1, 3)))
    rows = []
    for train_scale, test_scale, target in (("beta", "beta", beta), ("beta", "b", location), ("b", "b", location)):
        gaps = abs(target.reshape(-1, 3))
        reference = maxima(gaps)
        row = {"train_scale": train_scale, "score_scale": test_scale, "templates": n_templates,
               "triplets": len(groups), "pairs": len(pairs),
               "reference_changes_vs_beta": (reference != baseline_winners).any(axis=1).sum(),
               "reference_ties": (reference.sum(axis=1) > 1).sum(),
               "sign_changes_vs_beta": (np.sign(target) != np.sign(beta)).sum()}
        outcomes = {}
        for method, prediction in predictions[train_scale].items():
            hit, loss, selected = group_metrics(gaps, abs(prediction.reshape(-1, 3)))
            outcomes[method] = (hit, loss)
            row[method + "_hits"] = hit.sum()
            row[method + "_mean_missed_gap"] = loss.mean()
            old = maxima(abs(archived[method].reshape(-1, 3)))
            row[method + "_choice_changes_vs_beta_fit"] = (selected != old).any(axis=1).sum()
        design_hits, design_loss = outcomes["design"]
        combined_hits, combined_loss = outcomes["combined"]
        for key, values in (("hit_delta_pp", 100 * (combined_hits - design_hits)),
                            ("loss_delta", combined_loss - design_loss)):
            by_template = pd.Series(values).groupby(groups.template, sort=True).mean()
            row[key], row[key + "_low"], row[key + "_high"] = score.estimate(by_template, draws)
        rows.append(row)
    return pd.DataFrame(rows)


def precision_table(pairs, groups, archived):
    source_pairs = []
    for side in ("left", "right"):
        item_values = pairs[[f"{side}_id", f"{side}_beta_m2", f"{side}_summary_m2"]].copy()
        item_values.columns = ["id", "stats_m2", "summary_m2"]
        source_pairs.append(item_values)
    distinct = pd.concat(source_pairs).drop_duplicates().set_index("id")
    if not distinct.index.is_unique:
        raise ValueError("Inconsistent released difficulties for an item")
    item_delta = abs(distinct.stats_m2 - distinct.summary_m2)
    obs = abs(pairs.obs_m2.to_numpy().reshape(-1, 3))
    mean_gap = abs((pairs.left_summary_m2 - pairs.right_summary_m2).to_numpy().reshape(-1, 3))
    primary_winners = maxima(obs)
    changed = (maxima(mean_gap) != primary_winners).any(axis=1)
    example = groups.index[groups.template.eq(78) & groups.distractor.eq("pd")].item()
    out = []
    for source, gap in [("tutorials/stats.csv:beta", obs), ("3pl_m2_summary.tsv:Mean(beta[i])", mean_gap)]:
        is_summary = source.startswith("3pl")
        winners = maxima(gap)
        row = {"source": source, "n_variants": len(distinct), "n_groups": len(groups),
               "n_variant_differences_vs_primary": int(item_delta.ne(0).sum()) if is_summary else 0,
               "max_abs_difference_vs_primary": item_delta.max() if is_summary else 0,
               "n_different_winner_sets_vs_primary": int(changed.sum()) if is_summary else 0,
               "example_template": 78, "example_distractor": "pd", "example_reference_pairs": names(winners[example])}
        for method, signed in archived.items():
            hit, _, _ = group_metrics(gap, abs(signed.reshape(-1, 3)))
            row[f"{method}_hits_fixed"] = hit.sum()
        out.append(row)
    return pd.DataFrame(out)


def added_checks(run, pairs, groups, matrices, archived, gaps, modal):
    """Post hoc checks of loss, reference dependence and model specification."""
    ids = pairs.template.to_numpy()
    target = pairs.obs_m2.to_numpy()
    observed = gaps["m2"]
    n = groups.template.nunique()
    keys = groups[score.GROUP]
    assert n == 64 and np.array_equal(groups.template, np.repeat(groups.template.unique(), 2))
    draws = np.random.default_rng(score.SEED).integers(n, size=(10000, n))

    def difference(a, b):
        result = {}
        for i, (scale, suffix) in enumerate(((100, "pp"), (1, "beta"))):
            means = (a[i] - b[i]).reshape(n, 2).mean(axis=1)
            est = score.estimate(means, draws)
            result.update({k + "_" + suffix: scale * v
                           for k, v in zip(("delta", "low", "high"), est)})
        return result

    def metrics(pred):
        return group_metrics(observed, abs(pred.reshape(-1, 3)))

    design, combined = (metrics(archived[k]) for k in ("design", "combined"))
    audit = groups.copy()
    for col, val in zip(("gap_12", "gap_13", "gap_23"), observed.T):
        audit[col] = val
    for key in ("m2", "m2b"):
        audit["winner_" + key] = list(map(names, maxima(gaps[key])))
    for key, (hit, loss, chosen) in (("D", design), ("DI", combined)):
        audit["chosen_" + key] = list(map(names, chosen))
        audit["hit_" + key], audit["loss_" + key] = hit, loss
    audit["loss_DI_minus_D"] = combined[1] - design[1]
    assert all((z.sum(axis=1) == 1).all() for z in
               (maxima(observed), maxima(gaps["m2b"]), design[2], combined[2]))
    audit["outcome"] = np.select(
        [audit.chosen_D == audit.chosen_DI, audit.hit_D == 1, audit.hit_DI == 1],
        ["same", "D_only", "DI_only"], default="both_miss")

    specs = []
    for definition, penalties in (("with_interaction", (.1, 1, 10, 100, 1000, 10000)),
                                  ("shape_only", (10,))):
        for penalty in penalties:
            fits = []
            for method in ("design", "combined"):
                x = matrices[method]
                if definition == "shape_only":
                    x = np.column_stack((x[:, :9], x[:, 18:]))
                fitted = ridge_folds(x, target, ids, np.full(x.shape[1], float(penalty)))
                fits.append(metrics(fitted))
            d, di = fits
            specs.append({"design": definition, "lambda": penalty, "D_hits": d[0].sum(),
                          "DI_hits": di[0].sum(), "D_mean": d[1].mean(), "DI_mean": di[1].mean(),
                          "switches": (d[2] != di[2]).any(axis=1).sum(), **difference(di, d)})

    def align(rows, columns):
        merged = keys.merge(rows[score.GROUP + columns], how="left", on=score.GROUP,
                            sort=False, validate="one_to_one")
        assert merged[score.GROUP].equals(keys) and not merged.isna().any().any()
        return tuple(merged[c].to_numpy() for c in columns)

    image = pd.read_csv(run / "groups.csv").query("scenario == 'primary' and method == 'encoder'")
    signed, direct = (align(image[image["head"].eq(k)], ["top1", "regret"])
                      for k in ("abs_signed", "direct"))
    freq = align(modal.query("train_label == 'm2' and score_label == 'm2'"), ["hit", "missed_gap"])
    secondary = []
    for label, a, b in (("D+I", combined, design), ("I signed", signed, design),
                        ("I direct", direct, design), ("frequency", freq, design),
                        ("I signed vs I direct", signed, direct)):
        secondary.append({"vs_D_unless_specified": label, "hits": a[0].sum(),
                          "mean_loss": a[1].mean(), **difference(a, b)})
    return {"selection_audit": audit, "common_penalties": pd.DataFrame(specs),
            "secondary_contrasts": pd.DataFrame(secondary)}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Directory of completed primary analysis outputs")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for revision diagnostic CSVs")
    parser.add_argument("--stats", type=Path, required=True, help="Pinned tutorials/stats.csv in the input cache")
    args = parser.parse_args()
    pairs, groups, matrices, archived = read_inputs(args.run_dir)
    gaps = {label: abs(pairs["obs_" + label].to_numpy().reshape(-1, 3)) for label in ("m2", "m2b")}
    tables = {}
    tables["deletion"], tables["penalty"] = deletion_and_penalty(pairs, matrices, archived)
    tables["modal_summary"], tables["modal_folds"], tables["modal_candidates"] = lookup_tables(groups, gaps)
    tables["strata"], tables["template_hit_changes"] = stratified_changes(groups, gaps["m2"], archived, tables["modal_folds"])
    thresholds, proximity, coverage = historical_tables(args.run_dir)
    tables["historical_thresholds"] = thresholds
    tables["historical_proximity"] = proximity
    tables["historical_coverage"] = coverage
    tables["precision"] = precision_table(pairs, groups, archived)
    earlier = historical_contrasts(args.run_dir, pairs)
    tables["historical_mixing"] = historical_mixing(earlier)
    tables["historical_index_folds"], tables["historical_index_thresholds"] = historical_index_rule(earlier)
    tables["scale_sensitivity"] = scale_sensitivity(pairs, groups, matrices, archived, args.stats)
    tables.update(added_checks(args.run_dir, pairs, groups, matrices, archived, gaps, tables["modal_folds"]))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        # Nine decimals exceed the precision used in the manuscript and avoid
        # reporting machine-dependent last-bit variation in summary estimates.
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.9f")
        print(f"{name}.csv  {len(table)} rows")


if __name__ == "__main__":
    main()
