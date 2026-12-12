"""Reproduce the MaRs-IB clone-contrast audit with Python, numpy, pandas and Pillow.

Run python baseline.py > baseline.json. Downloads only stimulus images and item tables;
--cache PATH can point to a persistent directory holding the three pinned inputs.
"""

import argparse
from collections import defaultdict
import hashlib
import io
import itertools
import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


MAIN = "04eecdaf77d0ee657c65351eab5ed9e744b1ce14"
CALIBRATION = "2ba65518b018191ac8196e8e5754a1bffafaf85e"
INPUTS = {
    "stats.csv": (MAIN + "/tutorials/stats.csv",
                  "8755deb8e680905c89881b15c1d616339baa444f05c584a5e47dc136b1883bbb"),
    "features.csv": (MAIN + "/tutorials/features.csv",
                     "fd5b8791c4d8539a2d7fe66b1d4f7e143e0f7418193de17f1675a33fa9651a8e"),
    "is3.tar.gz": (CALIBRATION + "/app/static/img/is3.tar.gz",
                   "86146f451a0ebae29d3fe5f9fdc10b2683d4d4b251ba6a841adec58a139f9908"),
}
RIDGE_ALPHA = 10.0


def download_inputs(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for filename, (relative_url, digest) in INPUTS.items():
        target = cache / filename
        if not target.exists():
            url = "https://raw.githubusercontent.com/ndawlab/mars-irt/" + relative_url
            with urllib.request.urlopen(url, timeout=60) as source:
                target.write_bytes(source.read())
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected content for {filename}")


def stimulus_paths(row):
    # app/static/js/mars-experiment.js maps the test form to the *actual* shape set.
    orders = [(3, 1, 2), (2, 3, 1), (1, 2, 3)]
    form = next(index for index, order in enumerate(orders, 1)
                if order[(row.item - 1) % 3] == row.shape_set)
    stem = f"is3/tf{form}/tf{form}_{row.item}_"
    choices = [f"{stem}T{i}_ss{row.shape_set}_{row.distractor}.jpeg" for i in range(1, 5)]
    return [f"{stem}M_ss{row.shape_set}.jpeg", *choices]


def join_inputs(cache):
    stats = pd.read_csv(cache / "stats.csv")
    features = pd.read_csv(cache / "features.csv")
    keys = ["item_id", "item", "shape_set", "distractor"]
    rows = stats.merge(features, on=keys, validate="one_to_one").sort_values(keys).reset_index(drop=True)
    paths = [stimulus_paths(row) for row in rows.itertuples()]
    assert paths[0][0] == "is3/tf2/tf2_6_M_ss1.jpeg"
    needed = {name for group in paths for name in group}
    images = {}
    with tarfile.open(cache / "is3.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.name in needed:
                with Image.open(io.BytesIO(archive.extractfile(member).read())) as image:
                    resized = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                    images[member.name] = np.asarray(resized, dtype=float) / 255.0
    assert images.keys() == needed
    sizes = rows.groupby(["item", "distractor"]).shape_set.nunique()
    assert np.isfinite(rows.beta).all() and sizes.eq(3).all()
    counts = {
        "stat_rows": len(stats), "design_rows": len(features), "joint_rows": len(rows),
        "unique_matched_images": len(images), "templates": int(rows.item.nunique()),
        "complete_triplets": len(sizes), "contrasts": len(sizes) * 3,
    }
    assert counts == dict(stat_rows=384, design_rows=384, joint_rows=384,
                          unique_matched_images=1728, templates=64, complete_triplets=128, contrasts=384)
    return rows, paths, images, counts


def visual_complexity(image):
    intensity = image.mean(axis=2)
    boundaries = [np.abs(np.diff(image, axis=axis)).mean(axis=2) for axis in (0, 1)]
    variation = np.mean([change.mean() for change in boundaries])
    edge_density = np.mean([(change > 0.1).mean() for change in boundaries])
    return [intensity.mean(), intensity.std(), np.ptp(image, axis=2).mean(), variation, edge_density]


def describe_stimulus(images):
    puzzle, target, *distractors = images
    # Only the designer's key is needed. The three wrong options are exchangeable.
    pixel_distance = [np.abs(target - option).mean() for option in distractors]
    color_distance = [np.abs(target.mean(axis=(0, 1)) - option.mean(axis=(0, 1))).mean()
                      for option in distractors]
    return np.r_[visual_complexity(puzzle), visual_complexity(target),
                 np.mean([visual_complexity(option) for option in distractors], axis=0),
                 np.min(pixel_distance), np.mean(pixel_distance),
                 np.min(color_distance), np.mean(color_distance)]


def check_image_overlap(rows, paths, images):
    digests = {name: hashlib.sha256(image.tobytes()).digest() for name, image in images.items()}
    result = {}
    for role, places in {"puzzles": [0], "keyed_choices": [1], "all_choices": [1, 2, 3, 4]}.items():
        seen_in = defaultdict(set)
        for row, filenames in zip(rows.itertuples(), paths):
            for place in places:
                seen_in[digests[filenames[place]]].add(row.item)
        result[role] = {"distinct_64px_images": len(seen_in),
                        "seen_in_multiple_templates": sum(len(templates) > 1 for templates in seen_in.values())}
    return result


def contrast_indices(rows):
    pairs = []
    for _, block in rows.groupby(["item", "distractor"]):
        indices = block.sort_values("shape_set").index
        pairs.extend(itertools.combinations(indices, 2))
    return np.asarray(pairs).T


def heldout_ridge(features, target, templates, absolute=False):
    prediction = np.zeros(len(target))
    for item in np.unique(templates):
        test = templates == item
        train = ~test
        # Signed targets use a zero intercept, so reversing a pair reverses its
        # prediction. Absolute targets use centered features and an intercept.
        matrix = np.abs(features) if absolute else features
        if absolute:
            matrix = matrix - matrix[train].mean(axis=0)
        scale = np.sqrt((matrix[train] ** 2).mean(axis=0))
        scaled = matrix / np.where(scale > 1e-10, scale, 1.0)
        design = scaled[train]
        penalty = RIDGE_ALPHA * np.eye(design.shape[1])
        intercept = target[train].mean() if absolute else 0
        coef = np.linalg.solve(design.T @ design + penalty, design.T @ (target[train] - intercept))
        prediction[test] = scaled[test] @ coef + intercept
    return prediction


def identify_largest(target, predictions, groups):
    scores = []
    for group in np.unique(groups):
        outcomes = target[groups == group]
        estimates = predictions[groups == group]
        winners = np.isclose(estimates, estimates.max(), rtol=0, atol=1e-10)
        correct = np.isclose(outcomes, outcomes.max(), rtol=0, atol=1e-10)
        scores.append(correct[winners].mean())
    return np.asarray(scores)


def run(cache):
    download_inputs(cache)
    rows, paths, images, counts = join_inputs(cache)
    visuals = np.asarray([describe_stimulus([images[name] for name in group]) for group in paths])
    # Published shape_subset denotes one of nine physical shape subsets. Include its
    # interaction with distractor type. All other rule counts cancel within a pair.
    subsets = np.eye(9)[rows.shape_subset - 1]
    design = np.column_stack([subsets, subsets * rows.distractor.eq("md").to_numpy()[:, None]])
    left, right = contrast_indices(rows)
    templates = rows.item.to_numpy()[left]
    target = rows.beta.to_numpy()[left] - rows.beta.to_numpy()[right]
    features = {"design": design, "pixels": visuals, "design_and_pixels": np.column_stack([design, visuals])}
    predictions = {"equal_difficulty": np.zeros_like(target)}
    expected_size = np.zeros_like(target)
    for item in np.unique(templates):
        expected_size[templates == item] = np.median(np.abs(target[templates != item]))
    sizes = {"training_median": expected_size}
    for model, matrix in features.items():
        differences = matrix[left] - matrix[right]
        predictions[model] = heldout_ridge(differences, target, templates)
        sizes["abs_signed_" + model] = np.abs(predictions[model])
        sizes["direct_" + model] = np.maximum(heldout_ridge(differences, np.abs(target), templates, absolute=True), 0)

    items = np.unique(templates)
    sample = np.random.default_rng(20261211).integers(0, len(items), size=(10000, len(items)))
    errors = {}
    metrics = {}
    for model, pred in predictions.items():
        loss = np.abs(target - pred)
        errors[model] = np.asarray([loss[templates == item].mean() for item in items])
        direction = np.sign(target) * np.sign(pred)
        direction = direction[target != 0]
        metrics[model] = {
            "mae": float(loss.mean()),
            "concordance_half_credit_for_predicted_tie": float(np.mean((direction + 1) / 2)),
        }
    gain = {}
    for reference, candidate in [("equal_difficulty", "design"), ("equal_difficulty", "pixels"),
                                 ("equal_difficulty", "design_and_pixels"), ("design", "design_and_pixels")]:
        deltas = errors[reference] - errors[candidate]
        gain[f"{reference}_minus_{candidate}"] = {
            "mae_gain": float(deltas.mean()),
            "template_bootstrap_95pct": np.quantile(deltas[sample].mean(axis=1), [.025, .975]).tolist(),
        }
    groups = np.repeat(np.arange(len(target) // 3), 3)
    group_templates = templates[::3]
    assert np.all(templates == np.repeat(group_templates, 3))
    size_metrics = {}
    for model, predicted_size in sizes.items():
        loss = np.abs(np.abs(target) - predicted_size)
        delta = np.abs(np.abs(target) - expected_size) - loss
        template_gains = np.array([delta[templates == item].mean() for item in items])
        wins = identify_largest(np.abs(target), predicted_size, groups)
        wins_per_template = np.asarray([wins[group_templates == item].mean() for item in items])
        size_metrics[model] = {
            "mae": float(loss.mean()),
            "mae_gain_vs_training_median_95pct": np.quantile(template_gains[sample].mean(axis=1), [.025, .975]).tolist(),
            "largest_of_three_pair_accuracy": float(wins.mean()),
            "largest_of_three_pair_accuracy_95pct": np.quantile(wins_per_template[sample].mean(axis=1), [.025, .975]).tolist(),
        }
    return {
        "inputs": INPUTS, "joint_counts": counts, "pixel_overlap": check_image_overlap(rows, paths, images),
        "labels": "published rounded posterior mean beta",
        "test": "leave one entire template out; three signed pairs per template and distractor type",
        "estimator": f"origin-constrained ridge on training-RMS-scaled feature differences, alpha={RIDGE_ALPHA}",
        "magnitude_estimators": "absolute signed prediction or direct ridge on unsigned feature differences with intercept; negative size truncated at zero",
        "ranking": "top-1 within 128 triplets, exact observed maximum in rounded beta; equal top predicted scores split credit",
        "uncertainty": "paired bootstrap over 64 templates and fixed out-of-fold predictions; no refitting",
        "nonzero_target_pairs": int(np.count_nonzero(target)),
        "metrics": metrics, "paired_mae_gain": gain, "magnitude_metrics": size_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(run(args.cache or Path(temp)), indent=2))
