"""Run the single frozen ResNet-18 audit. Requires baseline.py, torch and torchvision.

python encoder.py [--cache PATH] [--device cpu|cuda] > encoder.json
"""

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import tarfile
import tempfile
import urllib.request

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

import baseline


WEIGHT_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def encode_original_images(cache, paths, device):
    filename = cache / WEIGHTS.url.split("/")[-1]
    if not filename.exists():
        with urllib.request.urlopen(WEIGHTS.url, timeout=60) as source:
            filename.write_bytes(source.read())
    if hashlib.sha256(filename.read_bytes()).hexdigest() != WEIGHT_HASH:
        raise ValueError("Unexpected ResNet-18 weights")
    model = resnet18()
    model.load_state_dict(torch.load(filename, weights_only=True, map_location="cpu"))
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    needed = {name for group in paths for name in group}
    encodings = {}
    batch = []
    names = []
    prepare = WEIGHTS.transforms()

    def flush():
        batch_vectors = model(torch.stack(batch).to(device))
        normalized = torch.nn.functional.normalize(batch_vectors, dim=1)
        encodings.update(zip(names, normalized.cpu().numpy().astype(float)))
        batch.clear()
        names.clear()

    with tarfile.open(cache / "is3.tar.gz", "r|gz") as archive, torch.inference_mode():
        for member in archive:
            if member.name in needed:
                with Image.open(io.BytesIO(archive.extractfile(member).read())) as img:
                    batch.append(prepare(img.convert("RGB")))
                names.append(member.name)
                if len(batch) == 32:
                    flush()
        if batch:
            flush()
    assert encodings.keys() == needed
    return encodings


def describe_relations(names, vectors):
    puzzle, target, *distractors = [vectors[name] for name in names]
    features = [1.0 - np.dot(puzzle, target)]
    groups = [[(puzzle, d) for d in distractors], [(target, d) for d in distractors],
              list(itertools.combinations(distractors, 2))]
    for group in groups:
        distances = [1.0 - np.dot(first, second) for first, second in group]
        features.extend([min(distances), np.mean(distances), max(distances)])
    return features


def run(cache, device):
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    baseline.download_inputs(cache)
    rows, paths, images, counts = baseline.join_inputs(cache)
    encodings = encode_original_images(cache, paths, device)
    learned = np.asarray([describe_relations(group, encodings) for group in paths])
    pixels = np.asarray([baseline.describe_stimulus([images[name] for name in group]) for group in paths])
    subsets = np.eye(9)[rows.shape_subset - 1]
    design = np.column_stack([subsets, subsets * rows.distractor.eq("md").to_numpy()[:, None]])
    candidates = {
        "design": design, "design_and_pixels": np.column_stack([design, pixels]),
        "encoder": learned, "design_and_encoder": np.column_stack([design, learned]),
        "design_pixels_encoder": np.column_stack([design, pixels, learned]),
    }
    left, right = baseline.contrast_indices(rows)
    templates = rows.item.to_numpy()[left]
    target = rows.beta.to_numpy()[left] - rows.beta.to_numpy()[right]
    sizes = np.abs(target)
    groups = np.repeat(np.arange(len(target) // 3), 3)
    group_templates = templates[::3]
    assert np.all(templates == np.repeat(group_templates, 3))
    items = np.unique(templates)
    sample = np.random.default_rng(20261211).integers(0, len(items), size=(10000, len(items)))

    def template_means(values, cluster):
        return np.asarray([values[cluster == item].mean() for item in items])

    def interval(values):
        return np.quantile(values[sample].mean(axis=1), [.025, .975]).tolist()

    metrics = {}
    errors = {}
    top1_scores = {}
    for label, features in candidates.items():
        differences = features[left] - features[right]
        signed = baseline.heldout_ridge(differences, target, templates)
        direct = np.maximum(baseline.heldout_ridge(differences, sizes, templates, absolute=True), 0)
        errors[label] = {"signed": template_means(np.abs(signed - target), templates),
                         "direct_size": template_means(np.abs(direct - sizes), templates)}
        metrics[label] = {"signed_mae": float(errors[label]["signed"].mean()),
                          "signed_direction_accuracy": float(np.mean(np.sign(signed) == np.sign(target))),
                          "direct_size_mae": float(errors[label]["direct_size"].mean()),
                          "size_mae_using_abs_signed": float(np.abs(np.abs(signed) - sizes).mean())}
        top1_scores[label] = {}
        for parameterization, predicted in [("absolute_signed", np.abs(signed)), ("direct_size", direct)]:
            wins = baseline.identify_largest(sizes, predicted, groups)
            metrics[label][parameterization + "_top1"] = float(wins.mean())
            top1_scores[label][parameterization] = template_means(wins, group_templates)
            metrics[label][parameterization + "_top1_95pct"] = interval(top1_scores[label][parameterization])

    gains = {}
    for reference, extended in [("design", "design_and_encoder"), ("design_and_pixels", "design_pixels_encoder"),
                                ("design", "design_pixels_encoder")]:
        gains[reference + "_minus_" + extended] = {}
        for endpoint in ["signed", "direct_size"]:
            delta = errors[reference][endpoint] - errors[extended][endpoint]
            gains[reference + "_minus_" + extended][endpoint] = {
                "mae_gain": float(delta.mean()), "template_bootstrap_95pct": interval(delta)}
    ranking_gain = {}
    for name in ["encoder", "design_and_encoder", "design_pixels_encoder"]:
        ranking_gain[name + "_minus_design"] = {}
        for score in ["absolute_signed", "direct_size"]:
            delta = top1_scores[name][score] - top1_scores["design"][score]
            ranking_gain[name + "_minus_design"][score] = {
                "accuracy_gain": float(delta.mean()), "template_bootstrap_95pct": interval(delta)}
    return {
        "joint_counts": counts, "encoder": "torchvision ResNet18 IMAGENET1K_V1 pooled 512-D",
        "weights_source": WEIGHTS.url, "weight_sha256": WEIGHT_HASH,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "device": device,
        "preprocessing": str(WEIGHTS.transforms()), "features": "ten order-invariant cosine distance relations",
        "features_tuned": False, "outer_split": "leave one of 64 templates out, reuse baseline.py fixed ridge",
        "metrics": metrics, "paired_mae_gain": gains, "paired_top1_gain": ranking_gain,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(run(args.cache or Path(temp), args.device), indent=2))
