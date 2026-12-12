"""Generate item features, frozen template folds, and all MaRs out-of-fold contrasts.

Usage: python analysis/predict.py --cache cache --out results --device cpu
Input files are item-level public summaries/stimuli and frozen public weights.
"""
import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd
import PIL
import torch
import torchvision

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import baseline
import encoder

GITHUB = "https://raw.githubusercontent.com/ndawlab/mars-irt/"
SUMMARY_HASHES = {
    "m2": "8b5417c15b1fe4b17548c191b6e64aa4a69d9966971906b8e9053ab5fdae8580",
    "m2b": "3a15b0e181db5c25237a527ef0157f972f8e23c907cb6d431198d64556a8bc79",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def obtain(cache, name, url, expected=None):
    path = cache / name
    if not path.is_file():
        with urllib.request.urlopen(url, timeout=90) as response:
            path.write_bytes(response.read())
    if expected and sha(path) != expected:
        raise ValueError(f"Input checksum mismatch for {name}")
    return path


def precision(text_values):
    values = [Decimal(value).normalize() for value in text_values]
    return {
        "digits_after_decimal_histogram": dict(Counter(max(0, -v.as_tuple().exponent) for v in values)),
        "max_significant_digits": max(len(v.as_tuple().digits) for v in values),
    }


def label_table(cache, model, inputs):
    filename = f"3pl_{model}_summary.tsv"
    url = f"{GITHUB}{baseline.MAIN}/03_Calibration/stan_results/{filename}"
    path = obtain(cache, filename, url, SUMMARY_HASHES[model])
    inputs[filename] = {"sha256": sha(path), "url": url}
    raw = pd.read_csv(path, sep="\t", dtype=str)
    beta = raw[raw.name.str.fullmatch(r"beta\[\d+\]")].copy()
    beta["id"] = beta.name.str.extract(r"(\d+)")[0].astype(int)
    assert len(beta) == beta.id.nunique() == 384
    return beta.set_index("id").Mean.astype(float), precision(beta.Mean)


def fold_table(rows, paths, left, right):
    assert np.array_equal(rows.item.to_numpy()[left], rows.item.to_numpy()[right])
    assert np.array_equal(rows.distractor.to_numpy()[left], rows.distractor.to_numpy()[right])
    assert np.all(rows.shape_set.to_numpy()[left] < rows.shape_set.to_numpy()[right])
    folds = []
    templates = sorted(rows.item.unique())
    for item in templates:
        held = rows.item.to_numpy() == item
        train_paths = set(itertools.chain.from_iterable(p for x, p in zip(held, paths) if not x))
        test_paths = set(itertools.chain.from_iterable(p for x, p in zip(held, paths) if x))
        assert held.sum() == 6 and not train_paths.intersection(test_paths)
        assert held[left].sum() == 6 and (~held[left]).sum() == 378
        folds.append({"heldout_template": item, "n_train_templates": 63, "n_test_templates": 1,
                      "train_contrasts": 378, "test_contrasts": 6,
                      "shared_stimulus_paths": 0,
                      "train_templates": ",".join(str(t) for t in templates if t != item)})
    return pd.DataFrame(folds)


def csv_atomic(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def contrasts(common, methods, target_vec, templates, left, right, train_label, checks):
    blocks = []
    for method, attributes in methods.items():
        if method == "null":
            signed = np.zeros(len(templates))
            direct = np.zeros(len(templates))
            for t in np.unique(templates):
                held = templates == t
                direct[held] = np.median(abs(target_vec[~held]))
        else:
            delta = attributes[left] - attributes[right]
            signed = baseline.heldout_ridge(delta, target_vec, templates)
            direct = np.maximum(0, baseline.heldout_ridge(delta, abs(target_vec), templates, absolute=True))
            reverse = baseline.heldout_ridge(-delta, -target_vec, templates)
            assert np.allclose(signed, -reverse, rtol=0, atol=1e-10)
            checks[f"{train_label}_{method}_max_reverse_error"] = float(np.max(np.abs(signed + reverse)))
        block = common.assign(method=method, train_label=train_label, pred_signed=signed,
                              pred_direct=direct, pred_abs_signed=np.abs(signed))
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def run(cache, out, device):
    start = time.monotonic()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.cuda.synchronize()
    out.mkdir(parents=True, exist_ok=True)
    baseline.download_inputs(cache)
    inputs = {name: {"sha256": sha(cache/name), "url": GITHUB + source}
              for name, (source, _) in baseline.INPUTS.items()}
    script_url = GITHUB + baseline.CALIBRATION + "/app/static/js/mars-experiment.js"
    source_path = obtain(cache, "mars-experiment.js", script_url,
                         "c31e8d78b475d0e246d660833ff2de6dce11ac584ed18feab933195ad126e153")
    script = source_path.read_text()
    assert "correct: 0" in script and "randomize_choice_order: true" in script
    inputs[source_path.name] = {"url": script_url, "sha256": sha(source_path)}
    rows, paths, images, counts = baseline.join_inputs(cache)
    m2, m2_prec = label_table(cache, "m2", inputs)
    m2b, m2b_prec = label_table(cache, "m2b", inputs)
    main = rows.beta.to_numpy()
    summary_main = m2.loc[rows.item_id].to_numpy()
    alt = m2b.loc[rows.item_id].to_numpy()
    assert np.all(np.isfinite(alt)) and np.max(np.abs(main-summary_main)) <= 0.00501
    assert all(len(p) == 5 and "_T1_" in p[1] for p in paths)
    left,right = baseline.contrast_indices(rows)
    folds = fold_table(rows, paths, left, right)
    csv_atomic(folds, out/"folds.csv")
    templates = rows.item.to_numpy()[left]
    common = pd.DataFrame({
        "template": templates, "heldout_template": templates,
        "distractor": rows.distractor.to_numpy()[left],
        "left_shape": rows.shape_set.to_numpy()[left], "right_shape": rows.shape_set.to_numpy()[right],
        "left_id": rows.item_id.to_numpy()[left], "right_id": rows.item_id.to_numpy()[right],
        "left_beta_m2": main[left], "right_beta_m2": main[right],
        "left_beta_m2b": alt[left], "right_beta_m2b": alt[right],
        "left_summary_m2": summary_main[left], "right_summary_m2": summary_main[right],
        "obs_m2": main[left]-main[right], "obs_m2b": alt[left]-alt[right],
    })
    assert common.groupby(["template","distractor"]).size().eq(3).all()
    assert len(common) == 384
    toy_delta = np.abs(np.array([-.4-.1,-.4-.8,.1-.8]))
    toy_pred = np.array([0,1,1])
    toy_hit = baseline.identify_largest(toy_delta,toy_pred,np.zeros(3,int))[0]
    toy_regret = np.max(toy_delta)-np.mean(toy_delta[toy_pred==toy_pred.max()])
    assert toy_hit == 0.5 and np.isclose(toy_regret,0.25)
    overlap = baseline.check_image_overlap(rows, paths, images)
    costs = {"R001_input_and_fold_checks_seconds": time.monotonic()-start}
    mark = time.monotonic()
    pixels = np.array([baseline.describe_stimulus([images[p] for p in group]) for group in paths])
    reversed_pixels = np.array([baseline.describe_stimulus([images[p] for p in (g[:2] + g[:1:-1])])
                                for g in paths])
    pixel_delta = float(np.max(np.abs(pixels-reversed_pixels)))
    assert pixel_delta < 1e-10
    subsets = np.eye(9)[rows.shape_subset-1]
    design = np.column_stack([subsets, subsets*rows.distractor.eq("md").to_numpy()[:,None]])
    checks = {"toy_hit": float(toy_hit), "toy_regret": float(toy_regret),
              "max_pixel_change_reverse_distractor_order": pixel_delta}
    outputs = []
    targets = {"m2": common.obs_m2.to_numpy(), "m2b": common.obs_m2b.to_numpy()}
    for label, y in targets.items():
        outputs.append(contrasts(common, {"null":None, "design":design,
                                          "design_pixels":np.column_stack([design,pixels])},
                                 y,templates,left,right,label,checks))
    costs["R002_baselines_and_M2b_refit_seconds"] = time.monotonic()-mark
    mark = time.monotonic()
    vectors = encoder.encode_original_images(cache, paths, device)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds_inference = time.monotonic()-mark
    learned = np.array([encoder.describe_relations(group,vectors) for group in paths])
    feature_delta = 0.0
    for perm in itertools.permutations(range(2,5)):
        permuted = np.array([encoder.describe_relations(g[:2]+[g[i] for i in perm],vectors) for g in paths])
        feature_delta = max(feature_delta,float(np.max(abs(permuted-learned))))
    assert feature_delta < 1e-10
    checks["max_encoder_change_all_distractor_permutations"] = feature_delta
    for label, y in targets.items():
        outputs.append(contrasts(common, {"design_encoder":np.column_stack([design,learned]),"encoder":learned},
                                 y,templates,left,right,label,checks))
    weights_path = cache/encoder.WEIGHTS.url.split("/")[-1]
    inputs[weights_path.name] = {"url": encoder.WEIGHTS.url, "sha256": sha(weights_path)}
    predictions = pd.concat(outputs,ignore_index=True)
    keys = ["template","distractor","left_shape","right_shape","method","train_label"]
    assert not predictions.duplicated(keys).any() and len(predictions) == 384*5*2
    assert predictions.groupby(["train_label","method"]).size().eq(384).all()
    assert not predictions.isna().any().any()
    checks["pilot_reproduction"] = {}
    pilot_failures = []
    for method, expected in {"design":52, "design_encoder":46, "encoder":57}.items():
        block = predictions[(predictions.train_label=="m2") & (predictions.method==method)]
        score = baseline.identify_largest(abs(block.obs_m2.to_numpy()), abs(block.pred_signed.to_numpy()),
                                          block.groupby(["template","distractor"],sort=True).ngroup().to_numpy())
        mae = np.abs(block.obs_m2-block.pred_signed).mean()
        if not np.isclose(score.sum(), expected):
            pilot_failures.append(f"{method}: {score.sum():g} hits (pilot {expected})")
        if method == "design" and not np.isclose(mae, 0.4797, atol=0.0001):
            pilot_failures.append(f"design: signed MAE {mae:.8g} (pilot 0.4797)")
        checks["pilot_reproduction"][method] = {"top1_count_out_of_128":float(score.sum()),"signed_MAE":float(mae)}
    checks["pilot_validation_failures"] = pilot_failures
    features = rows[["item_id","item","distractor","shape_set","shape_subset"]].copy()
    pixel_names = [f"pixel_{role}_{attribute}" for role in ["puzzle","target","mean_distractor"]
                   for attribute in ["mean_intensity","sd_intensity","channel_range","variation","edge_density"]]
    pixel_names += [f"pixel_{kind}_{stat}" for kind in ["target_distractor_abs","target_distractor_color"]
                    for stat in ["min","mean"]]
    encoder_names = ["embedding_puzzle_target"] + [f"embedding_{role}_{stat}" for role in
                     ["puzzle_distractor","target_distractor","distractor_distractor"] for stat in ["min","mean","max"]]
    feature_table = pd.concat([features,pd.DataFrame(pixels,columns=pixel_names),
                               pd.DataFrame(learned,columns=encoder_names)],axis=1)
    csv_atomic(feature_table, out/"features.csv")
    csv_atomic(predictions.sort_values(keys), out/"predictions.csv")
    costs["R003_encoder_and_M2b_refit_seconds"] = time.monotonic()-mark
    costs["feature_inference_seconds_including_preprocessing"] = seconds_inference
    costs["elapsed_total_seconds"] = time.monotonic()-start
    qa = {
        "run_started": started, "run_finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python":sys.version, "python_executable":Path(sys.executable).name, "platform":platform.platform(),
                        "numpy":np.__version__, "pandas":pd.__version__, "pillow":PIL.__version__,
                        "torch":torch.__version__, "torchvision":torchvision.__version__, "cuda":torch.version.cuda,
                        "device":device, "device_name":torch.cuda.get_device_name() if device=="cuda" else platform.machine()},
        "timing":costs, "joint_counts":counts, "cross_template_pixel_identity_64px":overlap,
        "label_precision": {"stats_beta":precision(pd.read_csv(cache/"stats.csv",dtype=str).beta),
                            "m2_summary_mean":m2_prec, "m2b_summary_mean":m2b_prec},
        "checks":checks, "inputs":inputs,
        "code_sha256": {p.name:sha(p) for p in [Path(__file__), HERE/"baseline.py", HERE/"encoder.py"]},
        "output_sha256": {p.name:sha(p) for p in [out/"predictions.csv", out/"folds.csv",out/"features.csv"]},
        "seed_and_fitting": "Fixed weights, no fine-tuning, deterministic ridge alpha=10; no random split.",
        "preprocessing":str(encoder.WEIGHTS.transforms()),
    }
    (out/"inputs_qa.json").write_text(json.dumps(qa,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    if pilot_failures:
        raise ValueError(f"Pilot check failed. Computed predictions and QA are in {out}: "
                         + ", ".join(pilot_failures))
    print(json.dumps({"reproduced":checks["pilot_reproduction"],"seconds":costs}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run(args.cache or Path(temp), args.out, args.device)
