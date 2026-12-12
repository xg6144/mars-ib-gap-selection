"""Check inputs and key-matched decisions after a full public-data refit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def by_key(folder, name, keys):
    frame = pd.read_csv(folder / (name + ".csv"), keep_default_na=False)
    frame = frame.set_index(keys)
    if not frame.index.is_unique:
        raise ValueError("Duplicate records in " + name)
    return frame.sort_index()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--refit", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    args = cli.parse_args()
    ref, out = args.reference, args.refit
    if ref.resolve() == out.resolve():
        raise ValueError("Reference and refit must be separate directories")
    sources = read(ref, "inputs_qa")["inputs"]
    if sources != read(out, "inputs_qa")["inputs"]:
        raise ValueError("Input manifest mismatch")
    for name, rec in sources.items():
        if digest(args.cache / name) != rec["sha256"]:
            raise ValueError("Digest mismatch for " + name)
    if read(ref, "historical")["2019_sha256"] != read(out, "historical")["2019_sha256"]:
        raise ValueError("Historical source mismatch")

    keys = ["scenario", "method", "head", "template", "distractor"]
    saved, fitted = [by_key(f, "groups", keys) for f in (ref, out)]
    errors = ["signed_mae", "size_mae"]
    pd.testing.assert_frame_equal(saved.drop(columns=errors), fitted.drop(columns=errors),
                                  check_exact=True)
    history_keys = ["template", "left_shape", "right_shape"]
    a, b = [by_key(f, "historical_pairs", history_keys) for f in (ref, out)]
    cols = [c for c in a.columns if c.endswith("_credit")] + ["complete", "min_variant_n"]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
    keys = ["template", "distractor", "left_shape", "right_shape", "method", "train_label"]
    a, b = [by_key(f, "predictions", keys) for f in (ref, out)]
    scores = ["pred_signed", "pred_direct", "pred_abs_signed"]
    pd.testing.assert_frame_equal(a.drop(columns=scores), b.drop(columns=scores), check_exact=True)
    print("Matched grouped decisions and losses:", len(saved))
    print("Maximum absolute prediction differences (reported, no cut-off):")
    for c in scores:
        print(c, (a[c] - b[c]).abs().max())
    files = sorted(ref.glob("*.csv"))
    print("Byte-identical primary CSVs:", sum(digest(p) == digest(out/p.name) for p in files),
          "of", len(files))


if __name__ == "__main__":
    main()

