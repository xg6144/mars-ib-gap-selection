"""Rebuild the MaRs-IB benchmark from upstream inputs and check the published contrasts."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "analysis"


def stage(script, *args):
    print(f"Running {script}", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3")
    subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)], check=True, env=env)


def get_history(cache):
    from analysis.historical import URL, HISTORICAL_HASH
    path = cache / "early.csv"
    if not path.is_file():
        with urlopen(URL, timeout=90) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != HISTORICAL_HASH:
            raise ValueError("Unexpected OSF item table. Check the source version.")
        path.write_bytes(raw)
    # historical.py checks the digest again, including for user-provided files.
    return path


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_results(out):
    """Regression checks on computed output only. These values never enter the fits."""
    def check(label, actual, expected):
        if not math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{label}: expected {expected}, got {actual}")

    primary = {row["method"]: row for row in rows(out / "scores.csv")
               if row["scenario"] == "primary" and row["head"] == "abs_signed"}
    for model, expected in (("design", 52), ("design_encoder", 46)):
        row = primary[model]
        for field, n in (("templates", 64), ("groups", 128), ("hit_credit", expected)):
            check(f"{model} {field}", row[field], n)
    pair, = [row for row in rows(out / "scores_paired.csv")
             if row["scenario"] == "primary" and row["head"] == "abs_signed"]
    for metric, expected in (("top1_delta", (-.046875, -.1015625, -.0078125)),
                             ("regret_delta", (.0434609375, .0161796875, .0739232421875))):
        for suffix, val in zip(("", "_low", "_high"), expected):
            check(metric + suffix, pair[metric + suffix], val)
    hist = {row["method"]: row for row in rows(out / "historical_metrics.csv")
            if row["min_responses"] == "20"}
    for method, n in (("design", 50), ("design_encoder", 53), ("human_m2", 65)):
        check(f"{method} directions", hist[method]["direction_credit"], n)
        check("historical denominator", hist[method]["evaluable_pairs"], 89)
    audit = rows(out / "diagnostics" / "selection_audit.csv")
    check("triplets", len(audit), 128)
    check("switches", sum(r["chosen_D"] != r["chosen_DI"] for r in audit), 16)
    check("same reference pair", sum(r["winner_m2"] == r["winner_m2b"] for r in audit), 104)
    print("Checks passed: 52 vs 46 hits in 128 triplets, "
          f"{100*float(pair['top1_delta']):.4f} pp, "
          f"missed gap {float(pair['regret_delta']):+.8f} beta.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--out", type=Path, default=Path("results"))
    cli.add_argument("--early-csv", type=Path, help="Local copy of the OSF v6hrb aggregate.")
    cli.add_argument("--pdf", action="store_true", help="Also typeset the supplement.")
    cli.add_argument("--browser", help="Path to Chromium or a compatible headless browser.")
    cli.add_argument("--check-only", action="store_true", help="Check previously generated CSVs.")
    args = cli.parse_args()
    cache, out = args.cache.resolve(), args.out.resolve()
    if args.check_only:
        check_results(out)
        return
    if not __debug__:
        cli.error("Enable Python assertions to run the source and scoring checks.")
    if cache == out:
        cli.error("Choose separate cache and output directories. Both contain features.csv.")
    cache.mkdir(parents=True, exist_ok=True)
    early = args.early_csv or get_history(cache)
    stage("predict.py", "--cache", cache, "--out", out, "--device", args.device)
    stage("score.py", "--directory", out)
    stage("historical.py", "--run-dir", out, "--early-csv", early)
    diagnostics = out / "diagnostics"
    stage("review_diagnostics.py", "--run-dir", out, "--out", diagnostics,
          "--stats", cache / "stats.csv")
    stage("build_tables.py", "--run", out, "--out", out / "tables")
    stage("plot_figures.py", "--run-dir", out, "--out", out / "figures")
    options = ["--pdf"] if args.pdf else []
    if args.browser:
        options.extend(["--browser", args.browser])
    stage("build_supplement.py", "--run-dir", out, "--diagnostics", diagnostics,
          "--out", out / "supplement", *options)
    check_results(out)


if __name__ == "__main__":
    main()

