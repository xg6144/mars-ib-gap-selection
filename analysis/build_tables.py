"""Render the four manuscript tables using the frozen public-item benchmark outputs."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import pandas as pd


def table(columns, rows):
    return "\n".join(" | ".join(str(x) for x in row) for row in
                     [columns, ["---"] * len(columns), *rows])


def percent(value):
    return str((Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def signed(value, digits):
    if value == 0:
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}".replace("-", "−")


def tables(run):
    scores = pd.read_csv(run / "scores.csv", keep_default_na=False).query("head == 'abs_signed'")
    methods = scores.query("scenario == 'primary'").set_index("method")
    contrasts = pd.read_csv(run / "scores_paired.csv").query("head == 'abs_signed'").set_index("scenario")
    historic = pd.read_csv(run / "historical_metrics.csv").query("min_responses == 20").set_index("method")
    inputs = json.loads((run / "inputs_qa.json").read_text())
    old = json.loads((run / "historical.json").read_text())
    counts = inputs["joint_counts"]
    first = historic.loc["design"]
    yield table(["Stage", "Count", "Unit or selection rule"], [
        ["Calibration", counts["joint_rows"], "Variants with design metadata, difficulty and all five image roles"],
        ["Image matching", f'{counts["unique_matched_images"]:,}', "Distinct files for matrix stems and answer options"],
        ["Held-out evaluation", counts["templates"], "Templates, each held out once with both distractor conditions"],
        ["Pair selections", counts["complete_triplets"], "Triplets with three candidate pairs each"],
        ["Signed contrasts", counts["contrasts"], "Within-triplet pairs across the calibration bank"],
        ["Earlier sample", f'{old["shared_keys_with_accuracy_and_n"]}/{old["shared_keys"]}', "Template–shape keys with accuracy and response counts"],
        ["Direction check", f'{int(first.evaluable_pairs)}/{int(first.eligible_pairs)}', f'Non-tied pairs in {int(first.eligible_templates)} complete templates at ≥20 responses per variant'],
    ])
    names = {"null": "Equal scores", "design":"Design", "design_pixels":"Design + pixels",
             "design_encoder":"Design + ResNet", "encoder":"ResNet alone"}
    main_rows = []
    for method, label in names.items():
        r = methods.loc[method]
        accuracy = (f"{100*r.top1:.1f} (expected)" if method == "null" else
                    f"{percent(r.top1)} [{percent(r.top1_low)}, {percent(r.top1_high)}]")
        main_rows.append([label, accuracy, f"{r.regret:.3f}", f"{100*r.direction:.1f}", f"{r.signed_mae:.3f}", f"{r.size_mae:.3f}"])
    yield table(["Predictors", "Selection, % [95% interval]", "Missed gap, β units", "Direction, %", "Signed MAE, β units", "Size MAE, β units"], main_rows)
    scenarios = {"primary":"M2 → M2", "rescore_m2b":"M2 → M2b", "refit_m2b":"M2b → M2b"}
    sensitivity_rows = []
    for scenario, label in scenarios.items():
        r = contrasts.loc[scenario]
        block = scores[scores.scenario.eq(scenario)].set_index("method")
        design = block.loc["design"]
        combined = block.loc["design_encoder"]
        accuracy = f"{signed(100*r.top1_delta,2)} [{signed(100*r.top1_delta_low,2)}, {signed(100*r.top1_delta_high,2)}]"
        loss = f"{signed(r.regret_delta,3)} [{signed(r.regret_delta_low,3)}, {signed(r.regret_delta_high,3)}]"
        sensitivity_rows.append([label, f"{design.hit_credit:.0f}", f"{combined.hit_credit:.0f}", accuracy, loss])
    yield table(["Training → scoring", "Design hits", "Combined hits", "Hit difference, pp [95% interval]", "Missed-gap difference, β units [95% interval]"], sensitivity_rows)
    history_rows = []
    for method, label in [("design","Design"), ("design_encoder","Design + ResNet"), ("human_m2","Human calibration (M2)")]:
        r = historic.loc[method]
        history_rows.append([label, f"{r.direction_credit:.0f}/{int(r.evaluable_pairs)}",
                             f"{100*r.agreement:.1f} [{100*r.ci_lower:.1f}, {100*r.ci_upper:.1f}]"])
    yield table(["Source of difficulty ordering", "Pairs agreeing", "Agreement, % [95% interval]"], history_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for index, result in enumerate(tables(args.run), start=1):
        (args.out / f"table{index}.md").write_text(result + "\n")
