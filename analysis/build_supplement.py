"""Build the editable supplement from released CSVs and optionally typeset to PDF."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

PAGE_BREAK = '<div class="page-break"></div>'
MODEL_LABEL = {"design": "Design", "design_encoder": "Design + images", "human_m2": "Human M2"}


def load_rows(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def table(headers, rows):
    head = "| " + " | ".join(headers) + " |"
    separators = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([head, separators] + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def count(value):
    return f"{float(value):g}"


def delta(value, digits):
    x = float(value)
    if x == 0:
        return f"{0:.{digits}f}"
    rounded = Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:+.{digits}f}".replace("-", "−")


def fixed(value, digits=4):
    return f"{float(value):.{digits}f}".replace("-", "−")


def pct(value):
    return f"{100 * float(value):.1f}"


def section(number, name):
    return f'<a id="s{number}"></a>\n\n## Table S{number}. {name}'


def draw_deletions(diagnostics):
    rows = sorted(load_rows(diagnostics, "deletion.csv"), key=lambda row: int(row["omitted_template"]))
    assert len({r["omitted_template"] for r in rows}) == len(rows) == 64
    assert all(int(r["n_groups"]) == 126 for r in rows)
    headers = ["Omitted ID", "D hits", "D+I hits", "Δ hits (pp)", "D gap", "D+I gap",
               "Δ gap", "Fixed Δ hits (pp)", "Fixed Δ gap"]
    body = []
    for row in rows:
        body.append([row["omitted_template"], count(row["refit_design_hits"]),
                     count(row["refit_combined_hits"]), delta(row["refit_hit_delta_pp"], 2),
                     fixed(row["refit_design_loss"]), fixed(row["refit_combined_loss"]),
                     delta(row["refit_loss_delta"], 4), delta(row["fixed_hit_delta_pp"], 2),
                     delta(row["fixed_loss_delta"], 4)])
    return [
        section(1, "Influence of individual training templates"),
        "Each row omits one template from training and evaluation. Each of the 63 remaining templates then receives predictions from the other 62, for 126 selections. D denotes design alone and D+I design with fixed ResNet-18 features. Hits count selections of the largest absolute M2 β difference. Gap is the mean difference between the largest and selected gaps, in published β units. Differences (Δ) are D+I minus D, in percentage points (pp) for hits and β units for missed gap. The last two columns drop the same two decisions with the original predictions fixed. This analysis was exploratory.",
        table(headers, body[:28]), PAGE_BREAK, "## Table S1 (continued). Remaining template deletions",
        "Each row contains 126 selections. A positive hit difference or negative gap difference favours D+I. The fixed columns retain the original models. Both analyses score the same 126 remaining triplets. Their difference measures the effect of excluding the template from training.",
        table(headers, body[28:])
    ]


def draw_strata(diagnostics):
    rows = load_rows(diagnostics, "strata.csv")
    assert len(rows) == 6 and sum(int(r["n_templates"]) for r in rows) == 128
    body = []
    for r in rows:
        body.append([r["subset_trio"].replace("-", ", "), r["distractor"].upper(),
                     r["n_templates"], " / ".join(r[k] for k in ("freq_12","freq_13","freq_23")),
                     count(r["design_hits"]), count(r["combined_hits"]), r["changed"],
                     delta(r["total_excess_loss"], 3)])
    choices = [[r["subset_trio"].replace("-", ", "), r["distractor"].upper(), r["n_templates"],
                r["design_pair"].replace("-", "–"), r["modal_pair"].replace("-", "–"),
                count(r["design_hits"]), count(r["modal_hits"])] for r in rows]
    discordant = [r for r in rows if r["design_pair"] != r["modal_pair"]]
    added_hits = sum(float(r["modal_hits"]) - float(r["design_hits"]) for r in discordant)
    return [
        section(2, "Changes in pair selection by shape combination and distractor strategy"),
        "**A. Changes after adding images to design ridge.** Each template contributes one triplet under each distractor strategy. MD and PD denote minimal-difference and paired-difference distractors. Winner counts use local pairs 1–2, 1–3 and 2–3 in that order. Changed counts any switch in the selected pair, including switches between two incorrect pairs. Excess missed gap sums the combined model’s missed gap minus the design model’s missed gap over the stratum, in published β units.",
        table(["Shape subsets", "Strategy", "Templates", "Winners (12 / 13 / 23)",
               "D hits", "D+I hits", "Changed", "Excess missed gap"], body),
        f"**B. Which pairs did the two design comparators select?** Both methods used other templates for training. Design ridge fitted signed β differences by squared error. The frequency rule chose the most frequent winning pair among other templates in the same stratum. On M2, each method chose a single pair across all held-out templates of a given stratum. The {len(discordant)} strata where their choices differed account for the frequency rule’s {count(added_hits)} additional hits.",
        table(["Shape subsets", "Strategy", "Templates", "Design pair", "Frequency pair",
               "Design hits", "Frequency hits"], choices)
    ]


def draw_historical(run, diagnostics):
    paired = {r["min_responses"]: r for r in load_rows(run, "historical_paired.csv")}
    rows = load_rows(diagnostics, "historical_thresholds.csv")
    index_results = load_rows(diagnostics, "historical_index_thresholds.csv")
    coverage = {r["min_responses"]: r for r in load_rows(diagnostics, "historical_coverage.csv")}
    folds = load_rows(diagnostics, "historical_index_folds.csv")
    higher_index_folds = sum(float(r["predicted_sign"]) < 0 for r in folds)
    body = []
    index_rows = []
    for r in index_results:
        minimum = r["min_responses"]
        by_method = {v["method"]: v for v in rows if v["min_responses"] == minimum}
        design = by_method["design"]
        entries = []
        for name in MODEL_LABEL:
            v = by_method[name]
            entries.append(f'{count(v["direction_credit"])} ({pct(v["agreement"])}%)<br>{pct(v["ci_lower"])}–{pct(v["ci_upper"])}')
        sample = coverage[minimum]
        assert sample["eligible_templates"] == design["eligible_templates"]
        assert sample["lowest_calibrated_ids_exactly"] == "True"
        body.append([minimum, f'{sample["eligible_templates"]} ({sample["last_id"]})',
                     design["observed_ties"], design["evaluable_pairs"], *entries])
        v = paired[minimum]
        contrast = [delta(100*float(v[k]), 2) for k in
                    ("paired_agreement_difference_design_encoder_minus_design", "ci_lower", "ci_upper")]
        index_rows.append([minimum, count(r["index_credit"]) + "/" + r["evaluable_pairs"],
                           count(r["combined_credit"]) + "/" + r["evaluable_pairs"], delta(r["combined_minus_index_pp"], 2),
                           f'{delta(r["ci_lower_pp"], 2)} to {delta(r["ci_upper_pp"], 2)}',
                           f"{contrast[0]} [{contrast[1]}, {contrast[2]}]"])
    proximity = next(r for r in load_rows(diagnostics, "historical_proximity.csv") if r["min_responses"] == "20")
    mixtures = load_rows(diagnostics, "historical_mixing.csv")
    mixing_rows = []
    for key in MODEL_LABEL:
        by_weight = {float(r["md_weight"]): r for r in mixtures if r["method"] == key}
        mixing_rows.append([MODEL_LABEL[key], by_weight[0.5]["evaluable_pairs"],
                            by_weight[0.5]["opposite_signs"],
                            *[count(by_weight[w]["direction_credit"]) for w in (1, 0.5, 0)]])
    return [
        section(3, "Direction agreement with the earlier participant sample"),
        "**A. Response-count thresholds.** All three variants had to meet the response minimum. Each threshold retained the lowest-numbered calibrated templates, starting with ID 6. Pairs tied on earlier accuracy were excluded. The method columns give the count and percentage agreeing and the 95% interval in percent. Direction is the sign of the mean MD and PD prediction, or of the mean signed β contrast for human M2. A fair coin has 50% expected agreement. The planned minimum was 20 responses per variant.",
        table(["Minimum N", "Templates (last ID)", "Ties", "Pairs scored", "Design", "Design + images", "Human M2"], body),
        f'At the primary threshold, {proximity["nonzero_within_2pp"]} of {proximity["evaluable_pairs"]} non-tied pairs differed by at most two percentage points in earlier observed accuracy. {proximity["nonzero_within_5pp"]} differed by at most five percentage points. These differences use rounded published accuracy.',
        "**B. Weight given to each distractor strategy.** At the primary threshold, equal weights were planned. The MD-only and PD-only counts are exploratory. The earlier sample’s strategy-specific response counts are unknown.",
        table(["Source", "Pairs scored", "Opposite MD/PD signs", "MD agreements", "Equal-weight agreements", "PD agreements"], mixing_rows),
        f"**C. Paired differences in agreement.** The post hoc index rule used majority votes from the signs of the mean MD/PD β contrasts of all local pairs in the other 63 templates. It predicted that the higher index was harder in {higher_index_folds}/{len(folds)} folds. Δ gives combined minus comparator in percentage points. The final column uses the planned design comparator. All 95% intervals in A and C resample eligible templates 10,000 times with predictions and earlier accuracies fixed.",
        table(["Minimum N", "Index rule", "Design + images", "Δ vs index", "95% interval", "Δ vs design [95% interval]"], index_rows)
    ]


def draw_modal_and_penalties(run, diagnostics):
    modal = load_rows(diagnostics, "modal_summary.csv")
    penalties = load_rows(diagnostics, "penalty.csv")
    model_name = {"m2": "M2", "m2b": "M2b"}
    modal_m2b = next(r for r in modal if r["train_label"] == r["score_label"] == "m2b")
    ridge_m2b = next(r for r in load_rows(run, "scores.csv") if
                     r["scenario"] == "refit_m2b" and r["method"] == "design" and r["head"] == "abs_signed")
    lookup_rows = [[model_name[r["train_label"].lower()], model_name[r["score_label"].lower()],
                    f'{count(r["hits"])}/{r["n_groups"]}', pct(float(r["hits"])/int(r["n_groups"])),
                    r["prediction_ties"], fixed(r["mean_missed_gap"])] for r in modal]
    penalty_rows = [[count(r["design_alpha"]), count(r["image_alpha"]), count(r["hits"]),
                     fixed(r["mean_missed_gap"]), r["changed_vs_design"]] for r in penalties]
    scope_labels = {"all_training_templates": "All training templates", "subset_trio": "Shape trio",
                    "distractor": "Distractor strategy", "subset_trio+distractor": "Shape trio and strategy"}
    rule_labels = {"winner_frequency": "Winner frequency", "mean_absolute_gap": "Mean gap"}
    candidates = [[scope_labels[r["stratification"]], rule_labels[r["rule"]],
                   count(r["hits"]), r["prediction_ties"], fixed(r["mean_missed_gap"])]
                  for r in load_rows(diagnostics, "modal_candidates.csv")]
    return [
        section(4, "Exploratory comparators and image-feature weighting"),
        "**A. Most frequent winner among other templates.** Within the three physical shape combinations crossed with two distractor strategies, each held-out template was assigned the pair that most frequently had the largest gap in the other templates of its stratum. Frequencies were estimated solely on the training templates. A tie between predicted pairs contributes the mean hit credit and missed gap of those pairs. A secondary analysis changes the scoring reference, then both the training and scoring references. The primary article comparison used ridge regression.",
        table(["Training reference", "Scoring reference", "Hits / groups", "Hit rate (%)",
               "Prediction ties", "Mean missed gap (β)"], lookup_rows),
        "**B. Fixed design penalty and varying penalty for image features.** The standardised ridge predictor retained the design penalty at 10. A larger image penalty shrinks the contribution of the ten image-distance features. Each row uses the same M2 reference and the full set of 128 out-of-fold selections. The original common-penalty comparison corresponds to image penalty 10. The sweep was exploratory and used no new templates for selecting or validating a preferred penalty.",
        table(["Design penalty", "Image penalty", "Hits / 128", "Mean missed gap (β)", "Choices different from design"], penalty_rows),
        f'**C. Eight design rules examined during revision.** Each rule scored the three pairs using the other templates within its grouping. All eight used M2 for training and scoring. The rule in panel A had the highest observed M2 hit count of these eight. Under M2b refitting it had {count(modal_m2b["hits"])} credited hits and design ridge had {count(ridge_m2b["hit_credit"])} (main table 3).',
        table(["Training group", "Pair score", "Hits / 128", "Prediction ties", "Mean missed gap (β)"], candidates)
    ]


def draw_direct_and_precision(run, diagnostics):
    label = {"design": "Design", "design_encoder": "Design + images", "encoder": "ResNet-18 alone", "null": "Training median"}
    scores = [r for r in load_rows(run, "scores.csv") if r["scenario"] == "primary" and
              r["head"] == "direct" and r["method"] in label]
    pair = next(r for r in load_rows(run, "scores_paired.csv") if r["scenario"] == "primary"
                and r["head"] == "direct")
    direct_rows = [[label[r["method"]], f'{float(r["hit_credit"]):.2f}'.rstrip("0").rstrip(".") + "/" + r["groups"],
                    pct(r["top1"]), fixed(r["regret"]), fixed(r["size_mae"], 5)] for r in scores]
    assert {r["method"] for r in scores} == set(label) and len(direct_rows) == len(label)
    diffs = []
    for prefix, label, scale, digits in [("top1_delta", "Selection (pp)", 100, 2),
                                         ("regret_delta", "Missed gap (β)", 1, 4)]:
        diffs.append([label, delta(scale*float(pair[prefix]), digits),
                      delta(scale*float(pair[prefix+"_low"]), digits) + " to " +
                      delta(scale*float(pair[prefix+"_high"]), digits)])
    subset = [r for r in load_rows(run, "predictions.csv") if
              r["method"] == "design" and r["train_label"] == "m2" and
              r["template"] == "78" and r["distractor"] == "pd"]
    assert len(subset) == 3
    gap_rows = []
    for r in subset:
        summary_gap = abs(float(r["left_summary_m2"]) - float(r["right_summary_m2"]))
        gap_rows.append([r["left_shape"] + "–" + r["right_shape"], fixed(abs(float(r["obs_m2"])), 3),
                         fixed(summary_gap, 3)])
    precision = load_rows(diagnostics, "precision.csv")
    precision_rows = [[r["source"].split(":")[0], r["n_variant_differences_vs_primary"],
                       fixed(r["max_abs_difference_vs_primary"], 3),
                       r["example_reference_pairs"].replace("|", " or ").replace("-", "–"),
                       count(r["design_hits_fixed"]), count(r["combined_hits_fixed"])] for r in precision]
    return [
        section(5, "Direct gap prediction and sensitivity to the released M2 values"),
        "**A. Planned direct-size sensitivity.** The direct ridge models use absolute feature differences to predict the absolute β difference. Selection ranks the non-negative predicted gaps. The ResNet-18 row uses the same answer-key-informed image distances as the signed fit in main table 2. The training-median comparator assigns the same value to all three pairs in a held-out triplet. Tied selections divide credit equally. Mean missed gap and mean absolute error (MAE) of predicted gap size are in published β units.",
        table(["Model", "Hits / groups", "Hit rate (%)", "Mean missed gap", "Size MAE"], direct_rows),
        "Paired differences compare design plus images with design. Intervals use the same fixed-prediction template bootstrap as the primary analysis.",
        table(["Decision outcome", "Paired difference", "95% percentile interval"], diffs),
        "**B. A release-precision example.** For template 78 with paired-difference distractors, the table gives absolute difficulty differences using two releases of the same M2 fit. The primary M2 values come from the beta column in tutorials/stats.csv. The corresponding beta[i] posterior means in 3pl_m2_summary.tsv are printed at a different precision. The coarser display can create a tied maximum. M2b changes the calibration specification and is scored from 3pl_m2b_summary.tsv.",
        table(["Local variant pair", "M2 primary gap (β)", "M2 summary gap (β)"], gap_rows),
        "Rescoring holds all model predictions fixed. The number of differing estimates and maximum absolute numerical difference compare two M2 releases across 384 variants. Both hit totals use all 128 triplets.",
        table(["M2 file", "Changed estimates", "Max. difference (β)", "Template 78 PD maximum",
               "D hits", "D+I hits"], precision_rows)
    ]


def draw_scale(diagnostics):
    rows = load_rows(diagnostics, "scale_sensitivity.csv")
    assert [(r["train_scale"], r["score_scale"]) for r in rows] == [("beta","beta"), ("beta","b"), ("b","b")]
    labels = {"beta": "β", "b": "b"}
    hits, losses = [], []
    for r in rows:
        scales = [labels[r["train_scale"]], labels[r["score_scale"]]]
        hits.append(scales + [count(r["design_hits"]), count(r["combined_hits"]),
                              delta(r["hit_delta_pp"], 2),
                              delta(r["hit_delta_pp_low"], 2) + " to " + delta(r["hit_delta_pp_high"], 2)])
        losses.append(scales + [fixed(r["design_mean_missed_gap"], 5), fixed(r["combined_mean_missed_gap"], 5),
                                delta(r["loss_delta"], 5),
                                delta(r["loss_delta_low"], 5) + " to " + delta(r["loss_delta_high"], 5)])
    refit = rows[-1]
    return [
        section(6, "Sensitivity to the scale used for item difficulty"),
        "In the source calibration, the probability of a correct response at ability θ is 0.25 + 0.75 × logistic(αθ − β). The primary study outcome uses β, the published item coefficient. At θ = 0, larger β implies lower expected accuracy. The ability at which expected accuracy reaches 0.625 is b = β/α. We used the ratio of the released M2 point estimates for each item. The posterior mean of a ratio can differ from the ratio of posterior means.",
        "**A. Largest-gap selection.** Row 1 gives the primary comparison. Row 2 holds its predictions fixed and scores them on b. Row 3 also uses b for training, keeping the original folds, training-only feature scaling and common ridge penalty of 10. Rows 2 and 3 were added after the primary analysis. D denotes design ridge and D+I adds fixed ResNet-18 features.",
        table(["Train", "Score", "D hits / 128", "D+I hits / 128", "Δ hit rate (pp)", "95% interval (pp)"], hits),
        f'Changing the reference from β to b changed the winning set in {refit["reference_changes_vs_beta"]} of {refit["triplets"]} triplets and the direction in {refit["sign_changes_vs_beta"]} of {refit["pairs"]} pairs. Retraining on b changed the chosen pair in {refit["design_choice_changes_vs_beta_fit"]} triplets for D and {refit["combined_choice_changes_vs_beta_fit"]} for D+I.',
        "**B. Mean missed gap.** Each triplet contributes the difference between the largest absolute gap and that of the selected pair. Row 1 is in published β units. Rows 2 and 3 are in ability units. Δ denotes D+I minus D. Intervals in both panels resample the 64 templates 10,000 times with their two distractor strategies together, holding the predictions and published point estimates fixed.",
        table(["Train", "Score", "D mean", "D+I mean", "Δ mean", "95% interval"], losses),
        "These comparisons measure loss against the released estimates. Calculating loss on each draw from the joint posterior and averaging the resulting values would answer a different question.",
    ]


def draw_partition(diagnostics):
    audit = load_rows(diagnostics, "selection_audit.csv")
    assert len(audit) == 128
    lines = []
    for name, label in (("same", "Same choice"), ("D_only", "Only D correct"),
                        ("DI_only", "Only D+I correct"), ("both_miss", "Different, both incorrect"),
                        ("all", "All triplets")):
        group = [r for r in audit if name == "all" or r["outcome"] == name]
        diff = sum(float(row["loss_DI_minus_D"]) for row in group)
        lines.append([label, len(group), *[count(sum(float(row[k]) for row in group))
                      for k in ("hit_D", "hit_DI")], delta(diff, 3)])
        if name == "both_miss":
            missed = diff
            examples = ", ".join(r["template"] + " " + r["distractor"].upper() for r in group)
    consistent = [r for r in audit if r["winner_m2"] == r["winner_m2b"]]
    d, di = [count(sum(float(row[k]) for row in consistent)) for k in ("hit_D", "hit_DI")]
    return [
        "**C. Where did the excess missed gap arise?** We grouped the original M2 predictions by whether the models chose the same pair and, for switches, which method was correct. The last column sums changes in missed gap over triplets. Positive values favour design.",
        table(["Choice", "Triplets", "D hits", "D+I hits", "Excess missed gap (β)"], lines),
        f"The four switches between incorrect pairs ({examples}) account for {100*missed/diff:.1f}% of the net increase in missed gap. Table S5B shows the gaps for template 78. Separately, among the {len(consistent)} triplets with identical primary M2 and M2b winners, D selected the M2 winner {d} times and D+I {di} times."
    ]


def draw_extra(diagnostics):
    def contrast(r, unit):
        n = 2 if unit == "pp" else 4
        est, lo, hi = [delta(r[k+"_"+unit], n) for k in ("delta", "low", "high")]
        return f"{est}<br>[{lo}, {hi}]"
    variants = load_rows(diagnostics, "common_penalties.csv")
    assert len(variants) == 7
    settings = []
    for r in variants:
        settings.append(["Yes" if r["design"] == "with_interaction" else "No", count(r["lambda"]),
                         count(r["D_hits"])+" / "+count(r["DI_hits"]), r["switches"],
                         contrast(r, "pp"), fixed(r["D_mean"], 5)+" / "+fixed(r["DI_mean"], 5),
                         contrast(r, "beta")])
    names = {"frequency": ("Frequency rule", "D"), "I signed": ("Signed images", "D"),
             "I direct": ("Direct images", "D"), "I signed vs I direct": ("Signed images", "Direct images")}
    rows = {r["vs_D_unless_specified"]: r for r in load_rows(diagnostics, "secondary_contrasts.csv")}
    extras = [[*pair, count(rows[k]["hits"]), fixed(rows[k]["mean_loss"], 5),
               contrast(rows[k], "pp"), contrast(rows[k], "beta")] for k, pair in names.items()]
    return [
        section(7, "Sensitivity to the design model and paired comparisons of alternative methods"),
        "All comparisons use the 128 original M2 triplets. We examined these contrasts after reviewing the primary results. Brackets give the 2.5th and 97.5th percentiles of 10,000 paired resamples of 64 templates. Each resample keeps the two strategies together and holds fitted predictions and published β fixed. Positive hit-rate differences and negative missed-gap differences favour D+I in panel A and the first method in panel B.",
        "**A. Changing the common penalty or omitting the design interactions.** D uses the nine shape indicators. Rows marked Yes also include their interactions with the minimal-difference indicator. D+I adds ten image features to the corresponding D, with image coefficients shared across strategies. Each row applies the same ridge penalty (λ) to all coefficients of both models. The row with interactions and λ = 10 reproduces the primary comparison.",
        table(["Interactions", "λ", "Hits<br>D / D+I", "Switches", "Δ hits (pp)", "Mean missed gap (β)<br>D / D+I", "Δ gap (β)"], settings),
        "Switches count triplets in which D+I and D selected different pairs. Δ gives D+I minus D in percentage points (pp) or mean missed gap (β). Table S4B instead holds the design penalty fixed. The grid here describes sensitivity to model specification. We did not use it to choose a penalty.",
        "**B. Secondary comparisons.** D is the primary design model with interactions at λ = 10. The frequency rule uses training winners within strata (table S4A). The two image-only regressions use the answer key and the same ten image distances. The signed fit ranks absolute signed predictions. The direct fit predicts gap size from absolute feature differences (table S5A).",
        table(["First method", "Comparator", "First hits", "First mean<br>missed gap (β)", "Δ hits (pp)", "Δ gap (β)"], extras),
        "Differences give the first method minus its comparator. The frequency rule had the highest hit count in a set of eight exploratory rules. Its interval treats that choice as fixed. The intervals omit selection and multiplicity adjustments and do not propagate uncertainty in calibration or refitting."
    ]



def build(run, diagnostics):
    blocks = ["# Supplementary material · Matrix reasoning item variants",
              "The calibrated bank contains 64 templates and two distractor strategies per template. S1, S2, S4 and S7 report exploratory checks. S3 reports the planned response-count thresholds and two exploratory checks of direction agreement. S5 reports the planned direct-size analysis and a release-precision example. S6 compares the primary β analysis with an exploratory ability-location analysis.",
              "[S1. Template deletions](#s1) · [S2. Design strata](#s2) · [S3. Earlier sample](#s3) · [S4. Comparators](#s4) · [S5. Gap prediction](#s5) · [S6. Difficulty scales](#s6) · [S7. Paired contrasts](#s7)"]
    blocks.extend(draw_deletions(diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_strata(diagnostics))
    blocks.extend(draw_partition(diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_historical(run, diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_modal_and_penalties(run, diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_direct_and_precision(run, diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_scale(diagnostics))
    blocks.append(PAGE_BREAK)
    blocks.extend(draw_extra(diagnostics))
    return "\n\n".join(blocks) + "\n"


CSS = """
@page { size: A4; margin: 15mm 17mm 15mm }
body { font: 10pt/1.38 'DejaVu Sans', Arial, sans-serif; color: #263137 }
h1 { color: #182e38; font-size: 19pt; line-height: 1.2; margin: 0 0 2.5mm; }
h2 { color: #20485b; font-size: 13pt; margin: 4.5mm 0 2mm; line-height: 1.2; break-after: avoid; }
p { margin: 2.2mm 0; }
a { color: #255770; text-decoration-thickness: 0.5pt; }
table { width: 100%; border-collapse: collapse; margin: 2mm 0 4mm; font-size: 8.75pt; }
th,td { padding: .62mm .95mm; text-align: right; vertical-align: middle; line-height: 1.15; }
th { color: #183d48; background: #e8eff0; padding: 1mm; border-top: .7pt solid #738d96; border-bottom: .7pt solid #738d96; }
tbody tr { border-bottom: .3pt solid #d6dfe2; break-inside: avoid; }
th:first-child, td:first-child { text-align: left; }
tr:nth-child(even) { background: #f5f8f9; }
.page-break { break-after: page; height: 0; }
"""


def render_pdf(markdown, output, browser):
    import os

    if not shutil.which("pandoc"):
        raise SystemExit("Pandoc is required for --pdf. Install pandoc and place it on PATH.")
    if not browser:
        names = ["chromium", "chromium-browser", "google-chrome", "chrome-headless-shell"]
        browser = next((shutil.which(n) for n in names if shutil.which(n)), None)
    if not browser:
        raise SystemExit("Chromium is required for --pdf. Pass --browser /path/to/browser.")
    body = subprocess.check_output(["pandoc", "--from", "gfm", "--to", "html5",
                                    str(markdown)], text=True)
    title = html.escape("Supplementary material · Matrix reasoning item variants")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary)
        page = path / "supplement.html"
        page.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>', encoding="utf-8")
        command = [browser, "--headless", "--disable-gpu", "--disable-dev-shm-usage",
                   "--no-pdf-header-footer", "--user-data-dir=" + str(path / "profile"),
                   "--print-to-pdf=" + str(output.resolve()), page.as_uri()]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            command.insert(1, "--no-sandbox")
        subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pdf", action="store_true",
                        help="Also create Supplement.pdf using Pandoc on PATH and a Chromium-family browser")
    parser.add_argument("--browser", help="Chromium executable for --pdf, e.g. --browser /path/to/chrome-headless-shell")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / "Supplement.md"
    source.write_text(build(args.run_dir, args.diagnostics), encoding="utf-8")
    if args.pdf:
        render_pdf(source, args.out / "Supplement.pdf", args.browser)


if __name__ == "__main__":
    main()
