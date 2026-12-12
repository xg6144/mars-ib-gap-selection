"""Render the two figures from the signed-prediction scoring outputs."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def pin_fonts():
    """Optionally prefer specific installed faces for pixel-level replication."""
    regular, bold = (os.environ.get("MARS_FONT_" + k) for k in ("REGULAR", "BOLD"))
    if not regular and not bold:
        return
    if not regular or not bold:
        raise ValueError("Provide both MARS_FONT_REGULAR and MARS_FONT_BOLD")
    from matplotlib import font_manager as fm
    selected = [Path(face).resolve(strict=True) for face in (regular, bold)]
    for path in selected:
        fm.fontManager.addfont(str(path))
    fm.fontManager.ttflist.sort(key=lambda f: Path(f.fname).resolve() not in selected)
    for face, weight in zip(selected, ("normal", "bold")):
        props = fm.FontProperties(family="Liberation Serif", weight=weight)
        if Path(fm.findfont(props, fallback_to_default=False)).resolve() != face:
            raise ValueError("Selected face was not used for " + weight)


pin_fonts()
DESIGN, COMBINED, OTHER = "#235977", "#ac4c26", "#5b7079"
METHODS = [
    ("design", "Design", DESIGN, "o"),
    ("design_encoder", "Design + ResNet-18", COMBINED, "D"),
    ("design_pixels", "Design + pixels", OTHER, "s"),
    ("encoder", "ResNet-18", OTHER, "^"),
    ("null", "Equal scores", OTHER, "x"),
]
SCENARIOS = [
    ("primary", "Primary (M2)", "D"),
    ("rescore_m2b", "Rescore (M2b)", "o"),
    ("refit_m2b", "Refit (M2b)", "s"),
]
plt.rcParams.update({
    "font.family": "Liberation Serif", "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "pdf.fonttype": 42, "axes.unicode_minus": True,
    "axes.labelcolor": "#21343e", "text.color": "#21343e", "savefig.facecolor": "white",
})


def axes_style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontweight="bold", pad=9)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.spines["bottom"].set_color("#82949a")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=3, color="#82949a")
    ax.grid(axis="x", color="#e5e8e9", linewidth=.65)
    ax.set_axisbelow(True)


def draw_interval(ax, row, metric, y, colour, marker, scale=1):
    low, center, high = (scale * row[metric + suffix] for suffix in ("_low", "", "_high"))
    ax.plot([low, high], [y, y], lw=1.6, color=colour, solid_capstyle="round")
    ax.scatter(center, y, s=34, marker=marker, color=colour, zorder=3)


def save(fig, name):
    for suffix in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{suffix}", dpi=600)
    plt.close(fig)


def plot_primary(scores, paired, groups):
    primary = scores.query("scenario == 'primary'").set_index("method")
    fig, (absolute, difference) = plt.subplots(1, 2, figsize=(7.08, 2.63))
    fig.subplots_adjust(left=.184, right=.969, bottom=.22, top=.86, wspace=.29)

    for index, (key, label, colour, marker) in enumerate(METHODS):
        draw_interval(absolute, primary.loc[key], "top1", index, colour, marker, scale=100)
    absolute.axvline(100 * primary.loc["null", "top1"], color="#697e85", ls=":", lw=1)
    absolute.set(yticks=range(len(METHODS)), yticklabels=[entry[1] for entry in METHODS],
                 ylim=(4.6, -.6), xlim=(18, 58), xticks=[20, 30, 40, 50])
    axes_style(absolute, "(a)  Largest-gap pair selection", "Correct selections (%)")

    effect = paired.loc["primary"]
    draw_interval(difference, effect, "top1_delta", .78, COMBINED, "D", scale=100)
    difference.axvline(0, color="#697e85", ls="--", lw=1)
    estimate = f"{100 * effect.top1_delta:+.2f}".replace("-", "−")
    difference.text(100 * effect.top1_delta, .91, f"{estimate} pp", ha="center",
                    va="bottom", color=COMBINED, weight="bold")

    hits = groups.query("scenario == 'primary'").pivot(
        index=["template", "distractor"], columns="method", values="top1"
    )
    design_only = ((hits.design == 1) & (hits.design_encoder == 0)).sum()
    combined_only = ((hits.design == 0) & (hits.design_encoder == 1)).sum()
    difference.text(.02, .39, f"Only design correct in {design_only} groups\n"
                    f"Only combined model correct in {combined_only}",
                    transform=difference.transAxes, va="top", linespacing=1.48,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    difference.set(yticks=[], ylim=(-.05, 1.25), xlim=(-14, 5), xticks=[-12, -8, -4, 0, 4])
    axes_style(difference, "(b)  Change in correct selections", "Combined minus design (percentage points)")
    save(fig, "figure1_selection")


def plot_sensitivity(paired, groups):
    observed = groups.query("method == 'design'").pivot(
        index=["template", "distractor"], columns="scenario", values="observed_pairs"
    )
    counts = {"Identical": 0, "Partial overlap": 0, "Disjoint": 0}
    for first, second in zip(observed.primary, observed.rescore_m2b):
        left, right = set(first.split("|")), set(second.split("|"))
        category = "Identical" if left == right else "Partial overlap" if left & right else "Disjoint"
        counts[category] += 1

    fig, (agreement, difference) = plt.subplots(1, 2, figsize=(7.08, 2.63))
    fig.subplots_adjust(left=.143, right=.965, bottom=.22, top=.86, wspace=.58)
    agreement.barh(range(3), list(counts.values()), height=.42, color=[DESIGN, OTHER, COMBINED])
    for i, count in enumerate(counts.values()):
        agreement.text(count + 3, i, str(count), va="center", weight="bold")
    agreement.set(yticks=range(3), yticklabels=list(counts), xlim=(0, 128),
                  xticks=[0, 32, 64, 96, 128], ylim=(2.5, -.5))
    axes_style(agreement, "(a)  Agreement between calibrations", "Groups (of 128)")

    for i, (scenario, label, marker) in enumerate(SCENARIOS):
        draw_interval(difference, paired.loc[scenario], "regret_delta", i, COMBINED, marker)
    difference.axvline(0, color="#697e85", ls="--", lw=1)
    difference.set(yticks=range(3), yticklabels=[entry[1] for entry in SCENARIOS],
                   ylim=(2.5, -.5), xlim=(-.008, .082), xticks=[0, .02, .04, .06, .08])
    axes_style(difference, "(b)  Difference in selection loss", "Combined minus design (β units)")
    save(fig, "figure2_sensitivity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    DATA, OUT = args.run_dir, args.out
    OUT.mkdir(exist_ok=True, parents=True)

    def read_primary_head(filename):
        return pd.read_csv(DATA / filename, keep_default_na=False).query("head == 'abs_signed'")

    scores = read_primary_head("scores.csv")
    paired = read_primary_head("scores_paired.csv").set_index("scenario")
    groups = read_primary_head("groups.csv")
    plot_primary(scores, paired, groups)
    plot_sensitivity(paired, groups)
