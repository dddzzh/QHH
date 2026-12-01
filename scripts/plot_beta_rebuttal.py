"""Plot the paired UASA ablation for the response to Eq. (36)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

from plot_beta_energy_boxes import draw as draw_energy_boxes


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/response/beta_uasa_rr_sweep_20261128"
OUT = ROOT / "local_runs/figures"
KEYS = ["dataset", "instance_seed"]
VARIANT = "exponent_scale"
DEFAULT_RATIO = 0.93
BLUE = "#0072B2"
GRAY = "#626970"


def paired_results(mode):
    runs = pd.read_csv(DATA / mode / "runs.csv")
    runs.Rr = runs.Rr.round(2)
    runs["feasible"] = runs.feasible_deadline.eq(1) & runs.feasible_reliability.eq(1)
    assert runs.alpha.eq(1.5).all() and runs.initial_constructor.eq("UASA_UPRANK").all()
    assert runs.allow_server_change.eq(int(mode == "full")).all()
    assert runs.feasible_reliability.eq(1).all()
    runs["late_reduced_share"] = runs.late_frequency_reductions / (runs.tasks - runs.early_tasks)
    sweep = []
    default_metrics = None
    for ratio, group in runs.groupby("Rr"):
        assert group.groupby(KEYS)[["initial_energy", "initial_R", "initial_makespan",
                                   "deadline", "R_req"]].nunique().eq(1).all().all()
        feasible = group.pivot(index=KEYS, columns=VARIANT, values="feasible")
        assert feasible.shape == (200, 2) and list(feasible.columns) == [0, 1]
        common = feasible.index[feasible.all(axis=1)]
        paired = group.loc[group.set_index(KEYS).index.isin(common)]
        means = paired.groupby(VARIANT).energy.mean()
        sweep.append({"Rr": ratio, "pairs": len(common), "without_beta": means[0], "with_beta": means[1]})
        if ratio == DEFAULT_RATIO:
            assert paired.initial_R.gt(paired.R_req).all()
            default_metrics = 100 * paired.groupby(VARIANT)[["early_margin_used_fraction",
                                                            "late_reduced_share"]].mean()
            stage_totals = paired.groupby(VARIANT)[["initial_energy", "early_energy", "energy"]].sum()
            default_metrics["late_energy_saved_pct"] = (
                100 * (stage_totals.early_energy - stage_totals.energy) / stage_totals.initial_energy
            )
    assert [row["Rr"] for row in sweep] == [round(i / 100, 2) for i in range(85, 100, 2)]
    return pd.DataFrame(sweep), default_metrics


def main():
    full, _ = paired_results("full")
    fixed, mechanism = paired_results("fixed")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.65,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})

    process_figure, axes = plt.subplots(1, 2, figsize=(4.8, 2.48))
    process_figure.subplots_adjust(left=0.13, right=0.98, bottom=0.31, top=0.96, wspace=0.51)
    panels = [
        ("early_margin_used_fraction", "Initial log-reliability\nmargin used (%)", "(a) First 20% of tasks"),
        ("late_reduced_share", "Tasks assigned a\nlower frequency (%)", "(b) Remaining 80% of tasks"),
    ]
    for ax, (metric, ylabel, panel_label) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE3E7", linewidth=0.55)
        bars = ax.bar([0, 1], mechanism.loc[[0, 1], metric], width=0.56,
                      color=["#929AA0", BLUE], zorder=3)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xlabel(panel_label, labelpad=6)
        ax.set_xticks([])
        ax.set_xlim(-0.65, 1.65)
        ax.set_ylim(0, 55)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.tick_params(length=3, width=0.65)
    process_figure.legend(bars, [r"Without $\beta_r$", r"With $\beta_r$"],
                          loc="lower center", bbox_to_anchor=(0.54, 0.015), ncol=2,
                          frameon=False, handlelength=1.5)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        process_figure.savefig(OUT / f"Beta_scan_panels.{ext}", dpi=380)
    plt.close(process_figure)
    draw_energy_boxes()
    print(mechanism.round(4).to_string())
    print(full.merge(fixed, on="Rr", suffixes=("_full", "_fixed")).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
