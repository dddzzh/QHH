"""Plot full MG-DVFS suite energy across the 20 matched instance seeds."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/response/beta_uasa_rr_sweep_20261128"
OUT = ROOT / "local_runs/figures/Beta_suite_energy_boxplot"
RATIOS = list(range(85, 100, 2))


def suite_totals():
    seeds = {123 + 9973 * k for k in range(220, 240)}
    datasets = {f"{family}_{size}" for family in
                ("CyberShake", "Epigenomics", "Inspiral", "Montage", "Sipht")
                for size in (100, 997 if family == "Epigenomics" else 1000)}
    groups = defaultdict(dict)
    with (DATA / "full/runs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            ratio = round(float(row["Rr"]) * 100)
            variant, seed = int(row["exponent_scale"]), int(row["instance_seed"])
            dataset = row["dataset"]
            assert seed in seeds and ratio in RATIOS and variant in (0, 1)
            assert row["initial_constructor"] == "UASA_UPRANK" and row["allow_server_change"] == "1"
            assert float(row["alpha"]) == 1.5 and row["feasible_reliability"] == "1"
            group = groups[ratio, variant, seed]
            assert dataset in datasets and dataset not in group
            group[dataset] = float(row["energy"])
    assert len(groups) == len(RATIOS) * 2 * len(seeds)
    assert all(group.keys() == datasets for group in groups.values())
    totals = {(ratio, variant): [math.fsum(groups[ratio, variant, s].values()) for s in sorted(seeds)]
              for ratio in RATIOS for variant in (0, 1)}
    with (DATA / "suite_energy_reliability_only.csv").open(newline="") as stream:
        summary = {round(float(row["Rr"]) * 100): row for row in csv.DictReader(stream)
                   if row["initializer"] == "UASA_UPRANK" and row["mode"] == "full"}
    for ratio in RATIOS:
        for variant, column in enumerate(("no_beta_mean_total", "beta_mean_total")):
            assert math.isclose(mean(totals[ratio, variant]), float(summary[ratio][column]), rel_tol=1e-12)
    return totals


def draw():
    totals = suite_totals()
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(5.5, 3.05))
        fig.subplots_adjust(left=0.14, right=0.99, top=0.98, bottom=0.29)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce1e5", linewidth=0.55)
        handles = []
        for variant, offset, edge, fill, label in [
            (0, -0.19, "#525c64", "#c7cdd1", r"Without $\beta_r$"),
            (1, 0.19, "#00679b", "#84c2e2", r"With $\beta_r$"),
        ]:
            ax.boxplot([totals[r, variant] for r in RATIOS],
                       positions=[i + offset for i in range(len(RATIOS))], widths=0.32,
                       whis=1.5, showmeans=True, manage_ticks=False, patch_artist=True,
                       boxprops=dict(facecolor=fill, edgecolor=edge, linewidth=1),
                       whiskerprops=dict(color=edge), capprops=dict(color=edge),
                       medianprops=dict(color="#17232b", linewidth=1.25),
                       meanprops=dict(marker="D", markersize=3.1, markerfacecolor="white",
                                      markeredgecolor="#17232b", markeredgewidth=0.75),
                       flierprops=dict(marker="o", markersize=2.4, markerfacecolor="none",
                                       markeredgecolor=edge, markeredgewidth=0.7))
            handles.append(Patch(facecolor=fill, edgecolor=edge, label=label))
        handles.append(Line2D([], [], marker="D", color="#17232b", markerfacecolor="white",
                              linestyle="none", markersize=4, label="Mean"))
        ax.set_xlim(-0.55, len(RATIOS) - 0.45)
        ax.set_xticks(range(len(RATIOS)), [f"{r / 100:.2f}" for r in RATIOS])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel(r"Reliability ratio $R_r$")
        ax.set_ylabel("Total execution energy")
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25),
                  ncol=3, frameon=False, handlelength=1.35)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".pdf", ".png"):
            fig.savefig(OUT.with_suffix(ext), dpi=320)
        plt.close(fig)


if __name__ == "__main__":
    draw()
