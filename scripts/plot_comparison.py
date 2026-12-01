"""Draw the deadline and reliability panels from the archived feasible-energy summaries."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ["CyberShake", "Epigenomics", "Inspiral", "Montage", "Sipht"]
STYLES = {
    "IEE": ("#D55E00", "^", "--"),
    "DVFS-T": ("#009E73", "s", "-."),
    "GADVFS": ("#CC79A7", "D", ":"),
    "QPHH": ("#9467BD", "v", "--"),
    "SL-DMSPSO (adapted)": ("#353E48", "P", (0, (5, 2, 1, 2))),
    "QHH": ("#0072B2", "o", "-"),
}


def draw(scan, destination):
    data = pd.read_csv(ROOT / "results/comparison" / f"{scan}_summary.csv")
    reliability = scan == "reliability"
    axis = "Rr" if reliability else "alpha"
    points = np.arange(85, 100, 2) / 100 if reliability else np.arange(11, 21) / 10
    scales = [1000] if reliability else [100, 1000]
    fig, axes = plt.subplots(len(scales), 5, squeeze=False, figsize=(7.16, 1.65 if reliability else 2.85))
    fig.subplots_adjust(left=.075, right=.992, bottom=.30 if reliability else .18,
                        top=.90 if reliability else .94, wspace=.42, hspace=.48)
    for row, scale in enumerate(scales):
        for col, family in enumerate(FAMILIES):
            size = 997 if family == "Epigenomics" and scale == 1000 else scale
            dataset = f"{family}_{size}"
            panel = data[data.dataset == dataset]
            ax = axes[row, col]
            for method, (color, marker, linestyle) in STYLES.items():
                values = panel[panel.algorithm == method].sort_values(axis)
                if len(values) != len(points) or not np.allclose(values[axis], points):
                    raise ValueError(f"Incomplete {scan} scan for {dataset}, {method}")
                means = values.energy_mean.where(values.successes > 0)
                sd = values.energy_sample_sd.where(values.successes > 1)
                valid = sd.notna()
                ax.errorbar(points[valid], means[valid], yerr=sd[valid], fmt="none",
                            ecolor=to_rgba(color, .48), elinewidth=.42, capsize=.9, capthick=.42)
                label = {"QHH": "Proposed QHH", "SL-DMSPSO (adapted)": "SL-DMSPSO"}.get(method, method)
                ax.plot(points, means, color=color, marker=marker, linestyle=linestyle,
                        linewidth=1.10 if method == "QHH" else .78, markersize=1.45, label=label)
            ax.set_title(f"{family} (size={size})", fontsize=6.7, pad=2)
            ax.set_xlabel("Reliability Ratio" if reliability else "Deadline Relax", fontsize=6.4, labelpad=.7)
            ax.set_ylabel("Energy Consumption", fontsize=6.4, labelpad=1)
            ax.set_xlim((.843, .997) if reliability else (1.055, 2.036))
            ax.set_xticks([.85, .89, .93, .99] if reliability else [1.2, 1.4, 1.6, 1.8, 2.0])
            if reliability:
                ax.xaxis.set_minor_locator(FixedLocator(points))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.margins(y=.077)
            ax.tick_params(labelsize=6, length=1.8, width=.53, pad=1)
            ax.grid(which="both", color="#D8DBDE", linestyle="--", linewidth=.38)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .013), frameon=False,
               ncol=6, fontsize=6.8, handlelength=2, columnspacing=1.05)
    for extension in ("pdf", "png"):
        fig.savefig(destination / f"{scan}_scan.{extension}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.linewidth": .52, "pdf.fonttype": 42})
    output = ROOT / "local_runs/figures"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("deadline", "reliability"):
        draw(name, output)
