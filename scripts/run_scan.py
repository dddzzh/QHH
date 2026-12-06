"""Run QHH with the instance seeds and per-setting budgets used in the paper scans."""

import argparse
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# Reference CPU seconds at Rr = 0.85, 0.87, ..., 0.99.
BUDGET_AT_100 = {
    "CyberShake": (30.23, 31.58, 31.02, 30.34, 29.93, 29.35, 26.01, 25.23),
    "Epigenomics": (26.61, 30.35, 26.54, 26.96, 27.27, 27.85, 26.05, 24.23),
    "Inspiral": (22.8, 23.56, 23.51, 23.08, 22.28, 22.66, 21.81, 23.05),
    "Montage": (27.22, 25.74, 24.62, 24.47, 24.96, 25.12, 25.24, 22.69),
    "Sipht": (24.98, 23.45, 23.23, 23.0, 22.18, 22.4, 25.32, 21.48),
}


def paper_cases(scan, dataset, selected_round):
    alphas = range(11, 21) if scan == "deadline" else (15,)
    ratios = range(85, 100, 2) if scan == "reliability" else (93,)
    rounds = range(20) if selected_round is None else (selected_round,)
    for xml in sorted((ROOT / "data").glob("*.xml")):
        if dataset and xml.stem != dataset:
            continue
        family, size = xml.stem.rsplit("_", 1)
        for alpha in alphas:
            for ratio in ratios:
                seconds = BUDGET_AT_100[family][(ratio - 85) // 2] * int(size) / 100
                for trial in rounds:
                    yield xml, str(123 + 9973 * trial), str(alpha / 10), str(ratio / 100), str(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("scan", choices=["fixed", "deadline", "reliability"])
    parser.add_argument("output", type=Path, help="New CSV for the regenerated QHH runs")
    parser.add_argument("--dataset", help="Optional workflow stem, for example CyberShake_100")
    parser.add_argument("--round", type=int, choices=range(20), metavar="0..19")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    cases = list(paper_cases(args.scan, args.dataset, args.round))
    if not cases:
        parser.error("No matching cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as output:
        writer = None
        for xml, seed, alpha, ratio, seconds in cases:
            command = [str(executable), str(xml), seed, alpha, ratio, seconds]
            completed = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            lines = completed.stdout.splitlines()
            header = next(i for i, line in enumerate(lines) if line.startswith("dataset,seed,alpha,"))
            result, = csv.DictReader(lines[header:])
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            output.flush()


if __name__ == "__main__":
    main()
