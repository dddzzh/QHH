"""Run QHH with the instance seeds and per-setting budgets recorded in the paper scans."""

import argparse
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("scan", choices=["fixed", "deadline", "reliability"])
    parser.add_argument("output", type=Path, help="New CSV for the regenerated QHH runs")
    parser.add_argument("--dataset", help="Optional workflow stem, for example CyberShake_100")
    parser.add_argument("--round", type=int, choices=range(20), metavar="0..19")
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    source = ROOT / "results/comparison" / f"{args.scan}_runs.csv"
    with source.open(newline="") as stream:
        cases = [r for r in csv.DictReader(stream) if r["algo"] == "QHH"
                 and (not args.dataset or r["dataset"] == args.dataset)
                 and (args.round is None or int(r["round"]) == args.round)]
    if not cases:
        parser.error("No matching cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as output:
        writer = None
        for case in cases:
            xml = ROOT / "data" / (case["dataset"] + ".xml")
            command = [str(executable), str(xml), case["seed"], case["deadline_relax"],
                       case["Rr"], case["cpu_budget_sec"]]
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
