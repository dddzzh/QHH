"""Recompute energy and feasibility statistics from the released per-run records."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "results/comparison"


def key(row, summary=False):
    return (row["dataset"], round(float(row["alpha" if summary else "deadline_relax"]), 2),
            round(float(row["Rr"]), 2), row["algorithm" if summary else "algo"])


def compute(scan):
    groups = defaultdict(dict)
    with (DATA / f"{scan}_runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[key(row)]
            seed = int(row["seed"])
            if seed in group:
                raise ValueError(f"Duplicate run: {key(row)}, seed {seed}")
            group[seed] = row
    summaries = {}
    for setting, samples in groups.items():
        if set(samples) != {123 + 9973 * r for r in range(20)}:
            raise ValueError(f"Unexpected seed set: {setting}")
        statuses = [(int(r["feasible_deadline"]), int(r["feasible_reliability"])) for r in samples.values()]
        energies = [float(r["energy"]) for r in samples.values()
                    if r["feasible_deadline"] == r["feasible_reliability"] == "1"]
        summaries[setting] = dict(runs=len(samples), successes=len(energies),
                                  success_rate=len(energies) / len(samples),
                                  deadline_only_failures=statuses.count((0, 1)),
                                  reliability_only_failures=statuses.count((1, 0)),
                                  both_failures=statuses.count((0, 0)),
                                  energy_mean=mean(energies) if energies else None,
                                  energy_sample_sd=stdev(energies) if len(energies) > 1 else None)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional directory for regenerated summary CSVs")
    args = parser.parse_args()
    for scan in ("fixed", "deadline", "reliability"):
        summaries = compute(scan)
        with (DATA / f"{scan}_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = list(csv.DictReader(stream))
        if len(expected) != len(summaries) or {key(r, True) for r in expected} != set(summaries):
            raise ValueError(f"Configuration mismatch in {scan}")
        for row in expected:
            stats = summaries[key(row, True)]
            for field, value in stats.items():
                observed = row[field]
                if value is None:
                    matches = observed == ""
                else:
                    matches = bool(observed) and math.isclose(float(observed), value, rel_tol=1e-10, abs_tol=1e-10)
                if not matches:
                    raise ValueError(f"{scan} {key(row, True)} {field}: computed {value}, archived {observed}")
            row.update(stats)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / f"{scan}_summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(expected[0]))
                writer.writeheader()
                writer.writerows(expected)
        print(f"{scan}: {len(expected)} configuration/algorithm groups verified")


if __name__ == "__main__":
    main()
