# QHH for deadline- and reliability-constrained workflow scheduling

This repository contains the QHH scheduler, its workflow simulator, 20 DAX inputs and the experimental records for QHH and five comparison methods. The C++ programs run QHH and the MG-DVFS reliability-margin ablation. The archived comparison runs can be analyzed with Python.

QHH selects low-level heuristics using seven states. An infeasible population best maps to s0. For a feasible population best, improving and stalled searches use s1-s3 and s4-s6, respectively, ordered by increasing deadline slack. The main comparison reports the seven-state QHH runs from three workstations.

## Build and run

Use a C++17 compiler and CMake 3.20 or later. From the repository root, build a Release configuration and run a one-second example.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
./build/run_qhh data/CyberShake_100.xml 123 1.5 0.93 1
```

With MinGW on Windows, use `build/run_qhh.exe`. For a Visual Studio multi-configuration build the executable is normally `build/Release/run_qhh.exe`. The Windows build was verified with MinGW and Ninja in a directory with an ASCII path.

The arguments are the DAX file, instance seed, deadline relaxation factor, reliability ratio and time budget in seconds. Standard output contains a CSV header and one result with execution energy, makespan, workflow reliability and both feasibility flags.

## Reproduce a paper case

The comparison uses five workflow families with four sizes each, 20 edge servers and 8 cloud servers. DAX files specify task dependencies. The seeded environment generates task and communication characteristics, server parameters and the task–server execution-time matrix. The deadline is the HEFT-R reference makespan multiplied by the deadline relaxation factor. The required reliability is `Rr * R_max` for that instance.

Each setting has 20 rounds with instance seed `123 + 9973 * round`, using rounds 0 through 19. The scan runner reads each QHH row's recorded budget. Both the example runner and the workstation runs use `std::clock() / CLOCKS_PER_SEC`. The example runner counts solver initialization. The archived workstation runs start the search timer after population initialization and evaluation, and check the budget between complete iterations. Environment construction precedes timing in both cases. Work completed within a time budget, and consequently the final energy, can vary with machine, toolchain and runtime load.

```sh
python scripts/run_scan.py build/run_qhh fixed local_runs/fixed_example.csv --dataset CyberShake_100 --round 0
```

Use `deadline` or `reliability` for the other two scans. Omitting the dataset or round filter runs all matching cases. Use a new output filename for each run.

## Check the comparison tables and figures

```sh
python scripts/summarize_results.py
python scripts/summarize_results.py --out local_runs/tables
python scripts/plot_comparison.py
python scripts/plot_beta_rebuttal.py
```

Table verification uses the Python standard library. Figures additionally require Matplotlib, NumPy and pandas. The scripts write figures to `local_runs/figures/`. Comparison energy means use only runs satisfying both constraints. Error bars use the sample standard deviation when at least two runs are feasible. A setting with zero feasible runs has no energy point.

## Reproduce the reliability-margin ablation

The following command runs both exponent settings on the same initial schedule for one instance and all eight reliability ratios. It starts from UASA with HEFT upward ranks and applies MG-DVFS directly.

```sh
./build/run_beta_ablation --beta-release --beta-pair --rr-sweep --uasa-rank --seed-offset 220 --rounds 1 --dataset CyberShake_100 --out local_runs/beta_example
```

For the full UASA-initialized sweep, remove the dataset filter and use `--rounds 20`. Add `--fixed-server` and use a separate output directory to isolate frequency changes. The paired variants have `exponent_scale=0` (without the margin factor) and `exponent_scale=1` (with it). Ablation seeds use offsets 220 through 239 in the same seed formula.

## Repository map

| Path | Contents |
|---|---|
| `apps/` | QHH and paired MG-DVFS experiment entry points |
| `src/`, `include/qhh/` | Workflow and resource construction, scheduling, LLHs, UASA, MG-DVFS and evaluation |
| `include/qhh/run/paper_settings.h` | QHH parameters used by the comparison runner |
| `data/` | CyberShake, Epigenomics, Inspiral, Montage and Sipht DAX files |
| `results/` | Per-run records, published summaries and supporting experiments |
| `scripts/` | Scan runner, summary checks and figure generation |
| `third_party/tinyxml2/` | XML parser with its upstream license notice |

See [the results inventory](results/README.md) for coverage and the sampling criteria for each experiment.
