# Experiment records

## Main comparison

The six algorithms are QHH, IEE, DVFS-T, GADVFS, QPHH and SL-DMSPSO (adapted). Within `comparison/`, each scan has a per-run CSV and a matching summary CSV.

| Scan | Settings | Workflow sizes | Archived rows across six algorithms |
|---|---|---|---:|
| Fixed | α = 1.5 and Rr = 0.93 | All 20 | 2,400 |
| Deadline | α = 1.1 through 2.0 in steps of 0.1 and Rr = 0.93 | All 20 | 24,000 |
| Reliability | Rr = 0.85 through 0.99 in steps of 0.02 and α = 1.5 | All 20 | 19,200 |

A run is identified within its scan by dataset, constraint setting, algorithm and seed. The scans share a constraint setting. Use the file corresponding to the analysis instead of concatenating overlapping cases. `R_con` is the instance-specific target. `R_G` is the achieved workflow reliability. Use the stored feasibility flags when reproducing results because some historical fields were exported at reduced precision.

The summary files contain counts for all runs and the mean and sample standard deviation of energy over feasible runs. Empty statistics indicate insufficient observations. The deadline figure displays the 100-task and largest-size instances. The reliability figure displays the largest size only. Epigenomics has 997 tasks at that size.

`fixed_wilcoxon.csv`, `fixed_wilcoxon_configuration_pairs.csv` and `scan_wilcoxon.csv` are the archived paired-test outputs. The scan file distinguishes the plotted workflows from the full dataset in its `scope` column. `qphh_PC1_protocol.txt` records the QPHH reliability experiment settings. `sl_dmspso_environment.csv` contains the environment comparison for the SL-DMSPSO runs.

The seven-state QHH comparison contains 7,200 independent runs across the two scans. Both scans ran their own 400 cases at the common setting. The fixed table uses the deadline scan. `qhh7_station_runs.csv` retains the original QHHTanh label, workstation, iterations, search time and executable hash for each run. `feasibility_totals.csv` summarizes the six algorithms across all workflow sizes.

The QPHH reliability scan used a separate workstation run at the common setting. The fixed table uses the deadline-scan QPHH batch. SL-DMSPSO reuses the same common-setting runs in both scans. The two scans therefore contain 6,800 distinct SL-DMSPSO runs.

## Supporting experiments

| Location | Contents |
|---|---|
| `response/table_vi_ablation/` | Component ablation, per-run measurements, paired energies and significance results |
| `response/beta_uasa_rr_sweep_20261128/` | UASA-initialized MG-DVFS with and without the margin factor, full or fixed-server refinement, and the reliability-filtered suite totals |
| `response/beta_rr_sweep_20261128/` | Corresponding HEFT-R-initialized full and fixed-server run records |
| `response/organized_20261112/calibration_*/` | 100-task and large-workflow parameter calibration and cross-scale comparisons |
| `response/reviewer_figures/calibration/` | Normalized calibration data for the figures |
| `response/qhh_learning_pilot_20261112/` | Learning pilot runs and paired results |
| `convergence_5seeds_main_select/`, `ablation_*` | Earlier convergence traces and algorithm-variant experiments, with the original variant labels |

The two β figures use different eligibility rules. The scan-mechanism panels at Rr = 0.93 use fixed-server pairs for which both variants satisfy both constraints. The suite boxplot uses the reliability criterion and sums all ten workflows per seed in each variant of full MG-DVFS. The deadline flag is retained in the raw data for either analysis.
