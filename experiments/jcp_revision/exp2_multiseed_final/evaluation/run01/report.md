# Stage 3, step 1: multi-seed evaluation

Fresh TMM AA+Aitken: {'converged': 143, 'budget': 1}, 227.4 s for all 144 attempts. At Ef index 1, 0.13 V: budget, 2001 calls, 171.3 s.
Paper/fresh TMM intersection 143. Common successful benchmark sites: 143, positive-bias sites: 139. No TMM Jacobians were constructed.
Unique measured surrogate deployments: 14. Rho provenance on unique endpoints: {'bound_prior_endpoint': 576, 'fresh_endpoint_AD': 3456}.

Within-seed means first; the entries below are means across matched seeds, with observed seed ranges. See multiseed_summary.csv for all means, ranges and metric-specific seed counts.

| Selector | Seeds | Variant | Rule | Updates | Reduction vs same-seed baseline (%) | Mean U RelL2 (%) | eJ (%) | Median endpoint rho | Speedup, paired / all attempts |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| primary_val_loss | 50,1,2 | BASELINE | half | 35.43 [35.03, 36.06] | 0 [0, 0] | 0.1815 [0.1202, 0.2435] | 0.3658 [0.2326, 0.4362] | 0.9719 [0.971, 0.9733] | 2.776 [2.728, 2.802] / 11.18 [10.96, 11.3] |
| primary_val_loss | 50,1,2 | C | half | 16.82 [15.84, 18.12] | 52.51 [48.28, 55] | 0.1217 [0.1034, 0.1484] | 0.3731 [0.3145, 0.4648] | 0.9138 [0.9123, 0.9166] | 5.653 [5.257, 5.951] / 22.81 [21.22, 24] |
| primary_val_loss | 50,1,2 | AC | half | 19.32 [17.2, 20.95] | 45.4 [40.47, 52.29] | 0.1934 [0.132, 0.2899] | 0.4802 [0.368, 0.6665] | 0.9154 [0.9055, 0.9233] | 4.971 [4.585, 5.507] / 20.05 [18.48, 22.22] |
| primary_val_loss | 50,1,2 | BASELINE | aa_aitken | 7.114 [7.021, 7.175] | 0 [0, 0] | 0.1856 [0.1242, 0.2476] | 0.3752 [0.2426, 0.4465] | 0.9719 [0.971, 0.9733] | 11.88 [11.74, 12.06] / 47.88 [47.3, 48.61] |
| primary_val_loss | 50,1,2 | C | aa_aitken | 4.702 [4.455, 5.105] | 33.92 [28.57, 36.65] | 0.1228 [0.1055, 0.1489] | 0.3744 [0.3161, 0.4654] | 0.9138 [0.9123, 0.9166] | 16.87 [15.73, 17.55] / 67.97 [63.44, 70.64] |
| primary_val_loss | 50,1,2 | AC | aa_aitken | 5.068 [4.608, 5.336] | 28.73 [24, 35.77] | 0.1946 [0.1328, 0.2906] | 0.4816 [0.3715, 0.6665] | 0.9154 [0.9055, 0.9233] | 15.83 [15.14, 17.04] / 63.77 [60.95, 68.71] |
| sensitivity_val_phys | 1,2 | BASELINE | half | 35.15 [34.24, 36.06] | 0 [0, 0] | 0.1085 [0.09686, 0.1202] | 0.2167 [0.2008, 0.2326] | 0.9724 [0.9715, 0.9733] | 2.802 [2.728, 2.876] / 11.28 [10.96, 11.59] |
| sensitivity_val_phys | 1,2 | C | half | 16.17 [15.84, 16.5] | 53.99 [53.74, 54.25] | 0.1083 [0.1034, 0.1131] | 0.3273 [0.3145, 0.3401] | 0.9144 [0.9123, 0.9166] | 5.851 [5.751, 5.951] / 23.6 [23.21, 24] |
| sensitivity_val_phys | 1,2 | AC | half | 16.87 [16.54, 17.2] | 51.99 [51.7, 52.29] | 0.1259 [0.1199, 0.132] | 0.35 [0.3319, 0.368] | 0.9052 [0.905, 0.9055] | 5.606 [5.507, 5.704] / 22.62 [22.22, 23.03] |
| sensitivity_val_phys | 1,2 | BASELINE | aa_aitken | 7.217 [7.175, 7.259] | 0 [0, 0] | 0.1107 [0.09716, 0.1242] | 0.2217 [0.2008, 0.2426] | 0.9724 [0.9715, 0.9733] | 11.71 [11.69, 11.74] / 47.19 [47.08, 47.3] |
| sensitivity_val_phys | 1,2 | C | aa_aitken | 4.5 [4.455, 4.545] | 37.64 [36.65, 38.63] | 0.1098 [0.1055, 0.1141] | 0.3289 [0.3161, 0.3417] | 0.9144 [0.9123, 0.9166] | 17.44 [17.32, 17.55] / 70.23 [69.83, 70.64] |
| sensitivity_val_phys | 1,2 | AC | aa_aitken | 4.759 [4.608, 4.909] | 34.07 [32.37, 35.77] | 0.1271 [0.1213, 0.1328] | 0.3521 [0.3327, 0.3715] | 0.9052 [0.905, 0.9055] | 16.63 [16.21, 17.04] / 67.04 [65.38, 68.71] |

## Offline, negative endpoints and time

The relative offline metrics are percentages. Pre-negative counts are numbers of converged endpoints with at least one negative node before any final projection; AC is the native smooth output.

| Selector | Seeds | Variant | Rule | Density (%) | Charge (%) | Pre-negative endpoints | Paired loop s | All-attempt loop s |
|---|---|---|---|---:|---:|---:|---:|---:|
| primary_val_loss | 50,1,2 | BASELINE | half | 0.06266 [0.04899, 0.08095] | 0.03473 [0.02364, 0.04407] | 6.667 [4, 11] | 20.2 [20.01, 20.55] | 20.35 [20.12, 20.74] |
| primary_val_loss | 50,1,2 | C | half | 0.09425 [0.08168, 0.113] | 0.04418 [0.03968, 0.05181] | 18.33 [9, 31] | 9.944 [9.42, 10.66] | 9.996 [9.475, 10.71] |
| primary_val_loss | 50,1,2 | AC | half | 0.1423 [0.09876, 0.1719] | 0.05751 [0.03332, 0.07878] | 0 [0, 0] | 11.35 [10.18, 12.23] | 11.41 [10.23, 12.31] |
| primary_val_loss | 50,1,2 | BASELINE | aa_aitken | 0.06266 [0.04899, 0.08095] | 0.03473 [0.02364, 0.04407] | 6.333 [3, 11] | 4.719 [4.649, 4.775] | 4.75 [4.678, 4.807] |
| primary_val_loss | 50,1,2 | C | aa_aitken | 0.09425 [0.08168, 0.113] | 0.04418 [0.03968, 0.05181] | 18.33 [9, 31] | 3.332 [3.195, 3.564] | 3.354 [3.219, 3.585] |
| primary_val_loss | 50,1,2 | AC | aa_aitken | 0.1423 [0.09876, 0.1719] | 0.05751 [0.03332, 0.07878] | 0 [0, 0] | 3.552 [3.289, 3.702] | 3.576 [3.31, 3.731] |
| sensitivity_val_phys | 1,2 | BASELINE | half | 0.04787 [0.04675, 0.04899] | 0.02249 [0.02134, 0.02364] | 7 [5, 9] | 20.03 [19.5, 20.55] | 20.18 [19.62, 20.74] |
| sensitivity_val_phys | 1,2 | C | half | 0.08489 [0.08168, 0.0881] | 0.04574 [0.03968, 0.05181] | 12 [9, 15] | 9.585 [9.42, 9.749] | 9.637 [9.475, 9.799] |
| sensitivity_val_phys | 1,2 | AC | half | 0.1018 [0.09876, 0.1049] | 0.03802 [0.03332, 0.04272] | 0 [0, 0] | 10 [9.828, 10.18] | 10.05 [9.875, 10.23] |
| sensitivity_val_phys | 1,2 | BASELINE | aa_aitken | 0.04787 [0.04675, 0.04899] | 0.02249 [0.02134, 0.02364] | 7 [5, 9] | 4.786 [4.775, 4.797] | 4.819 [4.807, 4.83] |
| sensitivity_val_phys | 1,2 | C | aa_aitken | 0.08489 [0.08168, 0.0881] | 0.04574 [0.03968, 0.05181] | 12 [9, 15] | 3.216 [3.195, 3.236] | 3.238 [3.219, 3.257] |
| sensitivity_val_phys | 1,2 | AC | aa_aitken | 0.1018 [0.09876, 0.1049] | 0.03802 [0.03332, 0.04272] | 0 [0, 0] | 3.374 [3.289, 3.458] | 3.394 [3.31, 3.478] |

## Seed 50 selections

| Model | Selector | Epoch (1-based) | Rule | Updates | Mean U (%) | eJ (%) | Pre-negative | Median rho |
|---|---|---:|---|---:|---:|---:|---:|---:|
| BASELINE | val_total | 1425 | half | 35.03 | 0.1809 | 0.4362 | 4 | 0.971 |
| BASELINE | val_total | 1425 | aa_aitken | 7.147 | 0.185 | 0.4465 | 3 | 0.971 |
| C | val_total | 354 | half | 18.12 | 0.1484 | 0.4648 | 31 | 0.9124 |
| C | val_total | 354 | aa_aitken | 5.105 | 0.1489 | 0.4654 | 31 | 0.9125 |
| AC | val_total | 293 | half | 19.82 | 0.1583 | 0.406 | 0 | 0.9174 |
| AC | val_total | 293 | aa_aitken | 5.259 | 0.1605 | 0.4068 | 0 | 0.9174 |
| AC | val_rel_n_phys | 1419 | half | 16.94 | 0.1063 | 0.3128 | 0 | 0.9045 |
| AC | val_rel_n_phys | 1419 | aa_aitken | 4.524 | 0.1073 | 0.3135 | 0 | 0.9045 |
| C_REPLAY | val_total | 363 | half | 18.62 | 0.1436 | 0.5355 | 4 | 0.9124 |
| C_REPLAY | val_total | 363 | aa_aitken | 5.105 | 0.1452 | 0.5354 | 4 | 0.9124 |
| C_REPLAY | val_rel_n_phys | 1182 | half | 15.87 | 0.1017 | 0.3635 | 22 | 0.9024 |
| C_REPLAY | val_rel_n_phys | 1182 | aa_aitken | 4.622 | 0.1028 | 0.3644 | 22 | 0.9024 |

## Accounting

Val loss is primary. Val physical RelL2 is a separate sensitivity analysis. Missing or replay-only checkpoints are never substituted. A shared measurement ID means identical weights and transform for two selectors, not an additional seed.
TMM and neural totals are sums of self-consistent loop times only. Paired speedup excludes any unpaired point from both numerator and denominator. All-attempt cost ratio includes the 0.13 V attempt; it does not claim all 144 TMM solves converged.
Percent reductions compare update sums over identical sites with the baseline of the same seed and selection. No archival wall times or speedups are reused. Negative endpoints refer to all converged cases; AC's native smooth inverse has no final projection. Rho is at each surrogate's own endpoint, for the specified one-state half-step, never a derivative of the history-dependent AA algorithm.
Unavailable entries: [('BASELINE_s50_val_rel_n_phys', 'No archived checkpoint identified for physical-selected epoch; never substitute val_total.'), ('C_s50_val_rel_n_phys', 'No archived physical-best C weight; recovery requires verified trajectory, not just a history row.')]
