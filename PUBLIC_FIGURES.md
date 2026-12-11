# Reproducing the final article figures and tables

This release reproduces Figures 1–12 and S1.1–S1.8 offline. Numbering follows the compiled final article, not the historical asset filenames. Final Figure 12 is the two-panel accuracy–cost plot. The superseded timing-route chart is not included.

## Run

From the repository root, using Python 3.10 or later:

```sh
python -B public_figures/reproduce.py check
python -B public_figures/reproduce.py render --out figure-output
python -B public_figures/reproduce.py table 5
python -B public_figures/reproduce.py table S2.sec7
python -B public_figures/reproduce.py pixels --out figure-output
```

`check` and `table` use only the standard library. `render` requires [these tested packages](public_figures/requirements.txt) and a new or empty output directory. Use normal Python, not `-O`. Each style group runs in its own process with the Agg backend. No network, TeX, GPU, archive checkout, solver, training or serialized inputs are required. `pixels` additionally requires Poppler's `pdftoppm`. The CLI also works from another working directory when invoked by its full path.

## Figure map

Every row uses the `render` command above. Output basenames have the suffix `.pdf`. Input filenames refer to [public_figures/data/](public_figures/data/). Original repository-relative paths and SHA-256 hashes are in [origins.json](public_figures/origins.json); they are provenance identifiers, not runtime dependencies.

| Figure | Output basename | Input and origin |
|---|---|---|
| 1 | fig1_workflow_comparison | Summit workflow drawing; final-layout label substitutions. No observational input. |
| 2a–d | architecture_mlp, architecture_unet, architecture_deeponet, architecture_fno | Four original schematic panels in article order, from final-layout `architecture_panels.py`. No weights. |
| 3 | fig6_pure_operator_by_ef | Summit MATLAB `strategy_by_ef.csv` and `strategy_detail.csv`; counts out of 36, paired errors and nonzero-bias relative currents. Highest-level MLP errors are missing, not zero. |
| 4 | fig12_p1_density_vs_potential_transfer | Summit `p1_probe_detail.csv`; 100 finite pairs per model at the same prescribed inputs. The historical filename is not the article number. |
| 5 | fig_theory_check | `theory.json`: four conventional linearization series and paired prediction/error norms from the pinned theory check. Right-panel counts 107/143/143/36. |
| 6 | fig_mechanism | `theory.json` and `projected.json`: endpoint density medians, spectral radii and slow-mode projections from the theory and projected-derivative records. Original offline constants and seeded jitter. |
| 7 | fig8_iv_curve_comparison | Summit MATLAB `strategy_detail.csv`, forward currents in A/cm² checked against the separate raw-unit snapshot. The finite TMM budget-limit point at 0.13 V is not connected. |
| 8 | fig_bistability | `sweep_currents.csv`: lowest-energy forward/reverse conventional and FNO benchmark branches. Conventional forward peak denominator. |
| 9 | fig_grid_transfer | Same export: conventional 1 nm, conventional 0.5 nm and FNO 0.5 nm currents at four energies. Per-energy conventional 0.5 nm peak denominator. |
| 10 | exp5_ood_iv | Experiment 5 run02 `exp5_ood_metrics.csv`, `curve_metrics.csv` and `benchmark_aa.csv` (eight pinned AA+Aitken branches). Original gaps, finite-count/peak checks and final symmetric-log axes in panels 1 and 5. |
| 11 | exp5_ood_theorem6 | Experiment 5 run02 `theorem6.csv`; 29 of 30 reserved pairs. Shared observed-norm axis; discrepancy is 100 times the vector gap. |
| 12 | exp3_pareto_plot | Experiment 3 run01/full `table_3A.csv` and `table_3B.csv`. The inset enlarges three unchanged coordinates. 143 common pairs; fixed-budget solver times exclude the independent check. |
| S1.1 | fig7_fno_speedup_error_pareto | Summit `strategy_summary.csv`: paired MATLAB loop speedups and three endpoint errors. Not Figure 12's Python experiment. |
| S1.2 | fig_acceleration | `cost_calls.json`: historical Python means from the JCP analysis summary. MATLAB means and unit costs (63.9/1.92 ms) in original drawing routine. Final vector-text edit preserves bar geometry. Modelled times. |
| S1.3 | fig2_dataset_construction | Original training-set schematic; no observational input. |
| S1.4 | fig13_offline_dataset_distribution | Summit `offline_dataset_case_audit.csv`: split, stored energy, bias and retained iteration count per trajectory; eV conversion and benchmark overlay in plotter. |
| S1.5 | fig9_residual_convergence_case | `representative_case.json`: six pinned MATLAB cases, recorded update histories, 162 markers in total. No RMS fallback. |
| S1.6 | fig10_profile_comparison_case | Same six cases, final potential and density profiles at bias index 18 (0.17 V). |
| S1.7 | fig11_error_heatmap | Summit `strategy_detail.csv`: potential errors, convergence and finite-profile flags; one shared log scale. |
| S1.8 | exp6_learning_curves | Experiment 6 formal run `20261210T201339_583663Z`, `learning_curves.csv`: original 1000/1500 and cosine 2000/2000 consecutive epochs, no smoothing or padding. |

S2 contains no plots. The three S1 algorithm listings are not tables or figures.

## Table map

Use `python -B public_figures/reproduce.py table ID` for each ID below. Output is the **displayed** table as UTF-8 CSV, not a new measurement. [tables.json](public_figures/tables.json) identifies the exact final-layout source of every table. No separate generator for the typeset cells is supplied. [table_checks.py](public_figures/table_checks.py) compares numeric entries with archived summaries at their displayed precision, with the exceptions noted here.

| ID | Table and evidence |
|---|---|
| 1 | Training protocol: Summit `training_protocol_summary.csv`. DeepONet count requires review (below). |
| 2 | Physical/numerical setup: literal final-article specification; display and structure checked, no independent parameter regeneration. |
| 3 | Prescribed-potential validation/test metrics: `offline_metrics.json` from four selected Summit model summaries. |
| 4 | Direct replacement: `benchmark_metrics.json`, `pure_python`. Per-model paired endpoints. |
| 5 | Three-seed ablation: `seed_metrics.csv` from Experiment 2, primary validation loss, common benchmark; mean of per-seed speedups and negative counts in seed order 50/1/2. |
| 6 | I–V figures of merit: `benchmark_metrics.json`, `fom`; highest-energy MLP entries unavailable. |
| 7 | Extrapolation strata: Experiment 5 `strata.csv`, separate potential, current and derivative denominators. |
| 8 | Matched-tolerance initialization: `table_3A.csv`, joint and all-attempt speedups. |
| 9 | Fixed-budget correction: `table_3B.csv`, solve and check-inclusive times, 0/0/7/126 certified. |
| S1.1 | Paired efficiency: Summit `strategy_summary.csv`, each method's own paired set. |
| S1.2 | By-energy counts and endpoint errors: `strategy_by_ef.csv`. |
| S1.3 | Matched MLP/FNO: counts from `strategy_summary.csv` and intersection of `strategy_detail.csv`, 107 endpoint pairs, 104 nonzero-bias pairs. |
| S1.4 | Retrained seed ranges: `benchmark_metrics.json`, `seeds`, grouped by model and epoch-selection rule. |
| S1.5 | Paired endpoint errors: Summit `strategy_summary.csv`. |
| S1.6 | Classical accelerations: `benchmark_metrics.json`, `acceleration_python`; mean calls and modelled costs. |
| S1.7 | Grid transfer: `benchmark_metrics.json`, `grid_transfer`. Last row compares conventional currents across grids. |
| S1.8 | Equal-budget FNO aggregation: Experiment 4 run01 `exp4_dagger_ablation.csv`, initial/last selections. Four trained arms at 11,250 updates, reference at zero. |
| S1.MLP | Unnumbered MLP aggregation table after S1.8: `benchmark_metrics.json`, `dagger`. Added-state counts transcribed, not independently checked. |
| S1.9 | Fixed hybrid settings: literal S1 specification; display and structure checked, no independent settings extraction. |
| S1.10 | Non-paired recorded costs: Summit `strategy_attempt_costs.csv`, excluding `paired_valid`. |
| S1.11 | Fixed warm starts: Summit `simple_hybrid_baseline_summary.csv`. |
| S1.12 | Three-pass MATLAB timings: Summit `repeated_timing_summary.csv`; median/min/max on 24 conditions. |
| S2.sec2 | Unnumbered training table in §2: same source and count discrepancy as Table 1. |
| S2.sec7 | Unnumbered full scans in §7: `full_rank1.csv` and `confirm_full.csv` from the initial-guess study. Not the later Table 8 batch. |
| S2.sec8 | Unnumbered repeated scans in §8: `repeat108.csv` from the same study, two passes on 108 conditions each. |

**Review required:** Table 1 and S2 §2 both display **10** DeepONet trials. The archived protocol summary gives **7**; `deeponet_trials.csv` contains seven distinct archived runs. No evidence for the other three trials was identified here. The check reports both locations and preserves both records.

## Output checks

- The portable code retains the drawing sections from final-layout `drawing/revision_figures.py`, `drawing/architecture_panels.py`, Summit `generate_paper_figures_summit.py`, `gen_paper_figs_ev.py` and the December JCP `analysis/figures.py`. Archive-dependent input loaders were replaced with CSV/JSON. The AA baseline export multiplies converged raw currents by 17490427.539029796 to obtain A/cm²; an absent point remains absent. The sweep export retains bias order, raw converged current and missing values. Peak normalization happens in the drawing routine. All four coordinate digests from the original final-layout label audit are checked when plotting.
- [checksums.json](public_figures/checksums.json) covers portable data, table displays and code (LF-normalized SHA-256). Rendering checks expected filenames, PDF signatures, nontrivial sizes and source-level assertions. [render_reference.json](public_figures/render_reference.json) records each final-layout PDF hash, final/public PPM hashes and unequal-pixel fraction at 96 dpi.
- Verification used a relocated copy, Python 3.10.9, Matplotlib 3.10.1 (Agg, DejaVu Sans), NumPy 2.1.2, Pillow 11.0.0 and Poppler 26.11.0. **All 15 main assets plus S1.2 and S1.8 matched the final-layout rasters exactly.** The other six S1 assets, originally emitted by Matplotlib 3.11.2, matched page dimensions but not every pixel (1.30–7.13% differed). S1.5 applies the final labels directly rather than editing a frozen PDF. All 23 public rerenders matched their own reference rasters. These are renderer-specific comparisons, not claims of byte-identical PDFs.
