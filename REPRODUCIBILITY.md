# Reproducing the Neumann study (v3)

Work from `experiments/jcp_revision/exp16_neumann` on branch `manuscript-v3-neumann`. Files in earlier experiment directories and the guide below the historical divider describe v2. The v1.3.0 archive is **not** the Neumann dataset. New raw trajectories and weights have not been publicly released. The CSV files are sufficient for the figures and reported summary statistics, not for checkpoint-level replay.

### Fast path: plots and numerical summaries

From that directory run `matlab -batch "figures16('paper_inputs')"`. The five PDF/PNG pairs are written to `paper_inputs/figures/`. No Python, weights or transport solve is needed. The compact tables exclude historical amplitude-based current columns and concurrent solver timings.

Run `matlab -batch "review_metrics('paper_inputs')"` to check the test-set distances, three-seed ablations, contact shifts and half-step spectra at AA endpoints. The 380 mV prediction uses ordinary AA continuation, not the common initial state: `sensitivity380.csv` gives unscaled relative discrepancies (multiply by 100 for percentages). `training_cost.csv` sums the training and validation times of 1,500 epochs separately from CPU solution times. The JVP coefficient 0.01 was fixed from an earlier 50-epoch pilot, not selected on these sweeps.

## FNO names and run IDs

The architecture is fixed. Only the output map and training objective vary. Use the original IDs in commands, filenames and CSV selectors.

| Paper and figure label | Seed 50 ID | Change relative to FNO |
|---|---|---|
| FNO | `FNO_50` | Base log-density loss with a spatial difference penalty; clip negative outputs. |
| Softplus-FNO | `A_50` | Smooth positive output in place of clipping. |
| DQ-FNO | `B_50` | Add relative density and total charge errors, both with unit weight. |
| JVP-FNO | `C_50` | Match Jacobian-vector products along successive training states to density increments (weight 0.01). |
| Softplus-JVP-FNO | `AC_50` | Combine the smooth output and directional penalty. |

For Table 5 select `population=per_strategy` and `method=pure` in `paper_inputs/costs.csv`. With `rule=half`, `negative_ends` counts converged cases with negative predictions before clipping; `charge_only_at_limit` counts unsuccessful cases meeting only the correction tolerance. With `rule=aa_aitken` (AA: Anderson acceleration with Aitken relaxation), use mean updates and total neural calls. Take errors from `groups.csv` (`group=ablation`). The paired three-seed selector remains `FNO_C`.

## Article data map

All names below are relative to `paper_inputs/`. Relative errors are fractions; the manuscript reports percentages. Use the **primary** paired sets in the error tables, not the supplemental quadrature grids.

| Item | Input files and selectors |
|---|---|
| Table 1, training | offline.csv, coverage.csv; nn16.py, nn17.py |
| Table 2, Fig. 1 | groups.csv (architecture; unet_fno for text), benchmarks.csv and profiles120.csv |
| Fig. 2, response and extrapolation | response_half.csv, response_aa.csv, response_ood.csv (derivatives). For the extension panel use **extension.csv** (currents). |
| Table 3 | aggregation_FNO_50.csv, groups.csv (aggregation); training.csv and aggregation_MLP_49.csv for controls |
| Table 4, Fig. 3 | seed_means.csv, seeds_main.csv (FNO_C), seeds_derivatives.csv; for the plot match each model and seed to timing.csv (method=pure, shared_s), 119 half-step and 143 accelerated cases |
| Table 5 | Half-step counts from benchmarks.csv (method=pure, seeds 50/1/2), checked against seeds_main.csv (all_variants). Remaining columns use seed 50: costs.csv, benchmarks.csv and groups.csv (ablation). See offline.csv and fine_grid.csv for auxiliary checks. |
| Fig. 4 | turn.csv, switches.csv and crossings.csv: 10 mV full sweeps, separate 1 mV inset and brackets, threshold from the 10 mV forward TMM peak. |
| Table 6, Fig. 5 | ood_groups.csv and ood.csv for primary errors. Plot the 0–350 mV AA baseline from pairs.csv (aa_seeds, seed 50, Jref for TMM) and extension.csv for the 112 added conditions. alternative.csv holds 107 refined TMM currents on two independent paths, not replacements for gaps. case380.csv is a separate common-start test. |
| Table 7 | timing.csv and by_pass.csv (block=aa, all_s and all_gain for tmm, poly, rank, warm2, warm3, warm4); panel_ranking.csv, panel_confirmation.csv, panel_original.csv, panel_subset.csv, panel_classical.csv, panel_extras.csv and costs.csv for supporting diagnostics |
| Table 8 | groups.csv (fixed), pairs.csv (K = 0,1,2,3); strict is the count passing the separate TMM test |
| Table 9 | timing.csv, by_pass.csv, sources.csv; mean3 averages times across seeds within each pass before computing speedups |

Times are single-thread wall times for the self-consistent loop, including network input preparation and transfers, excluding startup, independent verification and final current integration. For each pass, sum over the indicated cases and compute speedup against TMM with the same update rule. Report medians of the times and the per-pass speedups separately. Table 7 uses all 144 cases and seed 50 for neural initialization. Table 9 includes failures in the full sweep and also reports the common successful cases.

The current uses flux transmission for open channels on the real energy axis. Original 80,000/40,000-interval eligibility is unchanged for tabulation. For the continuation plots, switches and 380 mV test, refined.csv and grid_history.csv document repeated doubling of flagged integrals until two successive relative changes are below 1e-4. Failed self-consistent solves remain gaps. Speedups concern single-thread solution loops, not terminal current integration.

## Full calculation from a fresh checkout

MATLAB R2025b with Parallel Computing Toolbox, PowerShell 7, Python 3.10, NumPy, SciPy 1.15, PyTorch 2.5.1 (CUDA 12.4 build for training), and the imports in the existing model sources are required. Set MATLAB pyenv to the same Python interpreter used for the NN commands. Run `pwsh -File prepare.ps1` from the experiment directory to populate the ignored NEW/summit runtime layout; this checks the existing sources and will refuse to replace different files. The historical split uses internal energy units of 1e-19 J despite the column name. Use a separate checkout for regenerated results. Keep source bytes unchanged during a run.

The following are the stage entry points, **not** a short test. MATLAB commands run from the experiment directory, in fresh processes with `-singleCompThread` for evaluation. Inspect each smoke/trial before the corresponding full pass. Do not mix sources, checkpoints or incomplete directories. GPU training can vary with the platform.

1. **Data and baseline (run01)**: in MATLAB run `generate16("smoke"); generate16("full"); assemble16; training_queue16(true); training_queue16(false); evaluation_queue16`. The MLP at epoch 1000 is the restart point only.
2. **Main models (run02)**: in the activated environment run `python -B nn17.py MLP_49 A_50 B_50 AC_50 --smoke`, then `python -B nn17.py all`. Run `extension17(true)` and `matlab -singleCompThread -logfile run02/evaluation.log -batch "extension17(false)"`. In MATLAB run `suite17("smoke"); suite17("core"); suite17("variants"); case380_17`. MLP continues to 1500 epochs. Use the run02 MLP for the article.
3. **Paired comparisons (run03)**: run `report=metrics18("final"); architecture25(report,true); architecture25(report,false); cohorts25(report,"trial"); cohorts25(report,"main")`. For each k in ["turn","grid","ood"] run `sweeps18(k,true); sweeps18(k,false); compare18(k,false)`. The initial run01–08 current outputs are legacy diagnostics only.
4. **Training controls (run04 and run05)**: run `python -B nn19.py all --smoke`, `supplement19(true)`, `python -B nn19.py all`, then `supplement19(false)`. For each j in ["FNO_50","MLP_49"] run `collect20(j,true); collect20(j,false)`, `python -B nn20.py JOB --smoke` (replace JOB by j), `aggregate20(j,true)`, `python -B nn20.py JOB`, then `aggregate20(j,false)`.
5. **Linearization (run06)**: `reference21("trial"); smoke_jac21; endpoints21("trial")`. Run `reference21(k)` for k in ["ood","half","aa"], then `refine21("trial"); adaptive21`. Run `refine21(k); endpoints21(k)` for the same three k. Run `response23("ood",true)` before `response23(k,false)` for each k; then `initial23(true); initial23(false); cohorts25(report,"derivatives")`. Keep only one completed analysis per rule in a fresh run. The optional same-state probe uses `same22(true); same22(false)`.
6. **Work and time (run07–08)**: call `panel24(stage)` in order: trial, screen, extras, ranking, confirmation, subset, original, classical. With no other jobs running, from PowerShell use `./queue26.ps1 *> run08/queue.log` after creating run08. Inspect failures and overlap markers before using `times=summarize26("all")`. For this publication only, short pass 3 and half pass 1 were repeated in isolation (queue28.ps1, retime28.m, verified28.m); sources.csv identifies the actual input hashes and marks the **original** intervals affected. A clean run needs no replacements.
7. **Final currents (run09)**: `pilot=check_flux27; post=postflux27(pilot,6); primary=metrics27(post); refdir=refine27(post)`. Inspect the analytic step, conservation, reciprocity and zero-bias diagnostics before processing all states. Use the tables_* subdirectory of refdir as refined. Set `sens` to the path of `sensitivity.csv` in the completed run06/analysis/ood run. Use `release29(primary,refined,times,"fresh_inputs"); review_metrics("fresh_inputs",pwd,sens,refdir); figures16("fresh_inputs")` to export the tables, add the three extracts and plot without replacing distributed CSV files. The original absolute potential sets the reservoir occupations while the wave problem uses U-U(0). This step does not retrain or iterate the devices.

---

## Historical instructions: v2 only

# Reproducing the revised manuscript

Use the **final numbering**: 12 main figures and 9 main tables. Figure 12 is
the hybrid Pareto comparison; the former timing bar chart is not a main figure.
Run commands from this checkout's root, without Python's `-O` option.

## Reproduce the publication figures and check the reported numbers

These commands use only files in Git. No checkpoint, account, MATLAB, CUDA,
LaTeX or transport calculation is needed. Use a fresh output directory.

```sh
python -m pip install -r requirements-figures.txt
python public_figures/reproduce.py check
python public_figures/reproduce.py render --out build/figures
python public_figures/reproduce.py table 5
python reference_data/four_models/evaluate.py
python verification/check_results.py
python -I -S -B experiments/jcp_revision/exp7_bistability_refined/public_replay.py check
python -I -S -B experiments/jcp_revision/exp7_bistability_refined/peak_audit/audit_peaks.py --check
```

The [figure and table index](PUBLIC_FIGURES.md) identifies each drawing
routine, its inputs and every main and supplementary table. The `table`
command prints a transcription of the published cells; it is **not** a new
numerical evaluation. The four-model evaluation and the independent checks
above instead recompute statistics from the archived numerical records.
The confirmed DeepONet sweep contains seven trials.

| Publication item | Numerical or drawing entry point |
|---|---|
| Figs. 1, 2 | `public_figures/legacy_plots.py` (workflow); `architecture_panels.py` (four panels) |
| Figs. 3, 4 | `public_figures/revision_figures.py` (groupwise closed-loop outcomes); [Fig. 4 same-state drawing](public_figures/legacy_plots.py), function `fig12_p1_density_vs_potential_transfer` |
| Figs. 5, 6 | `public_figures/analysis_plots.py`; conventional Jacobian and projected density response |
| Fig. 7 | `public_figures/revision_figures.py`; forward current-density curves |
| Fig. 8 | [Refined continuation: CSV check and redraw](experiments/jcp_revision/exp7_bistability_refined/README.md); [drawing routine](experiments/jcp_revision/exp7_bistability_refined/analyze_scan.py), function `draw` |
| Fig. 9 | `public_figures/analysis_plots.py` (spatial-grid comparison) |
| Figs. 10, 11, 12 | `public_figures/revision_figures.py`; exp5 extrapolation and first-order diagnostics, exp3 Pareto |
| Tables 1, 2, 3 | Four training protocols (`src/reference/study/programs`), device configuration (`solver.py`), test-set predictions; see index for model-specific input sources |
| Table 4 | `python reference_data/four_models/evaluate.py` |
| Table 5 | exp2 multiseed `seed_metrics.csv`, `tmm_reference.json`; `python verification/check_results.py` |
| Tables 6, 7 | Forward peak/valley measures and extrapolation strata; see figure/table index and exp5 report |
| Tables 8, 9 | exp3 strict convergence versus fixed correction budget; see experiment guide |

## Numerical experiments (external inputs required)

The recorded numerical environment was CPython 3.10.9, PyTorch 2.5.1+cu124,
NumPy 2.1.2 and SciPy 1.15.2. The full-scan timing comparison uses the
driver's fixed CPU thread settings; wall times are not portable. A CPU-only
environment is enough for the lightweight checks but is not the timed build.

```sh
python -m pip install -r requirements-experiments.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python tools/prepare_layout.py
python tools/prepare_layout.py --check
```

The preparation command verifies and copies tracked source files and compact
reference inputs to the relative directories used by the hash-pinned
drivers. It neither downloads binary data nor overwrites conflicting files.
Three historical MATLAB `purse.m` files retain their GBK-encoded comments;
their numerical source has not been transcoded.
Use the [experiment guide](EXPERIMENTS.md) for the seven numbered experiments,
run identifiers, entry points and full-run prerequisites. Use separate
working copies for expensive reruns; do not overwrite the published records.

- Core TMM, Poisson update and density interfaces: `src/reference/extensions/rtd_py/`.
  The four model definitions, training objectives and search scripts are under
  `src/reference/study/programs/`. The archived training-data builder is
  `src/dataset_generation/`.
- The original forward benchmark entry is
  `python work/fupeng_full_local_20261209/extensions/rtd_py/benchmark.py --method conventional`.
  The projected density-Jacobian analysis runs from
  `python work/jcp_manuscript_update_20261209/analysis/projected.py` after
  its benchmark and theory inputs are available. These are computations, not
  required steps for redrawing figures.
- Optional historical MATLAB comparison: after preparing the layout, run
  `dlmd` inside the corresponding strategy directory under
  `NEW/summit/experiments/full_grid_r2025b_20260804/` in a scratch checkout.
  Use the active MATLAB Python environment or set `RTD_PYTHON`. The strict
  MLP driver also accepts `RTD_MLP_CHECKPOINT` and verifies its digest. These
  path settings do not change the update or stopping rules.
- For the same-state comparison (Fig. 4), the prepared
  `NEW/summit/data/p1_same_state_probe/code/` contains
  `prepare_p1_predictions.py`, MATLAB's `matlab/run_p1_probes.m`, and
  `analyze_p1_results.py`, in that order. The stored plot inputs let readers
  draw the figure without executing MATLAB.

## External data and access

The [historical v1.3.0 data archive](https://pan.quark.cn/s/5e85e2ff6e7a)
is not a deposit of the later revision experiments. The
[external file inventory](data_archive/external_artifact_inventory.csv)
records exact byte sizes, SHA-256 hashes, availability and duplicate paths.
The [checkpoint selection manifest](data_archive/multiseed_checkpoint_access.csv)
distinguishes actual checkpoints from selection rules for which no weights
were retained. Consult the accompanying [archive instructions](data_archive/EXTERNAL_ARTIFACTS.md)
before attempting an exact rerun. No unpublished revision archive is implied.
Only load pickle and PyTorch files obtained from a trusted source and verify
their digests first.
