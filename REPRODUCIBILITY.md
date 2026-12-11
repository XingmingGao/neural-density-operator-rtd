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
