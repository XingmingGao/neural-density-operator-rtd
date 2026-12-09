# FNO initial guesses for a conventional RTD solve

The FNO ranks continuation and polynomial starting potentials. A conventional transfer-matrix density evaluation (TMM) and an Anderson(3) update with Aitken-type relaxation solve the selected state to the conventional tolerance. The FNO is not the final residual oracle. The non-neural `poly` comparator uses the highest available degree without neural ranking.

## Inspect or redraw, without rerunning scans

**Table 1 (pure-model forward scans):** [four-row factual table, per-case inputs, and source provenance](table1/README.md). Run `python table1/evaluate.py` to verify all counts and error means from the 576 released scalar records; no weights, pickles or solver run are needed.

Run commands below **from this directory**. `python prepare.py --check` checks the public files against SHA256SUMS (standard library only). Under `measurements/`, each batch has its original protocol, per-attempt CSV (including failures), and the matching numerical potential arrays. The four scan batches also have paired and inclusive summaries, breakdowns by level and independent check tables. Full scans contain 144 attempts per method; repeat108 excludes the entire level containing the budget failure, not just the failed point.

```text
python figures/extract.py --theory extensions/results/theory_check.pkl --runs measurements --out runs/tables
python figures/plot.py --data runs/tables --out runs/plots
```

The endpoint plot is a separate four-model retrospective diagnostic, not an initial-guess timing experiment. The plotting CSVs and two ready-to-use plots are under `figures/`; redrawing from the supplied CSVs requires neither PyTorch nor the archive below. Source code for the underlying endpoint calculation: [theory_check.py, pinned revision](https://github.com/XingmingGao/neural-density-operator-rtd/blob/b5b61755b71f6b5c44651129f64a255969474abd/jcp_extensions/rtd_py/theory_check.py).

## Prepare the solver

Use a checkout of this branch, including the inherited top-level `programs/` directory. Install the packages in `requirements.txt` in a fresh Python 3.10 environment; PyTorch CPU inference is sufficient. The measured host used Python 3.10.9, NumPy 2.1.2 and PyTorch 2.5.1+cu124, one thread. See the figure README for the rendering environment.

Download the historical `neural-density-operator-rtd-data-v1.3.0.zip` (759047709 bytes) from [the repository's Quark share](https://pan.quark.cn/s/5e85e2ff6e7a). The script checks the entire ZIP and extracts **only** `data/p1_same_state_probe/checkpoints/fno_offline_best/overall_best_n_operator_full.pt`. Alternatively, supply the same checkpoint by hash. The ZIP supplies the old FNO, **not** the December measurements. Do not extract the entire ZIP over the checkout.

```text
python prepare.py --archive PATH_TO_ZIP
# alternatively: python prepare.py --checkpoint PATH_TO_ORIGINAL_FNO_PT
```

The script installs the verified checkpoint and just two model-source files under the ignored `study/` tree expected by `extensions/rtd_py/predictors.py`. Both model files come from the inherited [author-programs base](https://github.com/XingmingGao/neural-density-operator-rtd/tree/357bc25c364a305043d9d0e08e695a470f2906a3/programs). The checkpoint SHA-256 is `29e22160b651a0c44625c8ca7802bde96c623b1ef00f6e99c1a393ba70ee4203`. This is the selected offline trajectory-density FNO (width 96, modes 32, 4 blocks; seed 50, 1500 epochs, batch 128, LR 1e-5, gradient-loss weight 0.01, selection by validation total loss), not a fit to this timing experiment. Retraining or the other three models' checkpoints are not required for these initial-guess experiments.

The actual Python TMM/Poisson solver and predictor adapter match the [public solver revision](https://github.com/XingmingGao/neural-density-operator-rtd/tree/b5b61755b71f6b5c44651129f64a255969474abd/jcp_extensions/rtd_py). The four small `experiments/aitken_matrix_20261209/aa_aitken_TMM_*.pkl` records come from `programs/aitken_matrix/run_matrix.py`; they provide the pre-update screening starts and the fixed scoring reference. The independent checker additionally reads the conventional half-step reference in `extensions/results/benchmark/`. Both references are supplied, so a preliminary 16-cell matrix run is unnecessary. Never load substitute or unverified pickle/checkpoint files.

## Regenerate measurements

Each solver command requires a **new** output directory. `--run .` means this directory, containing the assembled `study/` and the supplied `extensions/`. For example:

```text
python programs/hybrid_search/run_ranked.py --run . --methods rank_fno poly baseline --out runs/full_rank1
python programs/hybrid_search/confirm.py --run . --methods refined rank_fno baseline --out runs/confirm_full
python programs/hybrid_search/confirm.py --run . --methods refined rank_fno poly secant baseline --passes 2 --ef 0 2 3 --out runs/repeat108
python programs/hybrid_search/analyze_search.py runs/confirm_full
python programs/hybrid_search/check_endpoints.py runs/confirm_full --run .
```

For full_v1 use `run_search.py --run . --mode scan --methods baseline transfer secant quad_fno quad_plain --out runs/full_v1`. For screening use `--mode screen` with the method list in the corresponding protocol. Directory names in the examples are relative to this package; the two postprocessors write into the directory passed to them. Use a copy when reanalyzing frozen measurements.

The unmodified measurement protocols retain the original execution hashes. The public entry points differ from the final experiment sources only in their default runtime location; the earlier screen1 protocol records an earlier runner revision, not reconstructed here. Full scans start independently from zero; stored conventional endpoints are scoring targets, not initialization data for those scans. The inclusive total charges the 2001-update failure; final current integration, checkpoint loading, and common warm-up are outside the timer. Recomputed timings will vary by hardware and software. These are measurements on one device family, not timings for a complete device simulation.
