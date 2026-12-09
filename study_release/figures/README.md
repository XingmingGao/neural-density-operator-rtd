# Publication figures: endpoint diagnostics and initial-guess selection

Use `endpoint.pdf` and `timing.pdf` for typesetting. The same figures are
provided as 320 dpi PNGs. These are two distinct experiments: Figure 1
diagnoses *pure surrogate* endpoints; Figure 2 times *conventional solves*
with two different initial-guess rules.

## Captions

**Figure 1. First-order prediction of the endpoint potential-energy error.**
(a) Each point pairs the observed interior-grid error norm (horizontal)
with the first-order predicted norm (vertical), in eV on identical log
scales. The dashed diagonal denotes equal magnitudes. The difference
vector is the converged pure-surrogate potential energy minus the
converged TMM reference at the same Fermi level and bias. The prediction
uses the residual and density discrepancy at that surrogate endpoint and
the linearization at the reference. This is a retrospective diagnostic,
not a training example, forecast or bound. (b) Empirical cumulative
fraction of paired endpoints versus the relative Euclidean norm of
the vector prediction error (percent; log horizontal axis). This includes
direction error, which (a) alone cannot show. FNO, MLP, U-Net and DeepONet
contribute 143, 107, 143 and 36 matched points. FNO median / 90th percentile
discrepancy: 0.7524% / 2.2877%.

**Figure 2. Cost of selecting the initial guess for a conventional solve.**
Horizontal axes show summed self-consistency time (s), with different ranges
for full scans and repeats. Within each row group the upper bar is conventional
continuation and the lower bar uses FNO to rank initial guesses; both then use
conventional TMM with Anderson(3) and Aitken-type relaxation and the same TMM
stopping test. (a) In each full scan the solid segment sums the same 143
jointly converged cases. The hatched segment adds the cost of the one case
where both methods exhausted the budget (0.04188 eV, 0.13 V; budget 2001).
Labels at bar ends are inclusive totals for all 144 attempts. (b) The two
108-case runs comprise three complete 36-bias sweeps each. All 108 cases
converged; the entire Fermi level containing the failed point was omitted by
design. The repeats are not further full-scan replicates. Final current
integration, network training/loading and common warm-up are not timed.

| Batch | Conventional: paired + failed = inclusive (s) | FNO-selected start: paired + failed = inclusive (s) | Conventional/FNO: paired; inclusive |
|---|---:|---:|---:|
| Initial full scan | 54.63 + 164.24 = 218.87 | 35.36 + 164.21 = 199.57 | 1.54; 1.10 |
| Confirmation | 53.62 + 164.49 = 218.11 | 35.09 + 165.23 = 200.32 | 1.53; 1.09 |
| 108-case run 1 | 40.61 + 0 = 40.61 | 26.26 + 0 = 26.26 | 1.55; 1.55 |
| 108-case run 2 | 40.66 + 0 = 40.66 | 26.35 + 0 = 26.35 | 1.54; 1.54 |

Rounded independently. This comparison measures the selection procedure as
a whole versus conventional continuation; it does not isolate the incremental
benefit of neural scoring over a non-neural polynomial predictor.

## Redraw from the CSVs

With Python, NumPy and Matplotlib installed, run `python -B plot.py` in
this directory. No solver, model weights, private paths, TeX installation
or network access are required. For a fresh output directory:

```text
python -B plot.py --data . --out NEW_FIGURE_DIRECTORY
```

## Provenance and source ID regeneration

The two small CSVs are sufficient to recreate both figures. To regenerate
them from the measured archives, run the following from this directory:

```text
python -B extract.py --theory PATH_TO_LOCAL_RUN/extensions/results/theory_check.pkl --runs PATH_TO_EXPERIMENTS/hybrid_search_20261209 --out NEW_TABLE_DIRECTORY
python -B plot.py --data NEW_TABLE_DIRECTORY --out NEW_FIGURE_DIRECTORY
```

* Endpoint source: completed 2026-12-09 local theory diagnostic, SHA-256
  `8870a90e7b8325eae38a458de2c32dc18d8ecf71a7816fe8f7a15d4fbdb21564`.
  Source ID is `model:Ef_internal:idx`: lowercase archive tag, first
  stored key element formatted to six decimals (internal energy units),
  and zero-based bias index. The bias is `idx/100` V. For each available
  model subrecord, `observed_eV=err2/1.60218`, `predicted_eV=pred2/1.60218`,
  `vector_gap_pct=100*predgap2`. The gap is measured on vectors, not inferred
  from the difference between scalar norms. No training files are read.
* Timing sources: `full_rank1/cases.csv`, `confirm_full/cases.csv` and
  `repeat108/cases.csv` from the 2026-12-09 search. The exact SHA-256 for
  each is pinned in `extract.py`. Source ID is `batch:rep:method`;
  repetitions start at 0. Methods are `baseline` and `rank_fno`.
  Join those methods on `(rep, level, idx)` inside each batch; select records
  with both `ok` flags true for the paired time, and sum `seconds` without
  that filter for inclusive time. The extractor verifies the failed key
  and compares each count and time sum to the batch's `summary.csv`.
* Expected output CSVs (SHA-256):
  `endpoint.csv`: `807ced22c7f62a4e2537524953f1c720bee415eb2c2565b9513503cc6dcbb693`;
  `timing.csv`: `0108591ae53c4f5ea807ac2fb06c53d352885101900c4d55e6d092fdc7d0511d`.
  Tested with Python 3.11.5, NumPy 2.0.2 and Matplotlib 3.9.4. Rendered
  file hashes can differ with font, renderer or library versions.
