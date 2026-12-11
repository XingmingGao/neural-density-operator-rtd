# Variant C forward-sweep peak audit

**Result.** All 24 Variant C curves put both the peak and valley on the same
0.01 V grid points as the conventional Table 6 curve. Matching their voltages
does not guarantee matching their ratio. At the lowest energy C's peak current
is 0.054% to 0.141% high, but its valley current is 2.00% to 4.78% low;
PVCR is consequently 2.10% to 5.13% high. At the other energies the largest
absolute PVCR deviation is 0.1941%. Table 6's original direct-FNO PVCR result
(at most 0.17% using the printed values) is not a three-seed Variant C result.

Signed PVCR deviations, `100 * (C / conventional - 1)`, in percent. Triples
are ordered **seed 50, 1, 2**, all selected by validation total loss.

| Ef (eV, Table 6 label) | Peak / valley (V) | Conventional PVCR | Fixed half-step (%) | AA+Aitken (%) |
|---|---|---:|---|---|
| 0.0150 | 0.27 / 0.31 | 7.95765 | +4.543, +5.130, +2.104 | +4.550, +5.124, +2.104 |
| 0.0419 | 0.24 / 0.30 | 6.76350 | +0.132, +0.062, +0.194 | +0.132, +0.056, +0.189 |
| 0.0614 | 0.23 / 0.30 | 5.50172 | +0.083, +0.052, -0.005 | +0.081, +0.050, -0.007 |
| 0.0771 | 0.22 / 0.30 | 4.87362 | +0.077, +0.014, -0.010 | +0.078, +0.014, -0.011 |

**Definition and reference.** The public reference is the unrounded Table 6
`fom` record in [benchmark_metrics.json](../../../../public_figures/data/benchmark_metrics.json),
checked against [the archived currents](../../../../public_figures/data/sweep_currents.csv).
On the ascending 0.00--0.35 V sweep, take the
largest converged current at positive bias and the minimum from that peak
through 0.35 V, inclusive. Ties take the first grid point. Skip at most one
missing positive-bias current; do not interpolate. PVCR is peak current divided
by valley current. This is a global sampled maximum and a suffix minimum, not
a local-extremum detector or a refined peak-location estimate.

The primary reference above is the original Python conventional curve, matched
to the unrounded Table 6 figures of merit. The separate `fresh_TMM_AA` columns
in [per_seed.csv](per_seed.csv) use the same-batch Exp2 conventional AA+Aitken
sweep. There is no fresh conventional half-step sweep in this run. Using the
fresh control for either C rule leaves all voltage shifts zero and changes
the signed PVCR deviations by less than 0.004 percentage points. `Jp_raw` and
`Jv_raw` are in native solver current units, not A/cm2; the ratios are unitless.

**Cohort.** All six C arms converged at 144/144 planned conditions. Both
conventional series lack an accepted current at 0.0419 eV, 0.13 V. That gives
139 paired positive-bias samples per arm: 35, 34, 35, 35 by energy, versus
35 per energy for C alone. Neither the budget-limit current nor a replacement
value enters the reference curve. Removing this same pre-peak bias from C
changes none of its extrema or PVCRs. Subsequent converged fresh TMM points
remain in the comparison, as in the sweep; they inherit continuation past the
budget point. These are forward sweeps only, not evidence of reverse-branch
agreement, bistability, or sub-grid accuracy.

**Reproduce.** From the repository root, with Python 3.9+ and no third-party packages:

```sh
python -I -S -B experiments/jcp_revision/exp7_bistability_refined/peak_audit/audit_peaks.py --check
```

Omit `--check` to regenerate only `per_seed.csv`. To relocate the data, use
`--run <exp2_multiseed_final/evaluation/run01>` and
`--graphics-data <public_figures/data>`. Inputs are three pinned Exp2 CSVs
(`checkpoint_catalog`, `scanned_points`, `tmm_attempts`) and the pinned public
exports `sweep_currents.csv` and `benchmark_metrics.json`. The audit checks
the catalog identities (original C, not C_REPLAY, A+C, or a physical selector),
both exported pointwise current-error fields, grid coverage, all four unrounded
Table 6 reference extrema, and the own-grid versus common-grid results.
The delivered CSV was also independently checked against 864 native C and 144
native TMM point records and the original `paper_jcp/figures_new/numbers.json`.
