# Exp7: refined forward and reverse continuation

At the lowest benchmark contact energy (0.0149502553 eV), the sampled switching windows were **14 mV for conventional TMM, 4 mV for original FNO, and 2 mV for Variant C**. The two networks use seed 50. These are properties of the recorded numerical continuation histories, not physical stability classifications.

| Method | Forward drop (mV, scan order) | Reverse rise (mV, scan order) | Width from midpoints (grid bounds), mV |
|---|---|---|---|
| TMM | 301 to 302 | 288 to 287 | 14 (13 to 15) |
| FNO | 300 to 301 | 297 to 296 | 4 (3 to 5) |
| C | 300 to 301 | 299 to 298 | 2 (1 to 3) |

The coarse grid covers 0 to 350 mV in 10 mV steps. Each refined forward sweep starts at its model's coarse 260 mV forward state and runs through 330 mV in 1 mV steps; reverse starts from that endpoint. Normalize all currents by the maximum of the coarse TMM forward sweep. In each refined direction the unique half-peak crossing coincides with the largest signed jump; 40% and 60% of peak give the same bracket. The bounds above come from the two adjacent grid points on each branch, not a confidence interval or an interpolated threshold.

## Public replay

From this experiment directory (Python 3.10+):

```sh
python -I -S -B public_replay.py check
python -I -S -B peak_audit/audit_peaks.py --check
python -I -S -B test_public.py
python -B public_replay.py render --out figure8-output
```

The first three commands use the standard library only; the last uses NumPy and Matplotlib and requires a new or empty output directory. The [central figure renderer](../../../public_figures/reproduce.py) consumes the same drawing path. The standalone command writes `fig8_refined.pdf` and `fig8_refined.png`; it calls [the original drawing routine](analyze_scan.py) without running its state-dependent analysis.

- [points.csv](run01/full/points.csv): 216 coarse and 426 refined scalar records, including both shared-turn rows. [Protocol](run01/full/protocol.json) and [completion](run01/full/complete.json) identify the grid, tolerances, source, checkpoints and digests.
- [Brackets](results/jump_brackets.csv) and [crossing checks](results/crossing_checks.csv): recomputed from the CSV, including model/direction identity, residual threshold, shared currents, all 18 level checks and the three grid-width bounds.
- [Peak audit](peak_audit/README.md): a separate forward-only Table 6 check from Exp2 and public figure data (three seeds, two update rules, four energies). No inference about reverse-sweep agreement follows from this audit.
- [Release checksums](release.sha256) pin the original scan/analysis sources and the public numerical inputs, exports and replay entry points. The peak audit additionally verifies its five upstream inputs. Keep the original file bytes, including line endings.

## External replay

[run_scan.py](run_scan.py) and [analyze_scan.py](analyze_scan.py) are the unmodified numerical sources. The latter verifies both scalar and raw-state digests and explicitly compares potential vectors at the 260 mV anchor and 330 mV turn. **CSV replay checks the currents, not the vectors.** For the original vector checks, privately restore `run01/full/states.npz` matching the SHA-256 in `complete.json`; it is not distributed here. Do not pass the public CSV-only directory to the original analyzer without those states.

For a physical replay only, use a disposable checkout, prepare the [runtime layout and external inputs](../../../EXPERIMENTS.md), and restore the four hash-pinned benchmark pickles (`conventional`, `conventional_reverse`, `fno`, `fno_reverse`) to the benchmark directory. Restore the original FNO weights and the registered original C seed-50 validation-loss checkpoint (not C_REPLAY), the C selection, publication and interface records, and the pinned model, predictor and solver sources. Exact weight, solver, driver and pickle digests are in the formal protocol. Use trusted files only. From this experiment directory with the original numerical environment, the historical sequence is:

```sh
python -B run_scan.py smoke --out replay/smoke
python -B run_scan.py full --out replay/full
python -B analyze_scan.py replay/full replay/analysis
```

Start with absent scan destinations. The full driver requires a matching fresh smoke gate. No raw states, solver checkpoints, or rendered binaries are part of this directory.
