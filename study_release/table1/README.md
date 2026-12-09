# Table 1: pure-model forward scans

Run `python table1/evaluate.py` from `study_release/` (Python and NumPy only).
It aggregates `cases.csv` and checks **every** field of `model_facts.csv`,
the original four-row table. This is density replacement for the entire
self-consistency loop, **not** the later FNO initial-guess procedure.

There is one row per model, internal Fermi level and bias index: four models
times four levels times 36 forward biases. A stopped model is counted even
if the reference did not stop. The potential mean uses the intersection of
the two stopping flags, including zero bias. It averages
`norm(u_model-u_ref)/norm(u_ref)` on the full grid (dimensionless).
The current column averages `abs(J_model/J_ref-1)` over that intersection
at strictly positive bias, then multiplies by 100. Blank errors mean
excluded, never zero. A large U-Net current error is retained.
The auxiliary `gap_*_pct` fields summarize the first-order vector
discrepancy across paired cases; they do not enter either Table 1 mean.

### Re-extract from the exact measured outputs

```text
python table1/evaluate.py --benchmark PATH_TO_COMPLETED_RUN/extensions/results/benchmark --write-cases rebuilt_cases.csv
```

Use the five original files: `mlp.pkl`, `fno.pkl`, `unet.pkl`, `deeponet.pkl`
and `conventional.pkl`. Their individual SHA-256 digests are pinned in
`evaluate.py` and were checked against the successful run logs. The extractor
also verifies the hash of the bundled `extensions/results/theory_check.pkl`
before reading its first-order diagnostics. Only trusted, hash-matched
pickles are read. The four pure-model raw pickles are not bundled; all
scalar inputs needed to check the table are public in `cases.csv`.

### What produced the trajectories

The numerical entry point was
[`benchmark.run_ef` at b5b61755](https://github.com/XingmingGao/neural-density-operator-rtd/blob/b5b61755b71f6b5c44651129f64a255969474abd/jcp_extensions/rtd_py/benchmark.py).
The copy in the measured run was byte-identical to this Git blob. The local
driver mapped `(method, Ef, False, 1e-6, None, 1)` over the four levels
with four workers (one CPU thread per worker), checked the grid and
serialized the records. In a **separate completed upstream runtime layout**
with the four original model sources and checkpoints installed, the equivalent
upstream CLI command is:

```text
python extensions/rtd_py/benchmark.py --method mlp --bcxs 1 --tol 1e-6
```

Use `fno`, `unet`, `deeponet` and `conventional` in place of `mlp` for the
other runs. This optional solver command writes benchmark outputs; do not
run it over archived records. The FNO-only initial-guess setup does not
install the other three checkpoints. Reruns need not have the archived
pickle digests (the records contain timings); use the CSV route for direct
verification of the measured table.
