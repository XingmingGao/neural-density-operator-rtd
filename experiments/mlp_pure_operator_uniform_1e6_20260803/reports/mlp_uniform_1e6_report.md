# MLP pure-operator uniform-1e-6 report

## Status

- Formal cases: 144/144.
- Checkpoint hash matches: 144/144.
- Finite final states: 108/144.
- Strict convergence: 108/144.
- Files recording tolerance 1e-6: 144/144.
- Strict convergence within 2001 updates: 100/144.
- Maximum actual updates: 8817.
- Non-finite trajectories: 36/144.
- Training runs: 0.
- MATLAB batches: 1.

## Results by Ef

| Ef | finite | strict | non-finite trajectory | median iterations | median U RelL2 |
|---:|---:|---:|---:|---:|---:|
| 0.023953 | 36/36 | 36/36 | 0/36 | 77 | 0.003147 |
| 0.067097 | 36/36 | 36/36 | 0/36 | 80.5 | 0.005357 |
| 0.098348 | 36/36 | 36/36 | 0/36 | 1.24e+03 | 0.2654 |
| 0.123456 | 0/36 | 0/36 | 36/36 | 2 | nan |

## Comparison with the previous mixed-tolerance run

- Cases with changed finite-state outcome: 36/144.
- Cases with changed strict-convergence outcome: 36/144.
- Both runs use the same offline-best MLP checkpoint and continuation path. Only the four zero-bias stopping tolerances differ.

## Interpretation limit

This rerun standardizes the numerical stopping rule. It does not by itself prove a convergence theorem or explain density-to-potential error transfer.
