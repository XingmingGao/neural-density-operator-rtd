# Reproducibility audit

## Data split

- Offline cases: 1139 (797/171/171 train/validation/test).
- Offline samples: 13536 (9565/1896/2075).
- Case-level splits are disjoint: True.
- Exact overlap between the 144 closed-loop conditions and offline case IDs: 0.
- The closed-loop benchmark is a separate 4-by-36 condition grid. Its Ef values do not exactly occur in the 1139 offline cases, while its bias range lies inside the offline bias-index range. It is therefore an unseen/interpolated-Ef benchmark, not a wholly out-of-range benchmark.

## Training and search

| Model | runs | seed | batch | epochs | best epoch | lr | lambda_g | schedule |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| MLP | 7 | 49 | 128 | 1000 | 996 | 1e-05 | 0.01 | fixed |
| U-Net | 7 | 47 | 128 | 1500 | 513 | 0.0001 | 0.01 | fixed |
| DeepONet | 7 | 46 | 128 | 1500 | 505 | 0.0001 | 0.01 | fixed |
| FNO | 10 | 50 | 128 | 1500 | 1424 | 1e-05 | 0.01 | fixed |

## Uniform-tolerance MLP rerun

- Strict convergence: 108/144.
- Strict convergence within 2001 updates: 100/144.
- Paired physical/timing cases: 107.
- All 144 files record a tolerance of 1e-6 and the same offline-best checkpoint.

## Interpretation limits

- The archived checkpoint records select neural models by validation total loss. No separate held-out hybrid-parameter tuning set is archived; the hybrid values are therefore reported as fixed empirical benchmark settings.
- Pure MLP and FNO runs do not apply an explicit Pi_+ projection. Hybrid neural proposals do. The timing audit reports whether any archived finite final density contains a negative value.
