# Theory diagnostics

Status: **PASS**

## Discrete Poisson-Newton sensitivity

- P1 files: 20.
- State-model pairs: 300.
- Selected MLP/FNO state-model pairs: 200.
- Maximum relative residual of the exact resolvent identity: 6.303e-12.
- Maximum stored-potential reconstruction residual: 4.426e-12.
- Maximum observed-error / proved-bound ratio: 0.652359.
- Maximum selected-model observed-error / proved-bound ratio: 0.521529.

## Directional secant diagnostic

- Traditional trajectories: 144 total, 143 converged.
- Same-damping pairs in converged trajectories: 1582.
- Infinity-norm secant ratio: median 0.648618, p90 0.760952, maximum 1.109972.
- Fraction below one: 0.999368.
- Converged conditions with at least one ratio above one: 1.

These secant ratios probe only directions joining consecutive stored states. They cannot upper-bound the full Jacobian norm; ratios below one therefore do not prove contraction.
