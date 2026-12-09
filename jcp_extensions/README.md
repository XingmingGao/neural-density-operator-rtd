# JCP extensions: Python solver, error-analysis checks and additional experiments

This folder adds the code and lightweight results behind the new material of the Journal of Computational
Physics version of the manuscript:

- Python port of the solver;
- verification of the error analysis;
- surrogate Jacobians and slow modes;
- classical accelerations and neural warm starts;
- retraining with new seeds;
- transfer to a finer grid;
- bistability;
- closed-loop data aggregation (DAgger).

The `main` branch of this repository is not changed.

## Layout

The scripts expect the following layout:

```
<root>/study/        the main-branch content of this repository, with the Quark data archive extracted over it
                     (provides programs/offline_training_sources, data/models, data/training)
<root>/extensions/   this folder (rtd_py/ and results/)
```

Concretely, copy or link `jcp_extensions/` to `<root>/extensions/`, and the repository root (with the archive
extracted) to `<root>/study/`. The scripts locate both folders relative to their own path.

## Scripts (`rtd_py/`)

| Script | What it does | Used in the manuscript |
|---|---|---|
| `solver.py` | Python port of the MATLAB RTD Poisson–Schrödinger solver (`dlmd.m` and helpers), in the same internal units | all Python results |
| `predictors.py`, `bridge_fno.py`, `bridge_multi.py` | load the four trained surrogates (MLP, U-Net, DeepONet, FNO) and predict n(u) in solver units | all surrogate runs |
| `benchmark.py` | closed-loop sequential bias scans with the conventional iteration or a pure surrogate. Options: `--reverse` (downward scan), `--bcxs 2` (twice finer grid), `--ckpt` (another checkpoint) | pure-surrogate table, bistability, grid transfer, seeds |
| `hybrids.py` | undamped iteration, Anderson acceleration (m = 3, 5), FNO fixed-point warm starts, fixed warm-start control | classical-acceleration table and figure |
| `theory_check.py` | finite-difference density Jacobians (frozen quadrature nodes), contraction factors, spectral radii, check of the fixed-point error identity | verification of the error analysis |
| `jacobian_check.py` | surrogate Jacobians by autograd, local rate of the surrogate iteration, slow-mode fractions | mechanisms of the closed-loop behavior |
| `train_seeds.py` | retrains the reported MLP/FNO configurations with new seeds | multi-seed table |
| `dagger.py` | closed-loop data aggregation (`collect`, then `finetune`) | DAgger table |
| `paper_figs.py` | the five new figures and `numbers.json` (every new number quoted in the text), written to `<root>/paper_jcp/figures_new/`; the copy delivered here is `results/paper_numbers.json` | new figures |
| `gen_paper_figs_ev.py` | regenerates the original figures with the Fermi level in eV and the hybrid names FNO-GD/DC/CC | original figures |
| `report_numbers.py`, `common.py` | helpers that read and summarize stored results | — |

Typical runs:

```bash
python rtd_py/benchmark.py --method conventional
python rtd_py/benchmark.py --method fno --reverse
python rtd_py/benchmark.py --method fno --bcxs 2
python rtd_py/hybrids.py aa3        # also conv_a05, conv_a1, aa5, fnofp_a05, fnofp_a1, fnofp_aa3, ctrl10
python rtd_py/theory_check.py
python rtd_py/jacobian_check.py
python rtd_py/paper_figs.py
```

## Results (`results/`)

This folder contains only the lightweight results:

- `paper_numbers.json`: the numbers quoted in the manuscript;
- logs of the theory and Jacobian checks;
- training summaries, histories and logs of the seed runs;
- fine-tuning logs of the DAgger runs.

The complete results, including the raw result records (`benchmark/*.pkl`) and all retrained and fine-tuned
checkpoints (`*.pt`), are attached to the release
[`jcp-extensions-results-v1`](https://github.com/XingmingGao/neural-density-operator-rtd/releases/tag/jcp-extensions-results-v1)
as `jcp_extensions_results_v1.zip`:

- size: 363,425,400 bytes (101 files, 409 MB unpacked);
- SHA-256: `cda5df21c428da83faa4e0ddd9e920156c07008f25fa20e3f154ab730716c47f`.

Unpack it inside this folder, so that its `results/` directory replaces the lightweight one. The scripts read the
records from there; `paper_figs.py` and `report_numbers.py` need no rerun of the experiments.

## Notes

- Fermi levels are stored in the solver unit 1e-19 J and shown in eV in the figures (1 eV = 1.602176634e-19 J).
- Timings in Python are not comparable to the MATLAB timings of the main branch. The manuscript uses Python only
  for counts of density evaluations, errors and diagnostics.
