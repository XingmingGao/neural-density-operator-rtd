# Author code handoff

This branch contains the author's pre-collaboration RTD solver, dataset generation,
training and diagnostic programs. It does not include the coauthor's later
Python solver, manuscript, checkpoints or run outputs.

- `programs/dataset_generation/`: trajectory generation and dataset builders.
- `programs/offline_training_sources/`: four surrogate architectures.
- `experiments/full_grid_r2025b_20260804/`: conventional and hybrid solvers.
- `data/p1_same_state_probe/code/`: same-state comparisons.
- `programs/closed_loop_stability/`: FNO local stability diagnostic.

The full pipeline expects the reorganized study data tree; a code-only checkout
does not supply the inputs. From an activated Python environment, verify the
diagnostic against an existing study package, or run the synthetic tests alone:

```powershell
python -B programs/closed_loop_stability/diagnose_fno.py --check-inputs --package-root PATH_TO_STUDY
python -B -m unittest discover -s programs/closed_loop_stability -p test_core.py -v
```

Set `RTD_PYTHON` when the MATLAB launchers need a particular Python executable.
The main branch retains the previous release entry point.
