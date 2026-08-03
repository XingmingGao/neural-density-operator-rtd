# Neural Electron-Density Operators for RTD Self-Consistent Solvers

This repository accompanies the manuscript **"Acceleration of Poisson--Schrodinger Self-Consistent Solvers Based on Neural Electron-Density Operators."** It contains the source code, processed tables, model-selection summaries, paper figures, and manuscript files used to evaluate learned electron-density operators inside a one-dimensional resonant-tunneling-diode self-consistent solver.

## Main findings represented by this release

- MLP, U-Net, DeepONet, and FNO checkpoints are compared under a common offline protocol.
- The selected MLP and FNO checkpoints are evaluated inside the same Poisson--Newton closed loop.
- Numerical convergence, physical endpoint accuracy, self-consistent-loop speedup, and end-to-end speedup are reported separately.
- Three fixed empirical FNO hybrid strategies combine neural predictions with conventional density evaluations.

## Repository layout

- `paper/`: final LaTeX source, compiled PDF, and referenced figures.
- `figures_generated/`: backup copies of the generated PDF and PNG figures.
- `programs/`: statistics, figure-generation, theory-diagnostic, manifest, and verification scripts.
- `data/derived/`: machine-readable aggregate and case-level tables used by the manuscript.
- `data/offline_summaries/`: selected offline sweep summaries for MLP, U-Net, DeepONet, and FNO.
- `data/strategy_code/`: MATLAB and Python source files for the conventional, pure-operator, and hybrid strategies.
- `experiments/`: source code, settings, tables, reports, and figures for the uniform-tolerance MLP evaluation.
- `environment/`: Python and software environment records.
- `reports/`: reproducibility, theory, citation, and visual-quality checks.
- `zenodo/`: metadata and instructions for the complete data archive.

## Data availability

The GitHub repository intentionally excludes large MAT records and model checkpoints. The complete reproducibility archive contains those files with SHA-256 manifests and is prepared separately for Zenodo. After downloading the archive, extract it so that its `data/`, `experiments/`, and `manifest/` directories overlay the repository root.

No model retraining is required to regenerate the reported statistics and figures. The archived records are read directly.

## Reproduce the paper outputs

Requirements:

- Python 3.11
- packages in `environment/requirements.txt`
- MATLAB R2023a for rerunning MATLAB strategy code
- XeLaTeX for compiling the manuscript

After extracting the complete data archive over the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File programs/run_all.ps1
```

To compile only the manuscript:

```powershell
Set-Location paper
xelatex -interaction=nonstopmode manuscript.tex
xelatex -interaction=nonstopmode manuscript.tex
```

## Scope of the release

The scripts reproduce statistics, diagnostics, figures, and the manuscript from archived outputs. They do not retrain neural operators or rerun the complete strategy benchmark by default. Training and strategy entry points are retained for methodological transparency.

## Citation

Please use the metadata in `CITATION.cff`. A versioned Zenodo DOI will be added when the complete archive is deposited.

## Licenses

Source code is released under the MIT License. Data, figures, and documentation are released under CC BY 4.0; see `LICENSE-DATA.md`.
