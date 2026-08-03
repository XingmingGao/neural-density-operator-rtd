# Closed-Loop Evaluation of Neural Electron-Density Operators for RTD Solvers

This repository accompanies the study **"Closed-Loop Evaluation and Hybrid Acceleration of Neural Electron-Density Operators for Poisson--Schrodinger Solvers."** It contains the source code, processed tables, model-selection summaries, generated figures, and reproduction instructions used to evaluate learned electron-density operators inside a one-dimensional resonant-tunneling-diode self-consistent solver. The manuscript itself is not distributed through this repository.

## Main findings represented by this release

- MLP, U-Net, DeepONet, and FNO checkpoints are compared under a common offline protocol.
- The selected MLP and FNO checkpoints are evaluated inside the same Poisson--Newton closed loop.
- Numerical convergence, reference-relative endpoint agreement, self-consistent-loop speedup, and end-to-end speedup are reported separately.
- Three fixed empirical FNO hybrid strategies combine neural predictions with conventional density evaluations.
- Two fixed-warm-start controls and a three-pass timing audit test the strategy-specific and timing claims.

## Repository layout

- `figures_generated/`: backup copies of the generated PDF and PNG figures.
- `programs/`: statistics, dataset-audit, figure-generation, timing-audit, theory-diagnostic, manifest, and verification scripts.
- `data/derived/`: machine-readable aggregate and case-level tables used by the manuscript.
- `data/offline_summaries/`: selected offline sweep summaries for MLP, U-Net, DeepONet, and FNO.
- `data/strategy_code/`: MATLAB and Python source files for the conventional, pure-operator, and hybrid strategies.
- `experiments/`: source code, settings, tables, reports, and figures for the uniform-tolerance MLP evaluation.
- `environment/`: Python and software environment records.
- `reports/`: reproducibility, theory, citation, and visual-quality checks.
- `data_archive/`: download information, inventory, and checksums for the complete data archive.

## Data availability

The GitHub repository intentionally excludes large MAT records and model checkpoints. The currently public reproducibility archive is shared through [Quark Drive](https://pan.quark.cn/s/e0a2cc65ad44) as `neural-density-operator-rtd-data-v1.0.0.zip` (543,829,263 bytes). Its SHA-256 digest is `B32387E1B4C19E8FA78AEDD5A65EEC919F1DAC04290A401E4DFB290CA2C380A9`. It contains the original six-strategy records.

The updated `neural-density-operator-rtd-data-v1.1.0.zip` archive adds the fixed-warm-start controls, rejected periodic smoke tests, three-pass R2025b timing records, and the synchronized revision package. Its size is 638,976,396 bytes and its SHA-256 digest is `E1F0C0E30C707D3F7639DBB27F9D05C368232E95FE827264E51D631B3BEB5726`. The archive has passed a full ZIP CRC test. Its new Quark link will be posted here after manual upload.

After downloading a complete archive, extract it so that its `data/`, `experiments/`, and `manifest/` directories overlay the repository root.

No model retraining is required to regenerate the reported statistics and figures. The archived records are read directly.

## Reproduce the reported outputs

Requirements:

- Python 3.11
- packages in `environment/requirements.txt`
- MATLAB R2023a for the archived full-grid strategy environment
- MATLAB R2025b for reproducing the separate three-pass timing audit

After extracting the complete data archive over the repository root, run:

```powershell
powershell -ExecutionPolicy Bypass -File programs/run_all.ps1
```

## Scope of the release

The scripts reproduce statistics, diagnostics, and figures from archived outputs. They do not retrain neural operators or rerun the complete strategy benchmark by default. Training and strategy entry points are retained for methodological transparency.

## Citation

Please use the metadata in `CITATION.cff` and include the versioned archive filename and checksum when referring to the complete data release.

## Licenses

Source code is released under the MIT License. Data, figures, and documentation are released under CC BY 4.0; see `LICENSE-DATA.md`.
