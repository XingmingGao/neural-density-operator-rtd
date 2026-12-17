# Neumann Schrödinger-Poisson benchmark (v3)

Use [the Neumann reproduction guide](REPRODUCIBILITY.md) and [exp16_neumann](experiments/jcp_revision/exp16_neumann/) for this version. MATLAB evaluates transport, Poisson corrections, flux currents and statistics; Python handles neural networks. The five figures can be redrawn from compact CSV files. Raw Neumann trajectories and checkpoints have not been released. The v1.3.0 archive and all earlier instructions below refer to a different benchmark.

See the [model labels and archived run IDs](REPRODUCIBILITY.md#fno-names-and-run-ids) for the output and loss comparisons in Table 5.

## Historical v2 overview

### Neural density surrogates for the self-consistent Schrodinger--Poisson system

This branch contains the numerical programs and compact evidence for the revised
JCP manuscript. Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the
figure and table map, commands, software environment and external inputs. The
manuscript, trained weights, raw trajectories and rendered figures are not
distributed in this branch.

The original code and data license notices are retained in [LICENSE](LICENSE)
and [LICENSE-DATA.md](LICENSE-DATA.md).
