# External artifacts: access and restore

The [file inventory](external_artifact_inventory.csv) identifies the exact bytes behind the final runs. The [multi-seed selector table](multiseed_checkpoint_access.csv) identifies which weights were actually evaluated. Neither CSV contains payloads. The original FNO and MLP are recoverable from v1.3.0; the training tensor, original DeepONet and U-Net, and the newly trained revision weights have no verified public byte match in the sources checked.

## Restore a run

1. Start in a **clean checkout**, not over an old experiment. Run `python -B tools/prepare_layout.py`, then `python -B tools/prepare_layout.py --check`. This restores the repository-supplied code and small data, including the legacy MATLAB mappings. It does **not** install the external inventory.
2. Select the rows for the experiment below and its shared inputs. Obtain the exact `source_member` from the indicated public source, or request the item from the authors by `restore_path`, byte count and SHA-256. An empty member is not a download link. Do not extract a historical archive over the checkout. Use a separate local staging directory and keep binary files out of Git.
3. Place the bytes under the **repo-relative** `restore_path` (the `external/` staging name). Verify **both** `size_bytes` and SHA-256 before copying or loading anything. With PowerShell, use `(Get-Item -LiteralPath $path).Length` and `(Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()`. For an `identical_to` row, verified bytes from that other staging name suffice. This means byte identity, not merely equal epochs or equal predictions.
4. Copy the verified file to the row's **literal** `runtime_path` and, when nonempty, also to `additional_runtime_path`; create missing parent directories. Skip existing byte-identical targets; stop on any different existing file. Verify the copies before invoking the experiment driver. These runtime names are relative to the checkout, not to the CSV. For example, the FNO staging name `external/study/data/models/FNO/overall_best_n_operator_full.pt` maps to **both** `work/fupeng_full_local_20261209/study/data/models/FNO/overall_best_n_operator_full.pt` and `NEW/summit/data/models/FNO/overall_best_n_operator_full.pt`. Revision checkpoints under `external/experiments/jcp_revision/` map to the same suffix under `experiments/jcp_revision/`.

For a new run use a fresh output directory. Historical endpoint files and resume states are for replay, comparison or training continuation, not necessarily inputs to a fresh solve. A newly generated cache or retraining is a new artifact unless its bytes match. Treat pickle and checkpoint files as trusted-input formats only. The original probe record and recipe summaries may contain workstation metadata: obtain them privately for exact-hash checks; do not commit them, post them, or replace them with edited JSON.

## Access evidence

| CSV source | Lookup and verification |
|---|---|
| `v1.3.0` | [Original inventory and checksums](https://github.com/XingmingGao/neural-density-operator-rtd/tree/b5b61755b71f6b5c44651129f64a255969474abd/data_archive); [documented Quark share](https://pan.quark.cn/s/5e85e2ff6e7a). ZIP: `neural-density-operator-rtd-data-v1.3.0.zip`, 759,047,709 bytes, SHA-256 `fc99a3824273ba59a6732978f030b8d314d3cd57c616c5edf0f40362634005fb`. All 6,612 inventory entries agreed with the per-file checksum list. Membership was checked by size and digest, not filename. The Quark download itself was not retested. |
| `extensions-v1` | [GitHub release](https://github.com/XingmingGao/neural-density-operator-rtd/releases/tag/jcp-extensions-results-v1), asset `jcp_extensions_results_v1.zip`, 363,425,400 bytes, SHA-256 `cda5df21c428da83faa4e0ddd9e920156c07008f25fa20e3f154ab730716c47f`. Local archive matched the published asset digest; checked all 88 files (101 ZIP entries including directories). |
| `study-branch` | [Public initial-guess study](https://github.com/XingmingGao/neural-density-operator-rtd/tree/study/fno-initial-guess-20261209/study_release). Verified GitHub tree `6e811a96ed4c1ea43e395b0d25d4e27fc7fd8def`: 120 public NPY/PKL paths checked against their blob IDs. Use `source_member` from repository root and verify the CSV SHA-256. |
| `author-deposit-required` | No byte-identical member established in the checked external sources. A separate author deposit or controlled transfer is needed for exact replay unless the reader already has a verified copy. No new deposit, URL, or unrestricted redistribution is implied. |

**Same name is not the same run.** The public extensions ZIP contains a different `results/dagger/fno_r1_data.pkl` and different seed-1/2 baseline weights from the versions pinned by the final runs. Of 61 inventoried extensions paths with same-name ZIP members, only the historical best-validation companion matches its namesake. Two final reference files (conventional and theory) instead match the public study branch. Do not substitute the historical ZIP's FNO/MLP benchmark pickles, seed checkpoints, or aggregate pool.

## Experiment lookup

| Run | Shared inputs and experiment-specific rows |
|---|---|
| Original comparisons and training data | `original-model` contains all four original weights. `training-tensor` is the packed split; `dataset-manifest` is descriptive, not a tensor. The two source runs in `training-history` resolve to 1,139 distinct MAT trajectories (797/171/171 cases; 9,565/1,896/2,075 retained train/validation/test states). Neither these source trajectories nor the tensor is established by v1.3.0. Legacy benchmark MAT records and same-state probe data are separate groups. |
| Exp1: 0.13 V and intervention | Restore the EF-index-1 TMM **and** FNO records from `base/aitken_matrix_20261209`. `run01/full/b13_adaptive_aa3.npz` supplies the hash-pinned input to `u50_run02`; keep the branch trajectories distinct from the quadrature/spectrum probes. |
| Exp2: single-seed ablation | Original FNO, training tensor, conventional benchmark and matrix records. Use corrected squared-B training and `seed50_sqB_02` evaluation, not a pilot B. `exp2-reference-index` names both the precursor and final Jacobian indexes; 143 entries per index were checked. The reference-site Jacobians, endpoint diagnostics and old local-stability probes are not interchangeable. |
| Exp2: multi-seed | Use the selector CSV, not a directory glob. All 20 registry rows matched the evaluator catalog: 18 ready, 2 unavailable. Seed-50 original baseline and original C have no archived physical-validation selection. Seed-50 C primary uses the preceding ablation's checkpoint; the new `C_s50/` files belong to **C_REPLAY**. Baseline seeds 1/2 use the runtime's archived weights. Both selectors for the newly trained C and A+C arms are listed, even when the evaluator reused a measurement (`evaluated_as`). Resume/pilot optimizer states are not inference weights. |
| Exp3: hybrid comparison | Original FNO, TMM matrix records, conventional/theory references and the layout-supplied ranking cases. `exp3_hybrid_pareto` has the 144 full start/switch/end-state bundles. `base/hybrid_search_20261209` holds the separate historical probe arrays. |
| Exp4: matched DAgger | Original FNO, packed split, conventional reference and **exact** `external/extensions/results/dagger/fno_r1_data.pkl` (13,884,228 bytes). The 6,290-state pool supplies the 1,093 last-window subset. The four arms use 11,250 updates; `last.pt` is primary, `best.pt` is sensitivity. All eight match both training completion and evaluation weight records. Per-state aggregate score CSVs and the reference-density cache are not training labels. |
| Exp5: OOD | Original FNO, all four TMM/FNO matrix record pairs, original hash-pinned probe JSON, and `run02` point records/derivative columns. Only the four TMM anchor pickles have verified public study members; do not assume the FNO anchors are in the same release. |
| Exp6: cosine | Use the formal run only: MLP seed 49, FNO seed 50, two selected checkpoints and formal scan records. Both checkpoint digests match `selection.json`. Restore both copies of each original weight and the exact conventional/MLP/FNO benchmark pickles. Histories supplied by the public layout do **not** replace the two original recipe summaries below. |

**Exp6 metadata required by the original driver:** the two `exp6-original-metadata` rows map to `NEW/summit/data/models/{MLP,FNO}/summary.json`. MLP: 35,426,843 bytes, SHA-256 `6aab01a8c7bf1cb8407b015ae514af8d688a67e5761e2fb9facf838334135d41`. FNO: 2,758 bytes, SHA-256 `4a0064bc72d47d77ca22c4b143a6bc30da5717edcbe968610b531382b611c2f0`. Both were verified against `design.py` and static provenance. A sanitized recipe or a v1.3.0 `overall_best_summary.json` does not pass that original check.

## Audit counts

| Count basis | Result |
|---|---:|
| Staging names / distinct SHA-256 values / duplicate names beyond the first | 20,323 / 20,252 / 71 |
| Bytes summed over staging names / counted once per digest | 2,229,300,365 / 2,159,134,572 |
| v1.3.0 / study branch / extensions release / author-deposit-required rows | 5,596 / 120 / 1 / 14,606 |
| Same categories counted by distinct digest | 5,592 / 60 / 1 / 14,599 |
| Per-file decimal size: below 50 MB / 50 to below 100 MB / at least 100 MB | 20,321 / 2 / 0 |
| Sub-50 MB model/checkpoint paths excluded by type | 77, including 17 optimizer/resume states; excludes the training tensor |

The two files above 50 MB are `density_dataset_Nd.pt` (67,421,401 bytes) and the runtime's `unet_dx2.pkl` (55,670,936 bytes). The public ZIP sizes are transport sizes, not additional inventory payloads.

Local files were hashed without deserializing the checkpoints. Checks covered 16 run/provenance documents, their 37 distinct path-and-digest binary links, the multi-seed registry and evaluator catalog, corrected B attestation, DAgger selectors, cosine selections, both Jacobian indexes, the dataset case manifest, and the same-state probe manifests (43 formal binary entries; source hashes checked for all 100 selections). Formal revision artifacts are distinguished from inherited baselines; smoke outputs, abandoned OOD run01, paper files, source code and machine logs are not payloads in this inventory. The 138 repository-supplied layout target names were unique and disjoint from the external runtime destinations at verification. No model training, solver run, binary restore, or upload was performed for this audit.
