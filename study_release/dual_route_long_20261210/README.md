# Measured solve times for two uses of FNO

Use `route_comparison.pdf` for typesetting or `route_comparison.png` for a 320-dpi raster. They are the same two-panel figure. A separate QA bitmap is not distributed; the render command below recreates it.

## Suggested caption

**Measured self-consistent solve time for density replacement and for initialization.** Bars sum per-condition wall times; each panel compares against its own timed TMM continuation with Anderson(3) acceleration and Aitken-type relaxation. (a) Replacing the TMM density by FNO reduces the time from 53.37 to 4.49 s on 143 jointly converged conditions (11.9-fold). The surrogate uses its own stopping test. (b) Using FNO to rank initial potentials while retaining the conventional updates and stopping test reduces the time from 53.62 to 35.09 s on the same conditions (1.53-fold). The lower rows charge all 144 attempts. At a Fermi level of 0.04188 eV and a bias of 0.13 V, pure FNO met its own test, but neither conventional continuation nor the initialized TMM solve met the conventional test within 2001 density calls. The inclusive ratios (47.8 and 1.09) compare elapsed time, not time to equal accuracy. Final current integration is excluded.

**中文图注：** 两种 FNO 用法的自洽求解实测耗时。各条形表示逐工况计时之和，各面板均以本次实验独立计时的 TMM 延拓求解为基线，采用 Anderson(3) 加速与 Aitken 型松弛。(a) 用 FNO 替换 TMM 密度计算，在双方均满足各自停止准则的 143 个工况上，耗时由 53.37 s 降至 4.49 s（11.9 倍）。(b) 仅用 FNO 为候选初始势排序，保留常规更新和停止准则，耗时由 53.62 s 降至 35.09 s（1.53 倍）。下排计入全部 144 次尝试。在费米能级为 0.04188 eV、偏压为 0.13 V 的工况下，纯 FNO 达到其自身的停止准则，而以延拓或排序初值启动的 TMM 求解均在 2001 次密度调用内未达到常规停止准则。全扫描耗时比（47.8 和 1.09）不代表达到相同精度的加速比。计时不含最终电流积分。

## Selections and denominators

All timings are ratios of sums, never averages of per-case ratios. No values are pooled across runs. The table below reports seconds as **baseline / route**.

| Batch and role | 143 joint successes | Extra condition | All 144 attempts |
|---|---:|---:|---:|
| Matrix, AA+Aitken: TMM / pure FNO (a) | 53.370685 / 4.488603 | 162.848966 / 0.030645 | 216.219651 / 4.519248 |
| Confirmation: TMM / ranked start (b) | 53.621886 / 35.085122 | 164.491867 / 165.233269 | 218.113753 / 200.318391 |
| Independent timing, same ranked method; not plotted | 54.630242 / 35.363434 | 164.238868 / 164.209401 | 218.869109 / 199.572836 |

- (a): in `aitken_matrix_20261209/per_case.csv`, select exactly `group=aa_aitken` and methods `TMM,FNO`: 288 of 2304 rows (16 combinations x 144). A full sweep is **not** the matrix group named `full` (undamped). Recompute the common set from the convergence of all 16 combinations and the fixed reference; check it against the stored flags and pairwise convergence. Read all 288 original records from eight matching pickles (two methods x four levels x 36 biases) and check timing, status, condition, calls, residual, updates and current.
- (b): in `hybrid_search_20261209/confirm_full/cases.csv`, select rep 0, `baseline,rank_fno`: 288 of 432 rows. Exclude `refined`. Independently select the same two methods from `full_rank1/cases.csv`: 288 of 432 rows, excluding `poly`. This distinct complete scan confirms 1.545x on 143 and 1.097x on all 144; it is not the source of the plotted 1.53x. Neither batch name denotes a success filter. Derive each batch's common set from its own two success flags and the inclusive set from every attempted condition.
- The three runs cover all four Fermi levels and all 36 forward biases. Their independently derived common sets agree exactly: all except level 1, index 13 (zero-based). There are 144 pure surrogate stops, 143 conventional stops in each timed baseline, and 143 conventional stops from ranked initialization. On the missing pair no conventional endpoint is available for an accuracy comparison.
- Optional endpoint diagnostic: on the same 139 jointly successful nonzero-bias pairs, the mean of `abs(J_route-J_TMM)/abs(J_TMM)` is **0.448764%** for pure FNO and **0.0049733%** for ranked initialization. Four zero-bias cases are excluded. The baseline current of each successful rerun was checked against the identical archived AA+Aitken TMM current, and the recomputed errors against the respective source fields. This is agreement with a numerical baseline, not experimental accuracy. Current integration is outside all timers; ranking is inside the initialization timer.

## Offline reproduction

Keep the files together. With Python 3.11 and Matplotlib installed, run `python plot_routes.py` in this directory, or invoke it by path from another working directory. It reads only `route_cases.csv` and regenerates both figure formats and `route_denominators.csv`. No solver, checkpoint, network, TeX installation or original archive is required to redraw.

For an optional audit/regeneration of the source table, run `python extract_cases.py "PATH/TO/NEW/summit/experiments"` first (Python 3.11+, NumPy, trusted local archive). The extractor verifies source-byte hashes before decoding, including before loading a pickle. It checks both initialization protocols' TMM reference hashes. Do not run either script with assertions disabled. Neither script runs an experiment.

### Which inputs does a fresh checkout contain?

The figure and its denominator table can be regenerated immediately from the included case table. To audit that case table from the original measurements, supply an archive root laid out as in `input_sha256.txt`. The base commit `cf020524c3debbd46530206d7d824c366f85aa5f` already contains eight of those thirteen inputs, byte-for-byte:

| Original input under archive root | Existing location under `study_release/` | Files |
|---|---|---:|
| `aitken_matrix_20261209/aa_aitken_TMM_s0_ef{0,1,2,3}.pkl` | `experiments/aitken_matrix_20261209/` | 4 |
| `hybrid_search_20261209/{confirm_full,full_rank1}/{cases.csv,protocol.json}` | `measurements/{confirm_full,full_rank1}/` | 4 |

The other five inputs are the original matrix `per_case.csv` and four `aa_aitken_FNO_s0_ef*.pkl` files. They are not shipped in this supplement. For an exact raw audit, place all thirteen files in the stated directory layout with the stated byte hashes; a new timing run will not reproduce the archived wall times or hashes. No original data are needed for a redraw.

### Experiment drivers (already on this branch)

The measured matrix driver is `study_release/programs/aitken_matrix/run_matrix.py` (SHA-256 `de2b13b742796db48278d33c16b246cbc4c73ca346c0ad1e88ba1fff0bc08749`, identical to the measurement protocol). The recorded matrix used Python 3.10.9, NumPy 2.1.2, PyTorch 2.5.1+cu124 and one numerical-library thread. Its stopping tolerance was 1e-6, budget 2001, Anderson memory 3, and Aitken relaxation bounds [0.1, 1]. For a fresh measurement the solver, predictor and matching FNO weights are also required; see `study_release/README.md`. They are not required by either of this supplement's two scripts.

The ranked-start and confirmation drivers reside under `study_release/programs/hybrid_search/` (`run_ranked.py`, `run_search.py`, `confirm.py`). Their public versions adapt default paths to the release layout; they are not byte-identical to the original protocol's versions. The measurement CSVs themselves are unchanged. No driver or checkpoint has been duplicated here.

`route_cases.csv` contains 432 paired rows: 144 per batch, of which 288 are used in the figure and 144 in the independent check. Each row carries both elapsed times, success flags, TMM calls, signed endpoint currents when available, and the paired current error where defined. A blank current is unavailable, not zero. `route_denominators.csv` gives full-precision subset sums and counts; its ratio is deliberately blank for the single unmatched/failed condition. Times are summed loop seconds, not end-to-end device simulation times.

## Fingerprints and render check

Full SHA-256 hashes for all 13 original inputs (three CSVs, eight pickles, two protocols) are in `input_sha256.txt`, with paths relative to the supplied experiments directory. Selected output SHA-256:

```text
93ec629a60b1d91a74ffb18c5f11c4620082ccfae873f98f2d7b9290d3095432  route_cases.csv
7a45cb78b6c52333da409cd9a2100f9579bef833f767fee0489210cd13d0d68c  route_denominators.csv
af59030665db0c1a69ac99688c12aa9013c5a8b89d0614b322a4fb3a8a8de116  route_comparison.pdf
51ac9ea965a61c9307ce32c6e22683260852ee70647d8fd5667df31607dc6c84  route_comparison.png
```

Generated with Python 3.11.5, NumPy 2.0.2, Matplotlib 3.9.4, and bundled DejaVu Sans. The final one-page vector PDF was rasterized with Poppler at 160 dpi and inspected visually: labels, totals, tick units and the distinction between stopping tests are legible and unclipped. To reproduce the inspection render: `pdftoppm -f 1 -l 1 -singlefile -r 160 -png route_comparison.pdf qa_pdf_render`.
