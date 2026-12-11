# Frozen JCP revision experiments

Start at the repository root. These are published results and historical numerical
drivers, not model weights or a checkpoint-resume image. No installation, plotting,
GPU, archive, or network is needed to check the headline tables:

```sh
python -I -S -B verification/check_results.py
```

Expected: exit 0 and a single `PASS: paired seed metrics, amortization, ...` line.
The check reads only release files, checks their SHA-256 values against
`verification/jcp_revision.sha256`, and recomputes published rounding, cohort
counts and selected case-to-summary aggregates. It checks the 8/34 break-even
counts using the recorded historical cost inputs, not a new training time.
It is not an independent physical solve. Do not use optimized Python (`-O`).
Keep the original bytes (including newlines) when copying or checking out
experiment sources, frozen records, and the two verification input files.

## What is included

All directories below are under `experiments/jcp_revision/`. Each contains its
active numerical driver and local helper modules; the frozen results are:

| Directory | Formal evidence retained | Scope of the comparison |
|---|---|---|
| `exp1_013v_diag` | `run01/full/` summary, boundary and grid-refinement measurements; `u50_run02/` mesh, protocol and arm summary | Six fixed-grid runs stopped on their own criterion; none passed the independent adaptive certificate. The U50 intervention also yielded no certified arm. |
| `exp2_fno_ablation` | Merged ablation table and baseline replay; training split/selection and squared-B publication records; `evaluation/runs/seed50_sqB_02/` site, endpoint, offline and aggregate tables | A/B/C vs released FNO, seed 50 only. B uses squared signed relative charge during training; reported charge error is absolute. |
| `exp2_multiseed_final` | Training protocol, registry, selector decisions and replay verdict; `evaluation/run01/` catalog, scanned points, seed metrics, TMM attempts/totals, final tables and report | Primary validation-loss selector, seeds 50/1/2. 143 common endpoints and 139 currents. Keep unavailable historical physical selectors and separate C replay identity. |
| `exp3_hybrid_pareto` | `run01/full/` cases, tables 3A/3B, I-V summaries and full gate | 3A compares costs on matched success sets; 3B reports fixed-budget accuracy and independent certificates (0/0/7/126 for K=0/1/2/3). |
| `exp4_dagger_matched` | `run01/` protocol, arm completion records, exposure/pool/batch composition, state and endpoint measurements, ablation table | Four 11,250-update arms and a pretrained reference. The near arm samples 1,093 existing last-window states, not new labels. |
| `exp5_ood_extrap` | `run02/` protocol, ledger, attempt/point, curve, stratum and theorem-site tables | 108 paired points of 112 planned; 29 valid vector-gap sites. In-range segments of the OOD I-V figure additionally require the eight external AA archives, not interpolated points. |
| `exp6_cosine_final` | Frozen static protocol, formal run manifest/status; `runs/20261210T201339_583663Z/formal/` measured learning curves, offline/closed-loop tables, summaries and paired ranks | Joint length/schedule change. Original MLP/FNO seeds 49/50. The four-arm intersection is 107 potential, 104 current points, distinct from Exp2. |
| [exp7_bistability_refined](experiments/jcp_revision/exp7_bistability_refined/README.md) | Formal 642 scalar records, scan protocol/completion, crossing and bracket tables, public redraw, original scan/analysis, independent forward peak audit | Lowest contact energy, 1 mV refined traversal, TMM/FNO/C midpoint widths 14/4/2 mV. The separate 24-curve forward audit is not evidence about the reverse branch. |

The plot-ready revision inputs include tables 3A/3B, the OOD point/curve/theorem
tables and protocol, and the 6,500 actual learning-curve rows. Older core/legacy
figures, manuscript/build files, generated figures, model/checkpoint tensors,
per-point binary states, caches, smoke outputs and superseded run trees are outside
this package. Historical reports may refer to artifacts outside this selection.

## Exp7 without external files

From the repository root, check the Exp7 source/data digests and recompute all
six switching brackets and 18 level checks. The second command checks the
three-seed forward peak/valley results using the release's Exp2 CSVs and
Table 6 reference. Neither check loads a model or a state archive.

```sh
python -I -S -B experiments/jcp_revision/exp7_bistability_refined/public_replay.py check
python -I -S -B experiments/jcp_revision/exp7_bistability_refined/peak_audit/audit_peaks.py --check
python -B experiments/jcp_revision/exp7_bistability_refined/public_replay.py render --out build/fig8-only
```

The redraw uses the same [Fig. 8 drawing routine](experiments/jcp_revision/exp7_bistability_refined/analyze_scan.py)
as the central renderer. See the [Exp7 guide](experiments/jcp_revision/exp7_bistability_refined/README.md)
for the independent raw-state checks, external inputs and original smoke/full
entry points. Exp7 is not a profile of `check_experiment_inputs.py`.

## External inputs

In a **disposable replay checkout** of the assembled release, run
`python tools/prepare_layout.py` first. This is the parent release's entry point
for core sources, not a downloader of private inputs. Use the external inventory
and a trusted copy of the original archive; supply matching bytes at the printed
repo-relative destinations. Example:

```sh
python -I -S -B verification/check_experiment_inputs.py exp6-go --list
python -I -S -B verification/check_experiment_inputs.py exp6-go
```

`--list` prints expected SHA-256 and path without reading an archive; the second
command reports missing/mismatched inputs and exits nonzero. Profiles:
`exp1`, `u50`, `ablation-train`, `ablation-eval`, `multiseed-train`,
`multiseed-eval`, `exp3`, `exp4`, `exp5`, `exp6`, `exp6-go`.
Use the verifier in the **unchanged release** with `--root <replay-root>` when
running in a separate copy. It checks fixed inputs, not intermediate states or
dynamic runtime gates. The native smoke, split, checkpoint, publication, and
archive checks still apply. Never unpickle files or call legacy Torch loaders
on an untrusted source. A digest in a user-supplied archive is not proof of trust.

- `work/fupeng_full_local_20261209/`: use the exact study programs, published
  models, density dataset, solver/predictors and benchmark results expected by
  the drivers. Exp4 additionally needs `extensions/results/dagger/fno_r1_data.pkl`;
  baseline multi-seed registration uses `extensions/results/seeds_hpc/fno_seed{1,2}/`.
- `NEW/summit/`: legacy programs must exist in both expected layouts
  (`programs/` and the release's `study_release/programs/`), with the **pinned
  contents**. Supply matrix protocol/branches under `experiments/aitken_matrix_20261209/`;
  Exp3 also needs `experiments/hybrid_search_20261209/{confirm_full/protocol.json,full_rank1/cases.csv}`.
  Exp6 needs release Table 1 cases/evaluator, model histories, original summaries
  and both copies of the published weights. The complete Exp6 pin list is in
  `static_provenance.json`.
- Supply the original private `experiments/jcp_revision/probe.json` for the
  profiles requiring it. A sanitized reserialization is **not** the pinned
  input. The same rule applies to private metrics/protocol files, original
  model summaries, predecessor evaluator state, and the original stage-2 log.
  Do not publish them, rewrite a digest, or regenerate static provenance.
- Historical numeric environment: Windows, Python 3.10.9, Torch 2.5.1+cu124,
  NumPy 2.1.2; SciPy, threadpoolctl, psutil, Matplotlib and Pillow as required by
  each driver. The seed-50 training audit specifically checks CUDA 12.4 and
  the RTX 4070. The legacy training locks use Windows `msvcrt`. Timed CPU
  scans require a quiet single-thread window; timings on other machines are
  not bitwise reproduction targets. Portability here means relocatable paths,
  not removing a hardware or software identity check.

## Physical entry points (not run by the table check)

The examples below are PowerShell, from the prepared replay root. Set
`$release` to the unchanged package root when prompted. Run only the applicable
block after restoring its inputs. Keep the frozen delivery elsewhere: some
drivers have hard-coded run directories and generate figures as part of a full
physical job. Do **not** point a resume or training command at the published
tables. Never seed a new run with a completion flag or another run's smoke gate.

```powershell
$release = (Resolve-Path -LiteralPath (Read-Host 'Unchanged release root')).Path
$j = 'experiments/jcp_revision'
$a = "$j/exp2_fno_ablation"
$m = "$j/exp2_multiseed_final"
function Fixed($profile) {
    python -I -S -B "$release/verification/check_experiment_inputs.py" $profile --root .
    if ($LASTEXITCODE -ne 0) { throw "Restore original inputs for $profile before continuing" }
}
function JobPy {
    python -B -u -X utf8 @args
    if ($LASTEXITCODE -ne 0) { throw 'Driver did not complete; inspect its output' }
}
```

**Exp1:** `diagnose.py` requires a nonexistent output directory. U50 specifically
reads `run01/full/b13_adaptive_aa3.npz` and `run01/protocol.json` (not the new
directory). Supply the trusted archived NPZ with its recorded source hash,
or reproduce that exact input first. Do not substitute a different trajectory.

```powershell
Fixed exp1
JobPy "$j/exp1_013v_diag/diagnose.py" "$j/exp1_013v_diag/replay01"
JobPy "$j/exp1_013v_diag/finish.py" "$j/exp1_013v_diag/replay01"
Fixed u50
JobPy "$j/exp1_013v_diag/u50_trapezoid.py" --out "$j/exp1_013v_diag/replay_u50"
```

**Exp2 ablation, evaluation from published weights:** restore the A/B/C native
and deployed weights, the original preparation's `seed50_01/reference_index.json`
**and its 143 indexed NPZ files**. The evaluator checks each imported matrix,
identity, order and finite-difference columns. Use a fresh run ID:

```powershell
Fixed ablation-eval
JobPy "$a/evaluation/run.py" all --run-id replay_sqB --jac-index "$a/evaluation/runs/seed50_01/reference_index.json" --go --quiet-confirmed
JobPy "$a/summarize.py" "$a/evaluation/runs/replay_sqB" --out "$a/replay_tables"
```

For a dependent multi-seed replay, run this ablation evaluation under its
canonical ID `seed50_sqB_02` **in an empty destination** instead; the next
driver looks up that directory, not `replay_sqB`. For regeneration of reference
matrices rather than replay of the original cache, `run.py prepare --run-id
replay_ref --go` additionally needs the trusted historical
`extensions/results/jacobian_check.pkl`. Use its new index in a separate run;
do not label the new index as the original artifact.

**Exp2 ablation, retraining alternative:** start with *absent*
`training/run_seed50` and `training/run_seed50_B_squared_v2` in a separate
replay checkout. Before the v1 trainer starts, install the original guard as a
regular file named `B`, not a directory. The expected v1 boundary is a
`FileExistsError` after A/C publication; any other failure is a stop.

```powershell
Fixed ablation-train
if ((Test-Path "$a/training/run_seed50") -or (Test-Path "$a/training/run_seed50_B_squared_v2")) { throw 'Need clean training destinations' }
New-Item -ItemType Directory "$a/training/run_seed50" | Out-Null
Copy-Item -LiteralPath "$release/$a/training/run_seed50_B_squared_v2/legacy_B_guard.txt" -Destination "$a/training/run_seed50/B"
python -B -u -X utf8 "$a/training/train.py" execute --go-after-u50
# Inspect the expected guarded exit and the A/C interface records before proceeding.
JobPy "$a/training/b_squared.py" prepare
JobPy "$a/training/b_squared.py" execute
```

Use only the squared-B publication; v1 alone is not a canonical B run.
Retraining need not recreate byte-identical serialized weights; keep new lineage
separate. A frozen-weight gate failing after retraining is not a reason to re-sign.

**Exp2 multi-seed:** for historical evaluation restore all ready registry
weights and selected histories, and the completed seed-50 ablation evaluation
at `$a/evaluation/runs/seed50_sqB_02`. In particular the prior protocol
and `{baseline,C}/{model.json,offline.json,full/...}` endpoint/diagnostic
records are upstream **inputs** to the evaluator. Supply them privately or
generate them via the preceding ablation run. Frozen summary CSVs cannot stand
in for these records. Leave training completion/registry intact but start
with **absent** `$m/evaluation/run01` in the replay copy.

```powershell
Fixed multiseed-eval
JobPy "$m/evaluation/evaluate.py" check
JobPy "$m/evaluation/evaluate.py" run
```

To regenerate the multi-seed training publications instead, start with empty
training output/registry destinations. Restore the **original** C seed-50
history and best weight, the selected pilot's epoch-50 optimizer/RNG checkpoint,
completion and history, the supplemental seed histories, summaries and checkpoints,
the original FNO history, and the registration evidence at
`work/term_review_20261210/support/s1_legacy_en.tex` (external, not published).
The selected file hashes are in `training/archive_inventory.json`, the registry
and `training/run01/protocol.json`. Do not turn an unavailable entry into a
different selector's checkpoint.

```powershell
Fixed multiseed-train
JobPy "$m/training/run_phase3.py"
JobPy "$m/training/register_archives.py"
JobPy "$m/training/finalize.py"
```

**Exp3 and Exp4:** use new output names. Exp3 verifies that the fresh physical
smoke gate and case hash match the same batch before full. Exp4 requires the
multi-seed report first and the archived DAgger pool; no labels are regenerated.

```powershell
Fixed exp3
JobPy "$j/exp3_hybrid_pareto/run.py" preflight
JobPy "$j/exp3_hybrid_pareto/run.py" smoke --batch replay01
JobPy "$j/exp3_hybrid_pareto/run.py" full --batch replay01
Fixed exp4
JobPy "$j/exp4_dagger_matched/run_stage.py" --out "$j/exp4_dagger_matched/replay01" --after-multiseed-report
```

**Exp5:** in the replay copy start with absent `run02` and no previous
`run01`. Install **only** the immutable, settled predecessor budget.
The 7.093 s carry is part of the 1,800 s cumulative budget; do not reset it,
reuse the final ledger, or copy a smoke pass. Then run the gated pipeline:

```powershell
$o = "$j/exp5_ood_extrap"
if ((Test-Path "$o/run01") -or (Test-Path "$o/run02")) { throw 'Need clean OOD destinations' }
New-Item -ItemType Directory "$o/run01" | Out-Null
Copy-Item -LiteralPath "$release/verification/inputs/exp5_predecessor_budget.json" -Destination "$o/run01/budget.json"
Fixed exp5
JobPy "$o/run.py" check
JobPy "$o/run.py" all
```

**Exp6:** default invocation verifies provenance without training. Keep original
`static_provenance.json` and the exact seed-50 split audit. The formal historical
GO also recorded the original Exp2 multi-seed report and Exp4 `run01/report.log`;
the latter contains private path metadata and must be restored externally for
that manifest identity. A new genuine completion report is a **new** invocation
record, not the old log. Do not use `--freeze-static` to repair missing inputs.

```powershell
Fixed exp6
JobPy "$j/exp6_cosine_final/run.py"
Fixed exp6-go
JobPy "$j/exp6_cosine_final/run.py" --go-after-stages-1-and-2-reported --stage1-report "$m/evaluation/run01/report.md" --stage2-report "$j/exp4_dagger_matched/run01/report.log"
```

Do not merge the fixed-data verification result with a training or solver result.
A missing archive, fingerprint mismatch, physical review-required gate, runtime
error and measured nonconvergence are different outcomes.
