"""Frozen design, point records and pure analysis. No solver imports."""
import csv
import hashlib
import json
import math
import os
import pickle
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "work/fupeng_full_local_20261209"
SUMMIT = ROOT / "NEW/summit"
MATRIX = SUMMIT / "experiments/aitken_matrix_20261209"
ENGINE = SUMMIT / "releases/fno_initial_guess_20261209/study_release/programs/aitken_matrix/run_matrix.py"
OUT = HERE / "run02"
METHODS = ("TMM", "FNO")
EFS = (.023953, .067097, .098348, .123456, .009, .275)
EV = 1.60218
SCALE = 1.e10 * EV * (.067 * 9.10938) * (1.380650524e-4 * 300) / (2 * math.pi**2 * 1.05467**3)
TOL, CAP, TOTAL = 1.e-6, 2001, 1800
SMOKE = ((0, 36), (4, 0), (5, 0))


def zero_current_band(arc):
    scale = max(abs(r["J"]) for (_, i, m), r in arc.items()
                if i > 0 and m == "TMM" and r["ok"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid historical conventional current scale")
    return dict(scale_source="max abs J_raw, converged archived TMM at positive bias",
                scale_raw=float(scale),eps_multiple=8,atol_raw=float(8*np.finfo(float).eps*scale))


def equilibrium_current_ok(raw, atol):
    return raw is not None and np.isfinite(raw) and abs(raw) <= atol


def indices(c):
    return range(36, 46) if c < 4 else range(36)


def grid():
    # Round robin: preserve each branch's order without starving later curves.
    return [(c, i) for k in range(36) for c in range(6) for i in list(indices(c))[k:k+1]]


def stratum(c, i):
    if c >= 4:
        return ("Ef_low", "Ef_high")[c-4]
    return "archive" if i < 36 else ("bias_in_training" if i <= 40 else "bias_strict")


def readj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def writej(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(t, p)


def table(p, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    t = p.with_suffix(".tmp")
    with t.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(t, p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive_path(c, method):
    return MATRIX / f"aa_aitken_{method}_s0_ef{c}.pkl"


def archives():
    out = {}
    for c in range(4):
        for m in METHODS:
            # Trusted, local, hash-bound protocol inputs only.
            rows = pickle.loads(archive_path(c, m).read_bytes())
            if len(rows) != 36:
                raise ValueError("archive length")
            for i, r in enumerate(rows):
                if not (r["idx"] == i and r["ef"] == EFS[c] and r["ub"] == i/100
                        and r["method"] == m and r["group"] == "aa_aitken" and r["seed"] == 0):
                    raise ValueError(f"archive identity: {c}/{m}/{i}")
                if r["ok"] and not (r["u"].shape == (136,) and np.isfinite(r["u"]).all()
                                     and np.isfinite(r["J"]) and r["res"] < TOL
                                     and np.allclose(r["u"][[0,-1]], [0, -i/100*EV], atol=1e-12, rtol=0)):
                    raise ValueError(f"invalid archived endpoint: {c}/{m}/{i}")
                out[c, i, m] = r
            if not rows[-1]["ok"]:
                raise ValueError(f"missing converged anchor: {c}/{m}")
    return out


def protocol():
    q = readj(HERE.parent / "probe.json")
    prior = readj(MATRIX / "protocol.json")
    files = [ENGINE, MATRIX/"protocol.json", HERE.parent/"probe.json",
             SUMMIT/"programs/analyze_strategy_results_summit.py",
             RUN/"study/programs/operator_training_common.py",
             RUN/"study/programs/offline_training_sources/FNO/train_fno_n_operator.py"]
    files += [ROOT/q["artifacts"][k]["path"] for k in ("solver", "predictors", "FNO")]
    files += [archive_path(c,m) for c in range(4) for m in METHODS]
    files += [HERE/name for name in ("design.py", "run.py", "worker.py", "report.py")]
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in files}
    for k in ("solver","predictors","FNO","archived_start"):
        art=q["artifacts"][k]
        if hashes.get(art["path"]) != art["sha256"]:
            raise ValueError(f"mismatch vs probe: {k}")
    for p in files:
        expected = prior["inputs"].get(p.name)
        if expected and hashes[p.relative_to(ROOT).as_posix()] != expected:
            raise ValueError(f"mismatch vs paper: {p}")
    if (not np.allclose(np.array([min(q["fermi_levels_internal"]), max(q["fermi_levels_internal"])])
                        * [.9, 1.1], EFS[-2:])
            or max(map(float, q["train_bias_counts"])) != .4):
        raise ValueError("probe training envelope mismatch")
    import importlib.metadata as md
    import sys
    return dict(schema=2, hashes=hashes, zero_bias_gate=zero_current_band(archives()), ef_internal=EFS, ef_eV=[v/EV for v in EFS],
                python=sys.version, packages={k:md.version(k) for k in ("numpy","torch","matplotlib","threadpoolctl")},
                grid=grid(), smoke=SMOKE, tol=TOL, cap=CAP, seconds=TOTAL, T_K=300, threads=1,
                current_A_cm2_per_raw=SCALE, jac_h=1e-5, target_per_curve=5, algorithm="aa_aitken")


def path(c, i, m):
    return OUT/"points"/f"ef{c}_{i:02d}_{m}.npz"


def save(p, meta, **arrays):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez(f, meta=json.dumps(meta, allow_nan=False), **arrays)
    os.replace(t, p)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return json.loads(z["meta"].item()), {k:z[k] for k in z.files if k != "meta"}


def ratio(a, b):
    return float(a/b) if np.isfinite([a,b]).all() and b != 0 else None


def paired(a, b, i):
    t, x = a
    f, y = b
    if not (t["status"] == f["status"] == "converged"):
        return {}
    n, h = x["n"], y["n"]
    return dict(u_rel=ratio(np.linalg.norm(y["u"]-x["u"]),np.linalg.norm(x["u"])),
                n_rel=ratio(np.linalg.norm(h-n), np.linalg.norm(n)),
                e_Q=ratio(abs(h.sum()-n.sum()),abs(n.sum())),
                e_J_c=ratio(abs(f["J_raw"]-t["J_raw"]),abs(t["J_raw"])) if i else None)


def landmarks(current):
    """Window = entire forward scan, not the new bias segment or paired mask."""
    y = np.asarray(current, dtype=float)
    ok = np.flatnonzero(np.isfinite(y) & (np.arange(len(y)) > 0))
    if not len(ok):
        return dict(peak=None, valley=None, status="no_positive_bias_data", pvcr=None)
    p = int(ok[np.argmax(y[ok])])
    tail = ok[ok > p]
    v = int(tail[np.argmin(y[tail])]) if len(tail) else None
    # The window minimum is recorded even when a physical valley is unresolved.
    bad = np.flatnonzero(~np.isfinite(y[1:])) + 1
    if len(bad) > 1 or len(y)-1 in bad or any(abs(j-p)<=1 or (v is not None and abs(j-v)<=1) for j in bad):
        status = "incomplete_reference_window"
    elif p == 1 or p == len(y)-1 or v is None:
        status = "peak_at_window_edge"
    elif v == len(y)-1:
        status = "valley_at_window_edge"
    elif y[v] <= 0 or y[v] >= y[p]:
        status = "valley_unresolved"
    else:
        status = "isolated_gap" if len(bad) else "ok"
    return dict(peak=p,valley=v,status=status,pvcr=ratio(y[p],y[v]) if v is not None and y[v]>0 else None)


def select(c, current):
    """Freeze by reference only. Missing FNO never triggers replacement."""
    ix = list(indices(c))
    lm = landmarks(current)
    p, v = lm["peak"], lm["valley"]
    targets = {}
    def add(i, role):
        if i in ix:
            targets.setdefault(i, []).append(role)
    if p is not None:
        before = [i for i in ix if 0 < i < p and np.isfinite(current[i])]
        if before:
            add(before[len(before)//2], "pre_peak")
        add(p,"observed_peak")
        if v is not None:
            add(v,"observed_post_peak_min")
    add(ix[-1],"far_endpoint")
    if c < 4:
        add(ix[0],"extension_start")
    for i in ([40, 41] if c < 4 else [ix[0]]) + list(ix):
        if len(targets) >= 5:
            break
        if i not in targets and (i in (40,41) or i == 0):
            add(i, "design_boundary")
    while len(targets) < 5:
        i = max((j for j in ix if j not in targets), key=lambda j:min(abs(j-k) for k in targets))
        add(i,"bias_coverage")
    return targets
