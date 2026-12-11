"""Serial, frozen task 3 experiment. Only smoke/full subcommands load physics."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import random
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT/"work/fupeng_full_local_20261209"
SUMMIT = ROOT/"NEW/summit"
PROGRAM = SUMMIT/"programs/hybrid_search"
DATA = SUMMIT/"experiments/hybrid_search_20261209"
PROTOCOL = DATA/"confirm_full/protocol.json"
ARCH = SUMMIT/"experiments/aitken_matrix_20261209"
CODE = RUN/"extensions/rtd_py"
REF = RUN/"extensions/results/benchmark/conventional.pkl"
HIST = DATA/"full_rank1/cases.csv"
THREADS = ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")
for var in THREADS:
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
import numpy as np
from engine import A, B, ORIGINAL, TAUS, NA, certificate, fixed_family, original, project, record, slow_projector, warm
from report import report


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def frozen():
    if sha(PROTOCOL) != "67cfe4f9a0fdfe3f50bdb46fb8336d0718e23b7a6154678d560b61152e36a08e":
        raise ValueError("changed historical hash manifest")
    expected = json.loads(PROTOCOL.read_text())["inputs"]
    paths = [PROGRAM/"run_ranked.py", PROGRAM/"run_search.py", PROGRAM.parent/"aitken_matrix/run_matrix.py",
             CODE/"solver.py", CODE/"predictors.py", RUN/"study/data/models/FNO/overall_best_n_operator_full.pt",
             *[ARCH/f"aa_aitken_TMM_s0_ef{i}.pkl" for i in range(4)]]
    extra = {REF:"0f7870744c3a6af74054db559d149658d723b0e89e73225c18b5ae837fc51cbd",
             HIST:"4791f5289b69a43a234d328313a8e05beafabce3915407e610ef1311e0b78ab8",
             RUN/"study/programs/offline_training_sources/FNO/train_fno_n_operator.py":
                 "236024fa8668f1853f63c1426220f30442699dacd262dc738577667930bf5969"}
    result = {}
    for p in paths+list(extra):
        digest = sha(p)
        if digest != extra.get(p, expected.get(p.name)):
            raise ValueError(f"frozen input mismatch: {p}")
        result[p.relative_to(ROOT).as_posix()] = digest
    for p in (HERE/"run.py", HERE/"engine.py", HERE/"report.py"):
        result[p.relative_to(ROOT).as_posix()] = sha(p)
    return result


def scan(R, dev, sur, level, count, jobs):
    M = R.M
    ef = M.EFS[level]
    f0 = M.S.contact_density(dev, ef)
    nx = dev.doping(f0)
    z = np.zeros(dev.J+1)
    args = dev, sur, ef, f0, nx
    def make(i):
        return M.Case(*args, i/100)
    for neural in (False, True):
        c = make(0)
        c.direction(z, c.density(z, neural))
    points = defaultdict(list)
    for method in jobs:
        prev, mem = z.copy(), []
        for i in range(count):
            start = prev+dev.bias_increment() if i else z.copy()
            def case():
                return make(i)
            before = sur.calls
            if not np.isfinite(start).all():
                group = B if method == "fixed" else [method]
                results = [(start, None, record(m)) for m in group]
            elif method == "fixed":
                results = list(fixed_family(M, case, start))
            elif method in TAUS:
                results = [warm(M, case, start, method)]
            else:
                results = [original(R, (*args, i), start, mem, method)]
            # A batched ranking counts candidates, not just Python invocations.
            first = results[0][2]
            if sur.calls-before != first["fno_inputs"]+first["rank_replay_inputs"]:
                raise RuntimeError("unaccounted FNO inputs")
            prev = results[0][0]
            for end, switch, row in results:
                row.update(level=level, idx=i, bias_V=i/100, Ef=ef)
                points[i].append((row, start.copy(), switch, end))
        print(f"level {level}: {method} timed scan finished", flush=True)
    return points, make


def arrhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def diagnose(M, dev, make, points, refs, archived, history, out):
    for i, items in sorted(points.items()):
        ref = refs[i]
        valid = ref.get("converged", False)
        t = perf_counter()
        projector, ns = slow_projector(M.S, dev, ref) if valid else (None, -1)
        diag_time = perf_counter()-t
        arrays = {"ref":ref["u"]} if valid else {}
        for row, start, sw, end in items:
            m = row["method"]
            arrays[m+"_start"], arrays[m+"_end"] = start, end
            if sw is not None:
                arrays[m+"_switch"] = sw
            ok = row["output_ok"]
            row.update(ref_ok=bool(valid), ref_current=ref["J"] if valid else NA,
                       ref_hash=arrhash(ref["u"]) if valid else "", start_hash=arrhash(start),
                       switch_hash=arrhash(sw) if sw is not None else "", end_hash=arrhash(end),
                       slow_n=ns, slow_fraction=NA, fallback_slow_fraction=NA, projector_seconds_shared=diag_time,
                       projector_adaptive_shared=int(valid), projector_fixed_shared=(2*(dev.J-1) if valid else 0),
                       cert_tmm=0, cert_seconds=0., conventional_r=NA, algebraic_inf=NA,
                       current=NA, u_rel=NA, e_J_c=NA, e_Q_tmm=NA, archive_aa_u_rel=NA,
                       archive_counts_match=None, archive_r_match=None)
            if m in ORIGINAL:
                hist = history[row["level"],i,m]
                row["archive_counts_match"] = (row["tmm_loop"]==int(hist["tmm"]) and
                    row["fno_inputs"]==int(hist["fno_inputs"]) and row["fallback"]==(hist["fallback"]=="True")
                    and ok==(hist["ok"]=="True"))
                row["archive_r_match"] = bool(np.isclose(row["loop_r"],float(hist["residual"]),
                                                        rtol=1e-5,atol=1e-12,equal_nan=True))
            if valid and sw is not None and np.isfinite(sw).all():
                row["slow_fraction"] = project(projector,(sw-ref["u"])[1:-1])
                if row["fallback"]:
                    row["fallback_slow_fraction"] = project(projector,(start-ref["u"])[1:-1])
            if np.isfinite(end).all() and row["status"]!="no_start":
                c = make(i)
                n, rt, algebraic, sec = certificate(M,c,end)
                row.update(cert_tmm=c.tmm, cert_seconds=sec, conventional_r=rt, algebraic_inf=algebraic)
                row["strict"] = bool(ok and rt<M.TOL)
                if ok:
                    j = float(M.S.current_density(dev,end,c.vl,c.ef))
                    row["current"] = j
                    if archived[i]["ok"]:
                        a = archived[i]["u"]
                        row["archive_aa_u_rel"] = np.linalg.norm(end-a)/max(np.linalg.norm(a),1e-30)
                    if valid:
                        U = ref["u"]
                        row["u_rel"] = np.linalg.norm(end-U)/np.linalg.norm(U) if np.linalg.norm(U) else NA
                        row["e_J_c"] = abs(j/ref["J"]-1) if i and ref["J"] else NA
                        charge = np.sum(ref["n_last"])
                        row["e_Q_tmm"] = abs(n.sum()/charge-1) if charge else NA
            row["tmm_with_cert"] = row["tmm_loop"]+row["cert_tmm"]
            row["seconds_with_cert"] = row["seconds"]+row["cert_seconds"]
        pure = next(x[0] for x in items if x[0]["method"]==B[0])
        for row, *_ in items:
            row["r_ratio_to_pure"] = (row["conventional_r"]/pure["conventional_r"] if
                row["method"] in B and row["output_ok"] and pure["conventional_r"]>0 else NA)
            row["algebraic_ratio_to_pure"] = (row["algebraic_inf"]/pure["algebraic_inf"] if
                row["method"] in B and row["output_ok"] and pure["algebraic_inf"]>0 else NA)
        np.savez(out/f"e{items[0][0]['level']}_i{i:02d}.npz", **arrays)
        yield from (r for r,*_ in items)


def check(rows, mode, seconds):
    errors = []
    levels, n = (1,3) if mode=="smoke" else (4,36)
    index = {(r["level"],r["idx"],r["method"]):r for r in rows}
    if len(rows)!=levels*n*10 or len(index)!=len(rows):
        errors.append("point coverage/duplicates")
    for l in range(levels):
        for i in range(n):
            family = [index.get((l,i,m)) for m in B]
            if None in family:
                errors.append(f"{l}:{i}: missing fixed family")
            elif any(r["switch_hash"]!=family[0]["switch_hash"] or r["start_hash"]!=family[0]["start_hash"]
                     or r["fno_seconds"]!=family[0]["fno_seconds"] for r in family):
                errors.append(f"{l}:{i}: K branch mismatch")
    for r in rows:
        m, ok = r["method"],r["output_ok"]
        issues = []
        if ok:
            if not all(np.isfinite(r[k]) for k in ("current","conventional_r","algebraic_inf","seconds")):
                issues.append("nonfinite endpoint/cost")
            if r["cert_tmm"]!=1 or r["cert_seconds"]<=0 or r["seconds"]<=0:
                issues.append("missing charge")
            if (r["tmm_with_cert"]!=r["tmm_loop"]+1 or
                    r["seconds_with_cert"]!=r["seconds"]+r["cert_seconds"]):
                issues.append("endpoint cost mismatch")
            if m in B or m in TAUS:
                if r["seconds"]!=r["fno_seconds"]+r["correction_seconds"] or r["fno_inputs"]!=r["fno_steps"]+1:
                    issues.append("phase cost mismatch")
            if m in A and (not r["strict"] or not np.isclose(r["conventional_r"],r["loop_r"],rtol=1e-7,atol=1e-15)):
                issues.append("endpoint failed strict replay")
            if m in B and (r["tmm_loop"]!=r["K"] or r["tmm_steps"]!=r["K"] or not r["fno_r"]<1e-6):
                issues.append("wrong fixed budget or FNO tolerance")
            if m==B[0] and (r["switch_hash"]!=r["end_hash"] or r["correction_seconds"]!=0):
                issues.append("pure cost/state mismatch")
            if m in TAUS and not r["fno_r"]<TAUS[m]:
                issues.append("early switch")
        if m in ORIGINAL and not (r["archive_counts_match"] and r["archive_r_match"]):
            issues.append("historical replay mismatch")
        if mode=="smoke" and (not ok or not r["ref_ok"] or not np.isfinite(r["slow_fraction"])
                or not (0 <= r["u_rel"] < .5) or (r["idx"] and not 0 <= r["e_J_c"] < 1)):
            issues.append("smoke numerical range")
        if issues:
            errors.append(f"{r['level']}:{r['idx']}:{m}: "+", ".join(issues))
    if mode=="smoke" and seconds > 300:
        errors.append("smoke exceeded 300 s")
    return errors


def verify_smoke(root, hashes):
    smoke = root/"smoke"
    gate = json.loads((smoke/"gate.json").read_text(encoding="utf8"))
    if (gate["mode"]!="smoke" or gate["status"]!="pass" or gate["errors"] or gate["hashes"]!=hashes
            or gate["cases_sha256"]!=sha(smoke/"cases.csv")):
        raise ValueError("matching physical smoke gate required")


def run(mode, root, hashes):
    if mode=="full":
        verify_smoke(root, hashes)
    out = root/mode
    out.mkdir(parents=True,exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(out/"mpl-cache")
    t = perf_counter()
    sys.path.insert(0,str(PROGRAM))
    import run_ranked as R
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits
    M = R.M
    dev, sur, tv = M.init(RUN)
    import predictors
    if (Path(M.S.__file__).resolve()!=CODE/"solver.py" or Path(predictors.__file__).resolve()!=CODE/"predictors.py"
            or str(sur.device)!="cpu" or next(sur.model.parameters()).device.type!="cpu"
            or str(tv)!="2.5.1+cu124" or M.TOL!=1e-6 or M.LIMIT!=2001):
        raise RuntimeError("solver/runtime identity mismatch")
    with REF.open("rb") as f:
        refs = {(r["Ef"],r["idx"]):r for r in pickle.load(f)}
    with HIST.open(encoding="utf8",newline="") as f:
        hist = {(int(r["level"]),int(r["idx"]),r["method"]):r for r in csv.DictReader(f)}
    rng = random.Random(6189)
    rows, orders = [], []
    with threadpool_limits(limits=1), (out/"cases.csv").open("x",encoding="utf8",newline="") as f:
        pools = threadpool_info()
        if any(p["num_threads"]!=1 for p in pools) or (torch.get_num_threads(),torch.get_num_interop_threads())!=(1,1):
            raise RuntimeError("nonserial runtime")
        for level in range(1 if mode=="smoke" else 4):
            count = 3 if mode=="smoke" else 36
            with (ARCH/f"aa_aitken_TMM_s0_ef{level}.pkl").open("rb") as rf:
                arch = pickle.load(rf)
            jobs = ["rank_fno","poly","baseline"]
            rng.shuffle(jobs)
            jobs += [*TAUS,"fixed"]
            orders.append(jobs)
            save(out/"protocol.json",dict(mode=mode, inputs=hashes, orders=orders, tau=list(TAUS.values()),
                 tol=M.TOL, cap=M.LIMIT, threads=pools, torch=tv, numpy=np.__version__,
                 python=sys.version, platform=platform.platform(), torch_threads=[1,1], reference=REF.name))
            points, make = scan(R, dev, sur, level, count, jobs)
            rr = [refs[M.EFS[level],i] for i in range(count)]
            for row in diagnose(M,dev,make,points,rr,arch,hist,out):
                if not rows:
                    w = csv.DictWriter(f,fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                f.flush()
                rows.append(row)
    report(rows,out)
    sec = perf_counter()-t
    issues = check(rows,mode,sec)
    gate = dict(mode=mode,status="review_required" if issues else "pass", errors=issues,
                seconds=sec, hashes=hashes, cases_sha256=sha(out/"cases.csv"))
    save(out/"gate.json",gate)
    print(f"{mode}: {gate['status']} ({len(issues)} checks flagged); {out}",flush=True)
    return int(bool(issues))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("preflight","smoke","full"))
    ap.add_argument("--batch",default="run01",help="new batch name under this script's directory")
    args = ap.parse_args()
    root = (HERE/args.batch).resolve()
    if root.parent!=HERE or root==HERE:
        ap.error("batch must be a direct child of the experiment directory")
    hashes = frozen()
    if args.mode=="preflight":
        print(f"Frozen inputs and source fingerprint: {len(hashes)} files; no model loaded.")
        return 0
    return run(args.mode,root,hashes)


if __name__=="__main__":
    sys.exit(main())
