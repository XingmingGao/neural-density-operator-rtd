"""Paired forward scans. Use the measured paper implementation, including continuation."""
import csv
import math
import pickle
from time import perf_counter
from unittest.mock import patch

import numpy as np
import benchmark as b
from design import BENCH, TABLE


def csv_out(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(r):
    return (float(r["Ef"]),int(r["idx"]))


def read_archive(tag):
    with (BENCH/(tag+".pkl")).open("rb") as f:
        rows = pickle.load(f)
    data = {key(r):r for r in rows}
    if len(rows)!=144 or set(data)!={(e,i) for e in b.EFS for i in range(36)}:
        raise ValueError(tag+" paper grid")
    return data


def references():
    ref = read_archive("conventional")
    mask = {k for k,r in ref.items() if r["converged"]}
    with (TABLE/"cases.csv").open(encoding="utf-8-sig",newline="") as f:
        published = {(float(r["ef_internal"]),int(r["idx"])) for r in csv.DictReader(f)
                     if r["model"]=="MLP" and int(r["reference_stopped"])}
    if mask!=published or set(ref)-mask!={(.067097,13)}:
        raise ValueError("Table 1 reference mask mismatch")
    for k in mask:
        r = ref[k]
        if not (r["finite"] and r["residuals"][-1]<1e-6 and np.isfinite(r["J"])
                and np.linalg.norm(r["u"])>0 and (k[1]==0 or r["J"]!=0)):
            raise ValueError(("invalid conventional endpoint",k))
    return ref


def rel(x,y):
    return float(np.linalg.norm(x-y)/np.linalg.norm(y))


def scan(folder,tag,m,ck,ref,smoke=False):
    folder.mkdir()
    old = read_archive(m) if tag.endswith("_original") or m=="conventional" else {}
    rows = []
    biases = b.UB[:2] if smoke else b.UB
    efs = b.EFS[:1] if smoke else b.EFS
    cap = 2001 if m=="conventional" else 20001
    for ef in efs:
        tic = perf_counter()
        # Limit the smoke grid only; neither the update rule nor its budget changes.
        with patch.object(b,"UB",biases):
            group = b.run_ef((m,ef,False,1e-6,str(ck) if ck else None,1))
        wall = perf_counter()-tic
        if [key(r) for r in group]!=[(ef,i) for i in range(len(biases))]:
            raise ValueError(tag+" grid/order")
        with (folder/f"ef_{ef:.6f}.pkl").open("xb") as f:
            pickle.dump(group,f,protocol=4)
        for r in group:
            k = key(r)
            target = ref[k]
            if abs(r["ub"]-k[1]/100)>1e-12:
                raise ValueError("bias identity")
            ok = bool(r["converged"])
            it = r.get("iterations")
            attempted = bool(r["computed"])
            finite = r.get("finite")
            residual = float(r["residuals"][-1]) if attempted else None
            if attempted and (it!=r["calls"] or not 1<=it<=cap or
                    ok!=bool(finite and it>1 and residual<1e-6)):
                raise ValueError(("paper solver contract",tag,k))
            status = ("not_reached" if not attempted else "converged" if ok else
                      "nonfinite" if not finite or not math.isfinite(residual) else
                      "budget" if it==cap else "other_failure")
            pair = ok and bool(target["converged"])
            j_ok = bool(pair and k[1] and np.isfinite(r["J"]))
            uerr = rel(r["u"],target["u"]) if pair else None
            jerr = abs(r["J"]/target["J"]-1) if j_ok else None
            # n_last is evaluated at the last pre-update state in the source.
            nerr = rel(r["n_last"],target["n_last"]) if pair else None
            audit = None
            if old:
                orig = old[k]
                audit = bool(ok==orig["converged"] and attempted==orig["computed"] and
                             (not attempted or (finite==orig["finite"] and it==orig["iterations"])) and
                             (not ok or (np.allclose(r["u"],orig["u"],rtol=1e-5,atol=1e-9) and
                              np.isclose(r["J"],orig["J"],rtol=1e-4,atol=1e-15))))
            rows.append(dict(arm=tag,Ef=k[0],idx=k[1],bias_V=r["ub"],status=status,
                             converged=ok,reference_valid=bool(target["converged"]),paired=pair,
                             current_valid=j_ok,current_nonfinite=bool(ok and not np.isfinite(r["J"])),
                             u_rel=uerr,n_last_rel=nerr,current_abs_rel=jerr,
                             final_step_V=residual if attempted and math.isfinite(residual) else None,
                             updates=it,calls=r.get("calls"),loop_s=r.get("t_loop"),
                             ef_wall_s_first_row=wall if not k[1] else None,archive_replay=audit))
        del group
        print(f"{folder.parent.name}/{tag}: Ef={ef} finished ({wall:.1f}s)",flush=True)
    csv_out(folder/"cases.csv",rows)
    if smoke and old and any(not r["archive_replay"] or not r["paired"] for r in rows):
        raise ValueError("original smoke endpoints disagree with the pinned benchmark: "+tag)
    return rows
