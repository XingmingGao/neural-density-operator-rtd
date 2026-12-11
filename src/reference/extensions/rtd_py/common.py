import pickle
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent.parent / "results"


def load(tag):
    return pickle.load(open(RES / "benchmark" / f"{tag}.pkl", "rb"))


def key(r):
    return (round(r["Ef"], 6), int(r["idx"]))


def rel(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def paired(tag, ref_tag="conventional", ref=None):
    ref = ref or {key(r): r for r in load(ref_tag) if r.get("converged")}
    rows = []
    for r in load(tag):
        k = key(r)
        if not r.get("converged") or k not in ref:
            continue
        q = ref[k]
        row = dict(Ef=r["Ef"], ub=r["ub"], u_rel=rel(r["u"], q["u"]),
                   n_rel=rel(r["n_last"], q["n_last"]),
                   charge=abs(r["n_last"].sum() - q["n_last"].sum()) / abs(q["n_last"].sum()),
                   J_rel=abs(r["J"] - q["J"]) / abs(q["J"]) if r["ub"] > 0 else np.nan,
                   iters=r["iterations"], calls=r["calls"], t=r["t_loop"], t_ref=q["t_loop"])
        rows.append(row)
    return rows


def summarize(rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    return dict(n=len(rows), u_rel=a("u_rel").mean(), u_rel_med=np.median(a("u_rel")),
                n_rel=a("n_rel").mean(), charge=a("charge").mean(), J_rel=np.nanmean(a("J_rel")),
                iters=a("iters").mean(), loop_speedup=a("t_ref").sum() / a("t").sum())
