"""Check Figure 8 from frozen scalar CSVs; render with the original drawing routine."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("TMM", "FNO", "C")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources(root):
    manifest = root / "release.sha256"
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        require(sha(root / name) == digest, f"Exp7 checksum mismatch: {name}")
    run = root / "run01/full"
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf8"))
    completion = json.loads((run / "complete.json").read_text(encoding="utf8"))
    require(all(completion[k] == v for k, v in protocol.items()), "Completion/protocol mismatch")
    require(protocol["mode"] == "full" and protocol["step_mV"] == 1 and completion["rows"] == 642,
            "Not the formal 1 mV scan")
    require(sha(root/"run_scan.py") == protocol["driver_sha256"] and
            sha(run/"points.csv") == completion["points_sha256"], "Original driver or points mismatch")


def reconstruct(records):
    series = {}
    for r in records:
        key = r["model"], r["grid"], r["direction"]
        mv, j = int(r["bias_mV"]), float(r["J_raw"])
        curve = series.setdefault(key, {})
        require(mv not in curve, f"Duplicate bias: {key} {mv}")
        require(r["ok"] == "1" and 0 <= float(r["step_res_V"]) < 1e-6 and math.isfinite(j),
                f"Uncertified or nonfinite record: {key} {mv}")
        curve[mv] = j
    curves = {}
    for m in MODELS:
        for g, grid in [("coarse", range(0, 351, 10)), ("refined", range(260, 331))]:
            for d in ("forward", "reverse"):
                k = m, g, d
                q = series[k]
                require(q.keys() == set(grid), f"Incomplete {k} grid")
                xs = sorted(q, reverse=d=="reverse")
                curves[k] = xs, [q[x] for x in xs]
        fine = series[m, "refined", "forward"]
        require(series[m, "coarse", "forward"][260] == fine[260] and
                fine[330] == series[m, "refined", "reverse"][330], f"Shared current mismatch: {m}")
    require(curves.keys() == series.keys(), "Unexpected curve")
    jp = max(curves["TMM", "coarse", "forward"][1])
    require(jp > 0, "Invalid coarse forward TMM peak")
    summary, checks = [], []
    for m in MODELS:
        result = {"model": m}
        for d, k in [("forward", "down"), ("reverse", "up")]:
            xs, current = curves[m, "refined", d]
            ys = [j / jp for j in current]
            pairs = list(zip(ys, ys[1:]))
            changes = [(b-a) * (1 if d=="reverse" else -1) for a,b in pairs]
            i = max(range(len(changes)), key=changes.__getitem__)
            lo, hi = sorted(xs[i:i+2])
            for level in (.4, .5, .6):
                hits = [t for t,(a,b) in enumerate(pairs) if
                        (b < level <= a if d=="forward" else a < level <= b)]
                require(hits == [i] and changes[i] >= .15, f"Unresolved {m}/{d} switch at {level}")
                checks.append(dict(model=m,direction=d,level=level,brackets_mV=f"{lo}:{hi}",
                                   maximum_jump_mV=f"{lo}:{hi}",largest_abs_change_J_over_Jp=changes[i]))
            for field, value in [("lo_mV",lo), ("hi_mV",hi), ("mid_mV",(lo+hi)/2),
                                 ("first_post_mV",xs[i+1]), ("level_check",True)]:
                result[k+"_"+field] = value
        result.update(width_mid_mV=result["down_mid_mV"]-result["up_mid_mV"],
                      width_lo_mV=result["down_lo_mV"]-result["up_hi_mV"],
                      width_hi_mV=result["down_hi_mV"]-result["up_lo_mV"],
                      max_branch_difference_J_over_Jp=max(abs(a-b) for a,b in zip(
                          curves[m,"refined","forward"][1],reversed(curves[m,"refined","reverse"][1])))/jp)
        summary.append(result)
    return curves, jp, summary, checks


def compare(expected, computed):
    require(len(expected) == len(computed), "Aggregate row count differs")
    for a,b in zip(expected, computed):
        require(a.keys()==b.keys(), "Aggregate schema differs")
        for k,v in b.items():
            ok = math.isclose(float(a[k]), v, rel_tol=2e-14, abs_tol=1e-15) if isinstance(v,float) else a[k]==str(v)
            require(ok, f"Aggregate mismatch: {a['model']} {k}")


def check(root=HERE):
    verify_sources(root)
    curves, jp, summary, crossings = reconstruct(rows(root/"run01/full/points.csv"))
    compare(rows(root/"results/jump_brackets.csv"), summary)
    compare(rows(root/"results/crossing_checks.csv"), crossings)
    return curves, jp, summary


def render(out, curves, jp, summary):
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Use a new or empty output directory")
    spec = importlib.util.spec_from_file_location("exp7_analysis", HERE/"analyze_scan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.draw({k:(np.array(x),np.array(y)) for k,(x,y) in curves.items()}, jp, summary, 1, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("render").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    curves, jp, summary = check()
    print("PASS: 642 CSV records; 18 crossing checks; TMM/FNO/C midpoint widths:",
          "/".join(f"{r['width_mid_mV']:g}" for r in summary), "mV")
    if args.command == "render":
        render(args.out, curves, jp, summary)
