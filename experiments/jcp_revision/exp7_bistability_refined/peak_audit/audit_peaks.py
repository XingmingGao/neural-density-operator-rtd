"""Audit sampled Variant C forward-sweep extrema; no model, solver or pickle I/O."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
JCP = HERE.parents[1]
ROOT = JCP.parents[1]
EFS = (0.023953, 0.067097, 0.098348, 0.123456)
SEEDS = (50, 1, 2)
RULES = ("half", "aa_aitken")
GRID = set(range(36))
PINS = {
    "checkpoint_catalog.csv": "85391223d567d9a4d40d397527afdf46577d35e7f3204ce0ef6c8f5e54511aeb",
    "tmm_attempts.csv": "cbd0b011a7fc09ee8351419f69cd2a2006a89fdb7d97da5ae21aec88b65966be",
    "scanned_points.csv": "c2b70ec316488b6f1c16b40d5240c2ee53b367c3d70d41b620f7b8d1ca636b81",
    "sweep_currents.csv": "c1886f6beb251ee97154b31b06464eb4efae0d6defd6bf26c4ab839362387d79",
    "benchmark_metrics.json": "2f4dc0dec1f6996badcd8361989b234d016f9b14504ea75a6328dbed4a3918b0",
}


def checked(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path.name]:
        raise ValueError(f"Frozen input changed: {path.name}")
    return data.decode("utf-8-sig")


def rows(path):
    return csv.DictReader(io.StringIO(checked(path)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def insert(curve, i, bias, j):
    require(i in GRID and i not in curve and math.isclose(bias, i / 100, abs_tol=1e-14),
            f"Duplicate or inconsistent bias: {i}, {bias}")
    require(j is None or math.isfinite(j), f"Nonfinite accepted current at {bias}")
    curve[i] = j


def accepted(curve):
    require(curve.keys() == GRID, "Incomplete planned grid")
    return {i: j for i, j in curve.items() if i > 0 and j is not None}


def fom(q):
    # Original paper_figs.fom: earliest maximum at positive bias, then earliest
    # minimum on the inclusive suffix. At most one positive-bias point may be missing.
    require(34 <= len(q) <= 35, "Table 6 missing-point rule not met")
    indices = sorted(q)
    p = max(indices, key=q.__getitem__)
    v = min((i for i in indices if i >= p), key=q.__getitem__)
    require(q[v] > 0, "PVCR undefined for these benchmark currents")
    return dict(peak_V=p / 100, valley_V=v / 100, Jp_raw=q[p], Jv_raw=q[v], PVCR=q[p] / q[v])


def pct(x, y):
    return 100 * (x / y - 1)


def compute(run, graphics):
    cat = [r for r in rows(run/"checkpoint_catalog.csv")
           if r["variant"] == "C" and r["selection"] == "primary_val_loss"]
    require(sorted(int(r["seed"]) for r in cat) == sorted(SEEDS), "Primary C catalog mismatch")
    by_seed = {int(r["seed"]): r for r in cat}
    for seed, r in by_seed.items():
        require(r["status"] == "ready" and r["criterion"] == "val_total"
                and r["model"] == r["measured_as"] == f"C_s{seed}_val_total", "Bad selector/alias")

    paper = [{} for _ in EFS]
    fresh = [{} for _ in EFS]
    for r in rows(graphics/"sweep_currents.csv"):
        if r["tag"] == "conventional":
            insert(paper[EFS.index(float(r["ef"]))], int(r["idx"]), float(r["ub"]),
                   float(r["J"]) if r["J"] else None)
    for r in rows(run/"tmm_attempts.csv"):
        c, i = int(r["c"]), int(r["i"])
        require((r["id"], r["rule"], float(r["ef_internal"])) == ("TMM", "aa_aitken", EFS[c]), "TMM identity")
        require(r["status"] == ("budget" if (c, i) == (1, 13) else "converged"), "TMM mask changed")
        insert(fresh[c], i, float(r["bias_V"]), float(r["J_raw"]) if r["status"] == "converged" else None)

    curves = {(s, rule, c): {} for s in SEEDS for rule in RULES for c in range(4)}
    for r in rows(run/"scanned_points.csv"):
        if (r["variant"], r["measured_criterion"]) != ("C", "val_total"):
            continue
        s, c, i = int(r["seed"]), int(r["c"]), int(r["i"])
        require(r["id"] == by_seed[s]["measured_as"] and float(r["ef_internal"]) == EFS[c]
                and r["status"] == "converged", "C identity/status changed")
        j = float(r["J_raw"])
        insert(curves[s, r["rule"], c], i, float(r["bias_V"]), j)
        # Independent identity check against the two pointwise comparisons exported by Exp2.
        for ref, field in [(paper, "e_J"), (fresh, "eJ_fresh_TMM")]:
            val = ref[c][i]
            if i and val is not None:
                require(math.isclose(abs(j / val - 1), float(r[field]), abs_tol=1e-12),
                        f"{field} reference mismatch {(s, c, i)}")
            else:
                require(not r[field], "Unexpected paired current")

    gold = json.loads(checked(graphics/"benchmark_metrics.json"))["fom"]
    output = []
    for c, ef in enumerate(EFS):
        label = f"{ef / 1.60218:.4f}"
        pr, fr = accepted(paper[c]), accepted(fresh[c])
        require(set(pr) == set(fr) == (GRID - {0, 13} if c == 1 else GRID - {0}), "Reference cohort changed")
        table6, batch = fom(pr), fom(fr)
        for k, g in [("peak_V","Vp"), ("valley_V","Vv"), ("Jp_raw","Jp"), ("PVCR","PVCR")]:
            require(math.isclose(table6[k], gold[label]["ref"][g], rel_tol=1e-13), f"Table 6 disagreement: {label} {g}")
        for rule in RULES:
            for seed in SEEDS:
                q = accepted(curves[seed, rule, c])
                raw = fom(q)
                joint = q.keys() & pr.keys() & fr.keys()
                paired = fom({i: q[i] for i in joint})
                require(raw == paired and len(q) == 35, "Same-grid mask changed C extrema or coverage")
                reg = by_seed[seed]
                row = dict(Ef_eV=label, Ef_internal=ef, rule=rule, seed=seed, model=reg["model"],
                           selected_epoch_1based=reg["epoch_one_based"], checkpoint_sha256=reg["checkpoint_sha256"],
                           positive_C_n=len(q), positive_common_n=len(joint),
                           excluded_positive_V=";".join(f"{i/100:.2f}" for i in sorted(q.keys()-joint)),
                           common_mask_changes_extrema=False)
                row.update({"C_"+k: v for k,v in raw.items()})
                for tag, ref in [("table6",table6), ("fresh_TMM_AA",batch)]:
                    row.update({tag+"_"+k:v for k,v in ref.items()})
                    row["delta_peak_V_vs_"+tag] = round(paired["peak_V"] - ref["peak_V"], 2)
                    for k in ("Jp_raw","Jv_raw","PVCR"):
                        row["delta_"+k.removesuffix("_raw")+"_pct_vs_"+tag] = pct(paired[k], ref[k])
                output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=JCP/"exp2_multiseed_final/evaluation/run01")
    parser.add_argument("--graphics-data", type=Path, default=ROOT/"public_figures/data")
    parser.add_argument("--check", action="store_true", help="recompute and compare without writing")
    args = parser.parse_args()
    results = compute(args.run, args.graphics_data)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    dest = HERE/"per_seed.csv"
    if args.check:
        require(dest.read_text(encoding="utf8") == buf.getvalue(), "CSV differs from recomputation")
    else:
        dest.write_bytes(buf.getvalue().encode("utf8"))
    print(f"PASS: {len(results)} seed/rule/energy comparisons; both references and same-grid extrema verified.")


if __name__ == "__main__":
    main()
