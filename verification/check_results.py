"""Recompute the numerical headline values from the frozen experiment tables."""
from pathlib import Path
import math
import csv
import json
import statistics as st
import hashlib

if not __debug__:
    raise SystemExit("Run without -O: numerical checks require assertions.")

out = Path(__file__).resolve().parent
root = out.parent
exp = root/"experiments/jcp_revision"
for line in (out/"jcp_revision.sha256").read_text(encoding="ascii").splitlines():
    digest, filename = line.split("  ", 1)
    if hashlib.sha256((root/filename).read_bytes()).hexdigest() != digest:
        raise ValueError("Frozen source or table changed: "+filename)
def rows(path):
    with (exp/path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
def obj(path):
    return json.loads((exp/path).read_text(encoding="utf-8-sig"))
def match(value, digits, result):
    assert f"{value:.{digits}f}" == result, (value,result)
ms = "exp2_multiseed_final/evaluation/run01/"
src = rows(ms+"seed_metrics.csv")
active = [r for r in src if r["selection"]=="primary_val_loss" and r["cohort"]=="common_benchmark"]
tt = obj(ms+"tmm_reference.json")
for variant,half,aa,u,j,sp in (("BASELINE","35.43","7.11","0.186","0.375","11.88"),
                               ("C","16.82","4.70","0.123","0.374","16.87"),
                               ("AC","19.32","5.07","0.195","0.482","15.83")):
    for rule,steps in [("half",half),("aa_aitken",aa)]:
        ss=[r for r in active if (r["variant"],r["rule"])==(variant,rule)]
        assert sorted(int(r["seed"]) for r in ss)==[1,2,50]
        assert all((r["N"],r["eJ_N"])==("143","139") for r in ss)
        match(st.mean(float(r["mean_updates"]) for r in ss),2,steps)
        if rule=="aa_aitken":
            match(100*st.mean(float(r["mean_U"]) for r in ss),3,u)
            match(100*st.mean(float(r["mean_eJ"]) for r in ss),3,j)
            match(st.mean(tt["reference_pairs_time_s"]/float(r["pair_solver_s"]) for r in ss),2,sp)
base = next(r for r in active if (r["variant"],r["rule"],r["seed"])==("BASELINE","aa_aitken","50"))
cost = json.loads((out/"legacy_cost_inputs.json").read_text(encoding="utf8"))
pay = cost["historical_training_seconds"] + cost["historical_generation_seconds"]
for a,b,n in [("all144_time_s","all144_solver_s",8),("reference_pairs_time_s","pair_solver_s",34)]:
    assert math.ceil(pay/(tt[a]-float(base[b])))==n
ab = rows("exp2_fno_ablation/exp2_ablation_table.csv")
for v,j,rho in [("baseline","1.0355","0.9710"),("C","1.4733","0.9124")]:
    rec = next(r for r in ab if (r["rule"],r["variant"])==("half",v))
    match(float(rec["reference_jac_rel_2_median"]),4,j)
    match(float(rec["endpoint_rho_map_median"]),4,rho)
assert obj("exp2_fno_ablation/training/materials.json")["train_adjacent_pairs"]==8768
dag = [r for r in rows("exp4_dagger_matched/run01/exp4_dagger_ablation.csv") if r["selection"] in ("last","initial")]
assert sorted(r["arm"] for r in dag)==["augmented","control","near","pretrained","weighted"]
for r in dag:
    assert r["paired"]=="143" and int(r["optimizer_updates_at_checkpoint"])==(0 if r["arm"]=="pretrained" else 11250)
    match(100*float(r["u_rel_mean"]),3,dict(pretrained="0.181",control="0.331",augmented="0.855",weighted="0.304",near="0.952")[r["arm"]])
ood = rows("exp5_ood_extrap/run02/strata.csv")
assert sum(int(r["paired"]) for r in ood)==108 and sum(int(r["vector_gap_N"]) for r in ood)==29
high = next(r for r in ood if r["stratum"]=="Ef_high")
match(100*float(high["u_rel_median"]),1,"28.4")
match(100*float(high["e_J_c_mean"]),1,"84.9")
paired = rows("exp6_cosine_final/runs/20261210T201339_583663Z/formal/rank_pairs.csv")
rec = next(r for r in paired if (r["left"], r["right"], r["split"], r["closed_metric"])==("mlp_original","mlp_cosine","test","u_rel"))
assert rec["matched_n"]=="107"
match(float(rec["closed_left"])*100,3,"13.225")
g = rows("exp3_hybrid_pareto/run01/full/table_3B.csv")
assert sorted((int(r["K"]),int(r["certified"])) for r in g)==[(0,0),(1,0),(2,7),(3,126)]
diag = rows("exp1_013v_diag/run01/full/summary.csv")
frozen = [r for r in diag if r["grid"]=="fixed_u0"]
assert len(frozen)==6 and all(r["own_status"]=="converged" and r["certified"]=="False" for r in frozen)
match(max(float(r["adaptive_R"]) for r in frozen)*1e5,2,"1.94")
u50 = rows("exp1_013v_diag/u50_run02/summary.csv")
assert sorted(r["arm"] for r in u50)==["reset_only","reset_trap","unchanged"]
assert all(r["certified"]=="False" and float(r["final_cert_V"])>=1e-6 for r in u50)

# Check the exact cohorts underlying the plotted and tabulated aggregates.
attempts = rows(ms+"tmm_attempts.csv")
assert len(attempts)==144 and sum(r["status"]=="converged" for r in attempts)==143
for key, subset in [("all144_time_s", attempts), ("reference_pairs_time_s", [r for r in attempts if r["status"]=="converged"])]:
    assert math.isclose(sum(float(r["t_loop_s"]) for r in subset),tt[key])
detail = rows(ms+"scanned_points.csv")
for r in active:
    pts = [p for p in detail if p["id"]==r["measured_as"] and p["rule"]==r["rule"] and p["u_rel"]]
    assert len(pts)==143 and sum(bool(p["e_J"]) for p in pts)==139
    for source,target in [("u_rel","mean_U"),("e_J","mean_eJ"),("updates","mean_updates")]:
        assert math.isclose(st.mean(float(p[source]) for p in pts if p[source]),float(r[target])), (r["model"],target)

cases = rows("exp3_hybrid_pareto/run01/full/cases.csv")
for r in g:
    group = [p for p in cases if p["method"]==r["method"]]
    assert len(group)==144 and sum(p["strict"]=="True" for p in group)==int(r["certified"])
points = rows("exp5_ood_extrap/run02/exp5_ood_metrics.csv")
for r in ood:
    group = [p for p in points if p["stratum"]==r["stratum"] and p["paired"]=="True"]
    assert len(group)==int(r["paired"])
    assert math.isclose(st.median(float(p["u_rel"]) for p in group),float(r["u_rel_median"]))
cos = "exp6_cosine_final/runs/20261210T201339_583663Z/formal/"
curves = rows(cos+"learning_curves.csv")
for model, regime, n in [("mlp","original",1000),("fno","original",1500),("mlp","cosine",2000),("fno","cosine",2000)]:
    assert [int(p["epoch1"]) for p in curves if (p["model"],p["regime"])==(model,regime)]==list(range(1,n+1))
closed = rows(cos+"closed_loop.csv")
cohorts = {arm:{(p["Ef"],p["idx"]):p for p in closed if p["arm"]==arm and p["paired"]=="True"}
           for arm in ("mlp_original","mlp_cosine","fno_original","fno_cosine")}
common = set.intersection(*(set(q) for q in cohorts.values()))
assert len(common)==107 and sum(all(q[k]["current_valid"]=="True" for q in cohorts.values()) for k in common)==104
for r in rows(cos+"closed_summary.csv"):
    if r["arm"] in cohorts:
        assert math.isclose(st.mean(float(cohorts[r["arm"]][k]["u_rel"]) for k in common),float(r["common_four_u_rel"]))
print("PASS: paired seed metrics, amortization, differential diagnostics, matched augmentation, OOD, cosine, fixed-budget and quadrature cohorts")
