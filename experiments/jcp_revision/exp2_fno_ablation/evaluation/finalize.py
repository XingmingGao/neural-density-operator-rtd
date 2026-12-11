"""Validate a complete seed-50 run and write the compact parent-task handoff."""
import csv
import os
from collections import Counter
import core as C


def main(out):
    def rows(name):
        with (out/name).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    def fmt(x,pct=False):
        return "NA" if x in ("",None) else f"{float(x)*(100 if pct else 1):.5g}"
    refs=C.references()
    coverage=C.readj(out/"coverage.json")
    assert coverage["full_scan_methods"]==8 and coverage["diagnostic_slots_committed"]==4*3*144
    assert sum(coverage["ref_matrices"].values())==143
    t=rows("accuracy_timing.csv")
    spec=rows("jacobian_spectrum.csv")
    summaries=rows("convergence.csv")
    detail=rows("points.csv")
    offline=rows("offline.csv")
    assert len(detail)==8*144 and len(offline)==4
    test_sha=C.readj(C.TRAIN/"materials.json")["split_hashes"]["test"]
    assert all(int(r["test_states"])==2075 and r["split_sha256"]==test_sha for r in offline)
    counts=Counter((r["variant"],r["update_rule"],r["status"]) for r in detail)
    for row in summaries:
        v,rule=row["variant"],row["rule"]
        assert int(row["converged"])==counts[v,rule,"converged"] and int(row["not_run"])==0
        for c,i in C.GRID:
            p=C.point_path(out/v/"full",rule,c,i)
            r,a=C.load(p)
            if r["status"]!="converged":
                continue
            assert r["updates"]+1==r["calls"] and r["endpoint_step_V"]<C.TOL
            site=C.readj(out/v/"full"/"diagnostics"/rule/f"ef{c}_b{i:02}.json")
            if site["status"]=="ok":
                assert site["u_sha256"]==C.ahash(a["u"])
            ref=refs[c,i]
            if ref["converged"]:
                actual=C.np.linalg.norm(a["u"]-ref["u"])/C.np.linalg.norm(ref["u"])
                C.np.testing.assert_allclose(r["u_rel"],actual)
                if i and ref["J"]:
                    C.np.testing.assert_allclose(r["e_J"],abs(r["J_raw"]/ref["J"]-1),atol=1e-14)
            else:
                assert r.get("u_rel") is None
    selection=C.readj(out/"C/model.json")["selection"]
    text=["# Stage 2.1: seed-50 evaluation", "",
          f"C: {selection['selection_label']}; screen_passed={selection['screen_passed']}; lambda={selection['lambda_dir']}.",
          "All models use the same 2,075 held-out states (171 cases). These are test results, not selection criteria.",
          "", "| Model | Density RelL2 mean (%) | Charge error mean (%) |",
          "|---|---:|---:|"]
    for r in offline:
        text.append(f"| {r['variant']} | {fmt(r['density_rel_mean'],True)} | {fmt(r['charge_error_mean'],True)} |")
    for cohort in ("paired_ref143","all8_ref143"):
        text+=["",f"## {cohort}","","Convergence is out of 144. Time is mean single-thread loop seconds per point in this cohort.",
               "", "| Model | Update | Conv. | Unreached | Cohort N | U mean/median (%) | eJ mean (%) [N] | Updates mean | Loop s |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in (r for r in t if r["cohort"]==cohort):
            s=next(s for s in summaries if (s["variant"],s["rule"])==(r["variant"],r["rule"]))
            text.append(f"| {r['variant']} | {r['rule']} | {s['converged']} | {s['unreached']} | {r['N']} | "
                        f"{fmt(r['u_rel_mean'],True)} / {fmt(r['u_rel_median'],True)} | {fmt(r['e_J_mean'],True)} "
                        f"[{r['e_J_N']}] | {fmt(r['updates_mean'])} | {fmt(r['t_loop_s_mean'])} |")
    text+=["","## Matched derivative sites","",
           "Relative induced 2-norm at the same conventional U*. At each method's own endpoints both columns use the",
           "same half-damped single-state map, not the AA-history map. Paper = exact-fixed-point formula;",
           "local = derivative retaining the residual term. Exact clamp kinks are excluded from smooth medians.","",
           "| Model | Site | N | Jacobian error median | Paper rho median | Local rho median |",
           "|---|---|---:|---:|---:|---:|"]
    for r in (r for r in spec if r["cohort"]=="matched_smooth_ref143"):
        text.append(f"| {r['variant']} | {r['site']} | {r['smooth']} | {fmt(r['jac_rel_induced2_median'])} | "
                    f"{fmt(r['rho_paper_fixedpoint_median'])} | {fmt(r['rho_map_median'])} |")
    text+=["","Reference matrix counts: "+str(coverage["ref_matrices"])+".",
           "The full denominators, attempt timings, negative pre/post counts and site availability (including failures)",
           "are in convergence.csv, accuracy_timing.csv, diagnostic_sites.csv, jacobian_spectrum.csv and coverage.json.",
           "Just one training seed was tested. No stage 2.2 or other experiment has been started."]
    tmp=out/"report.partial"
    tmp.write_text("\n".join(text)+"\n",encoding="utf8")
    os.replace(tmp,out/"report.md")
    print(coverage)


if __name__=="__main__":
    main(C.HERE/"runs/seed50_sqB_02")
