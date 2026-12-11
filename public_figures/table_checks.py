"""Cross-check displayed values against archived summaries, not new experiments."""
import csv
import json
from decimal import Decimal
import re
from statistics import mean

def check_values(root):
    def data(name):
        with (root/"data"/(name+".csv")).open(encoding="utf8",newline="") as f:
            return list(csv.DictReader(f))
    def display(id):
        with (root/"tables"/(id+".csv")).open(encoding="utf8",newline="") as f:
            return list(csv.reader(f))[1:]
    def obj(name):
        return json.loads((root/"data"/(name+".json")).read_text(encoding="utf8"))
    def compare(row,values):
        assert len(row)==len(values),(row,values)
        for cell,value in zip(row,values):
            if isinstance(value,str):
                assert cell==value,(cell,value)
                continue
            s=cell.removesuffix("%").removesuffix(" x").replace(" x 10^","e")
            if s.startswith("10^"):
                assert float(value)==10**int(s[3:]),(cell,value)
                continue
            d=Decimal(s)
            half_unit=Decimal(5).scaleb(d.as_tuple().exponent-1)
            assert abs(d-Decimal(str(value)))<=half_unit,(cell,value)
    def nums(r,keys):
        return [float(r[k]) for k in keys.split()]
    protocol={r["model"]:r for r in data("training_protocol_summary")}
    for id in ["1","S2.sec2"]:
        for row in display(id):
            r=protocol[row[0]]
            if row[0]=="DeepONet":
                trials=data("deeponet_trials")
                assert row[1]=="7" and int(r["search_runs"])==len(trials)==7
                assert sorted(int(t["run_index"]) for t in trials)==list(range(1,8))
            else:
                compare(row[1:2],[int(r["search_runs"])])
            compare(row[2:],nums(r,"selected_seed epochs best_epoch learning_rate"+(" lambda_grad" if id=="1" else "")))
    offline=obj("offline_metrics")
    for m,*cells in display("3"):
        r=offline[m]
        compare(cells,nums(r["val"],"total rel_n_phys charge_error")+nums(r["test"],"rel_n_phys charge_error"))
    benchmark=obj("benchmark_metrics")
    for m,*cells in display("4"):
        r=benchmark["pure_python"][m.lower().replace("-","")]
        compare(cells,[f"{r['conv']}/144"]+nums(r,"n u_rel u_rel_med J_rel iters"))
    for model,*cells in display("5"):
        variant={"FNO":"BASELINE","C":"C","A+C":"AC"}[model]
        rr=[r for r in data("seed_metrics") if r["variant"]==variant]
        groups=[[r for r in rr if r["rule"]==rule] for rule in ["half","aa_aitken"]]
        assert all({r["seed"] for r in g}=={"1","2","50"} and len(g)==3 for g in groups)
        assert all((r["N"],r["eJ_N"])==("143","139") for r in rr)
        counts={r["seed"]:r["pre_negative_endpoints"] for r in groups[1]}
        compare(cells,[mean(float(r["mean_updates"]) for r in g) for g in groups]+
                [scale*mean(float(r[k]) for r in groups[1]) for k,scale in [("mean_U",100),("mean_eJ",100),("pair_speedup",1)]]+
                [",".join(counts[k] for k in ["50","1","2"])])
    half=data("seed50_half")
    assert [r["variant"] for r in half]==["baseline","A","B","C"]
    for (model,*cells),r in zip(display("5B"),half,strict=True):
        assert model.lower()==r["variant"].lower() and r["rule"]=="half"
        assert nums(r,"all8_with_ref_N common_current_N smooth_reference_N smooth_endpoint_N raw_negative_checked")==[143,139,143,143,144]
        compare(cells,[float(r["common_mean_updates"]),100*float(r["common_mean_U_RelL2"]),
                       100*float(r["common_mean_current_error"]),float(r["reference_jac_rel_2_median"]),
                       float(r["endpoint_rho_map_median"]),int(r["raw_negative_endpoints"])])
    for ef,*cells in display("6"):
        r=benchmark["fom"][ef]
        vals=nums(r["ref"],"Vp PVCR")
        for k in ["fno","mlp"]:
            q=r[k]
            vals += ["---"]*3 if q is None else [q["dVp"],100*q["dJp"],100*q["dPVCR"]]
        compare(cells,vals)
    strata={r["stratum"]:r for r in data("strata")}
    for row,key in zip(display("7"),["bias_in_training","bias_strict","Ef_low","Ef_high"],strict=True):
        r=strata[key]
        compare(row[1:],[f"{r['paired']}/{r['planned']}",100*float(r["u_rel_median"]),int(r["e_J_c_N"]),100*float(r["e_J_c_mean"]),int(r["vector_gap_N"]),100*float(r["vector_gap_median"])])
    for row,r in zip(display("8"),data("table_3A"),strict=True):
        compare(row[1:],nums(r,"fno_inputs tmm_loop seconds speedup_joint all_attempted_speedup"))
    for row,r in zip(display("9"),data("table_3B"),strict=True):
        compare(row,nums(r,"K tmm_updates seconds seconds_with_cert U_RelL2_mean")+[100*float(r["e_J_c_mean"]),f"{r['certified']}/144"])
    dag={r["arm"]:r for r in data("exp4_dagger_ablation") if r["selection"] in ("initial","last")}
    methods=["traditional","MLP_pure_operator","FNO_pure_operator","FNO_nn_guided_damping","FNO_defect_corrected_nn_burst","FNO_continuation_short_nn_correction"]
    summaries={r["strategy_dir"]:r for r in data("strategy_summary")}
    for row,k in zip(display("S1.1"),methods,strict=True):
        r=summaries[k]
        compare(row[1:4]+row[4].split("/")+[row[5]]+row[6].split("/")+row[7:],
                nums(r,"paired_converged_cases paired_mean_traditional_calls paired_mean_nn_calls paired_mean_ref_gummel_time_sec mean_gummel_time_sec aggregate_gummel_speedup_valid paired_mean_ref_total_time_sec mean_total_time_sec aggregate_total_speedup_valid"))
    for row,k in zip(display("S1.5"),methods,strict=True):
        compare(row[1:],nums(summaries[k],"mean_u_rel_l2 mean_n_rel_l2 mean_charge_rel_error mean_current_rel_error_nonzero"))
    by_ef=data("strategy_by_ef")
    for row in display("S1.2"):
        vals=[]
        for k in methods[1:3]:
            r,=[r for r in by_ef if r["strategy_dir"]==k and f"{float(r['ef'])/1.60218:.4f}"==row[0]]
            vals += [f"{r['strict_converged_cases']}/36"]
            vals += nums(r,"mean_u_rel_l2 mean_current_rel_error_nonzero") if int(r["strict_converged_cases"]) else ["---","---"]
        compare(row[1:],vals)
    detail=data("strategy_detail")
    paired=[{(r["ef"],r["bias_index"]):r for r in detail if r["strategy_dir"]==k and r["paired_strict_converged"]=="True"} for k in methods[1:3]]
    keys=paired[0].keys() & paired[1].keys()
    assert len(keys)==107
    for row,k,g in zip(display("S1.3"),methods[1:3],paired,strict=True):
        nonzero=[p for p in keys if float(g[p]["bias_voltage"])!=0]
        assert len(nonzero)==104
        r=summaries[k]
        compare(row[1:],[f"{r['strict_converged_within_2001_cases']}/144",f"{r['strict_converged_cases']}/144"]+
                [mean(float(g[p][f]) for p in keys) for f in ["u_rel_l2","n_rel_l2","charge_rel_error"]]+
                [mean(float(g[p]["current_rel_error_real"]) for p in nonzero)])
    for row in display("S1.4"):
        model,sel=row[0].split(", ")
        s="val_total" if sel=="validation total loss" else "val_rel_n_phys"
        group=[benchmark["seeds"][f"{model.lower()}_s{i}_{s}"] for i in [1,2,3]]
        for c,k in zip([row[1],row[3],row[4]],["test_rel_n","u_rel","J_rel"]):
            m=re.fullmatch(r"\[([^,]+),\s*([^]]+)\] x 10\^(-?\d+)",c)
            vals=[r[k] for r in group]
            compare([m[1]+"e"+m[3],m[2]+"e"+m[3]],[min(vals),max(vals)])
        assert all(row[2]==f"{r['conv']}/144 (each)" for r in group)
    for row,k in zip(display("S1.6"),["conv_a05","conv_a1","aa3","aa5","ctrl10","fnofp_a05","fnofp_a1","fnofp_aa3"],strict=True):
        r=benchmark["acceleration_python"][k]
        calls,nn=r["calls"],r["nn"]
        ms=calls*63.9+nn*1.92
        compare(row[1:],[calls,nn,ms,13.06*63.9/ms,r["u_rel_vs_conv"]])
    grid=benchmark["grid_transfer"]
    for row,k in zip(display("S1.7")[:2],["fno_dx2","unet_dx2"],strict=True):
        r=grid[k]
        compare(row[1:],[f"{r['conv']}/144"]+nums(r,"u_rel n_rel charge J_rel iters"))
    compare(display("S1.7")[-1][5:6],[grid["disc_J_diff_mean"]])
    for row,k in zip(display("S1.MLP"),["r0","r1","r1c"],strict=True):
        r=benchmark["dagger"]["dagger_mlp_"+k]
        compare(row[2:],[f"{r['conv']}/144"]+nums(r,"u_rel u_rel_med J_rel iters"))
    unpaired=[r for r in data("strategy_attempt_costs") if r["status"]!="paired_valid"]
    for row,r in zip(display("S1.10"),unpaired,strict=True):
        compare(row[2:],nums(r,"cases mean_traditional_calls mean_nn_calls mean_gummel_time_sec"))
    for row,r in zip(display("S1.11"),data("simple_hybrid_baseline_summary"),strict=True):
        compare(row[1:],[f"{r['strict_converged_cases']}/144"]+nums(r,"paired_cases paired_mean_traditional_calls paired_mean_nn_calls paired_mean_u_rel_l2 paired_mean_current_rel_error"))
    for row,r in zip(display("S1.12"),data("repeated_timing_summary"),strict=True):
        compare(row[1:3],nums(r,"median_mean_traditional_calls median_mean_nn_calls"))
        for c,p in zip(row[3:],["loop","total"]):
            compare(re.findall(r"\d+\.\d+",c),nums(r,f"median_{p}_speedup {p}_speedup_min {p}_speedup_max"))
    for row,k in zip(display("S1.8"),["pretrained","control","augmented","weighted","near"],strict=True):
        r=dag[k]
        assert r["paired"]=="143" and int(r["optimizer_updates_at_checkpoint"])==(0 if k=="pretrained" else 11250)
        compare(row[1:],[100*float(r["u_rel_mean"]),100*float(r["endpoint_n_rel_mean"]),float(r["iterations_mean"])])
    rows=display("S2.sec7")
    for batch,methods,group in [("full_rank1",["baseline","poly","rank_fno"],rows[:3]),("confirm_full",["baseline","refined","rank_fno"],rows[3:])]:
        rr={r["method"]:r for r in data(batch)}
        for row,k in zip(group,methods,strict=True):
            compare(row[2:],nums(rr[k],"paired_tmm paired_network_inputs paired_s all_s"))
    rr={(r["rep"],r["method"]):r for r in data("repeat108")}
    for row,k in zip(display("S2.sec8"),["baseline","secant","refined","poly","rank_fno"],strict=True):
        first,second=rr["0",k],rr["1",k]
        compare(row[1:],[float(first["paired_s"]),float(second["paired_s"])]+nums(first,"paired_tmm paired_network_inputs")+
                [1e5*float(first[x]) for x in ["mean_u","mean_rel_j"]])
