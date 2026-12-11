"""Print every number quoted in extensions/REPORT.md from the stored result files."""
import glob, json, os, pickle
import numpy as np
import common as C

R = C.RES


def bench(tag, ref="conventional"):
    recs = C.load(tag)
    ok = sum(r.get("converged", False) for r in recs)
    s = C.summarize(C.paired(tag, ref_tag=ref))
    return ok, len(recs), s


print("== closed loop (Python reproduction)")
for t in ["conventional", "mlp", "fno", "unet", "deeponet"]:
    ok, n, s = bench(t)
    print(f"{t:14s} conv {ok}/{n}  u_rel {s['u_rel']:.2e} (med {s['u_rel_med']:.2e})  n_rel {s['n_rel']:.2e} "
          f"J_rel {s['J_rel']:.2e} iters {s['iters']:.1f} loopspeedup {s['loop_speedup']:.2f}")

print("== hybrids / classical baselines (cost model 63.9 ms TMM + 1.92 ms NN)")
base = {C.key(r): r for r in C.load("h_conv_a05")}
for f in sorted(glob.glob(str(R / "benchmark" / "h_*.pkl"))):
    tag = os.path.basename(f)[:-4]
    recs = C.load(tag)
    ok = [r for r in recs if r["converged"]]
    common = [r for r in ok if base[C.key(r)]["converged"]]
    sp = sum(base[C.key(r)]["t_model"] for r in common) / sum(r["t_model"] for r in common)
    err = np.median([C.rel(r["u"], base[C.key(r)]["u"]) for r in common])
    print(f"{tag:16s} conv {len(ok)}/{len(recs)} calls {np.mean([r['calls'] for r in ok]):.2f} "
          f"nn {np.mean([r['nn'] for r in ok]):.1f} model-speedup vs paper conv {sp:.2f} med u diff {err:.1e}")

print("== theory check")
th = pickle.load(open(R / "theory_check.pkl", "rb"))
a = lambda k: np.array([o[k] for o in th])
for k in ["gammaInf_0.5", "gamma2_0.5", "specrad_0.5", "specrad_1.0", "kappaInf", "mb_rel"]:
    v = a(k); print(f"{k:14s} median {np.median(v):.3g} min {v.min():.3g} max {v.max():.3g} frac<1 {np.mean(v<1):.2f}")
for s in ["mlp", "fno", "unet", "deeponet"]:
    o = [x[s] for x in th if s in x]
    g = np.array([x["predgap2"] for x in o]); er = np.array([x["eta_rel"] for x in o])
    c5 = np.array([x["cor5Inf"] for x in o]); e = np.array([x["errInf"] for x in o])
    print(f"{s:9s} n={len(o)} identity gap median {np.median(g):.3%} 90% {np.quantile(g,.9):.2%} | "
          f"density err at own fixed point median {np.median(er):.2e} | Cor5inf finite {np.isfinite(c5).mean():.2f} "
          f"ratio bound/err med {np.median(c5[np.isfinite(c5)]/e[np.isfinite(c5)]):.3g} | "
          f"neg pred frac {np.mean([x['neg_pred']<0 for x in o]):.2f}")

print("== surrogate Jacobians / slow modes")
jc = pickle.load(open(R / "jacobian_check.pkl", "rb"))
print("conv warm start slow fraction median", np.median([x["slow_u0"] for x in jc]), "n_slow med",
      np.median([x["n_slow"] for x in jc]))
for s in ["mlp", "fno", "unet", "deeponet"]:
    je = np.array([x[s]["jac_err_star"] for x in jc])
    sr = np.array([x[s]["specrad_sur"] for x in jc if "specrad_sur" in x[s]])
    sl = np.array([x[s]["slow_err"] for x in jc if "slow_err" in x[s]])
    print(f"{s:9s} rel Jac err med {np.median(je):.2f}  specrad sur med {np.median(sr):.4f} max {sr.max():.4f}"
          f"  slow frac of fixed-point err med {np.median(sl):.2f}")

print("== seeds (MLP trained on this Mac CPU; FNO trained on Imperial CX3 L40S GPUs)")
for f in sorted(glob.glob(str(R / "seeds" / "mlp_*" / "summary.json")) + glob.glob(str(R / "seeds_hpc" / "fno_*" / "summary.json"))):
    d = json.load(open(f))
    for k in ("val_total", "val_rel_n_phys"):
        tag = f"{d['model']}_s{d['seed']}_{k}"
        line = f"{tag:24s} ep {d[k]['epoch']} val_total {d[k]['val']['total']:.3e} test rel_n {d[k]['test']['rel_n_phys']:.3e}"
        if os.path.exists(R / "benchmark" / f"{tag}.pkl"):
            ok, n, s = bench(tag)
            line += f" | closed loop conv {ok}/{n} u_rel {s['u_rel']:.2e} J_rel {s['J_rel']:.2e}"
        print(line)

print("== grid transfer 0.5 nm (zero shot)")
for t in ["fno_dx2", "unet_dx2"]:
    ok, n, s = bench(t, "conventional_dx2")
    print(f"{t:10s} conv {ok}/{n} u_rel {s['u_rel']:.2e} n_rel {s['n_rel']:.2e} J_rel {s['J_rel']:.2e} loop speedup {s['loop_speedup']:.2f}")
c1 = {C.key(r): r for r in C.load("conventional")}; c2 = {C.key(r): r for r in C.load("conventional_dx2")}
d = [abs(c1[k]["J"] - c2[k]["J"]) / abs(c2[k]["J"]) for k in c1 if k[1] > 0 and c1[k].get("converged")]
print("discretization J diff 1 nm vs 0.5 nm: mean", np.mean(d), "max", np.max(d))

for t in ["conventional_reverse", "fno_reverse"]:
    if os.path.exists(R / "benchmark" / f"{t}.pkl"):
        fwd = t.replace("_reverse", "")
        ok, n, s = bench(t, fwd)
        print(f"{t} conv {ok}/{n} vs forward: u_rel {s['u_rel']:.2e} max-J_rel see analysis; J_rel mean {s['J_rel']:.2e}")

for f in sorted(glob.glob(str(R / "benchmark" / "dagger_*.pkl"))):
    t = os.path.basename(f)[:-4]
    ok, n, s = bench(t)
    print(f"{t:18s} conv {ok}/{n} u_rel {s['u_rel']:.2e} (med {s['u_rel_med']:.2e}) n_rel {s['n_rel']:.2e} J_rel {s['J_rel']:.2e} iters {s['iters']:.1f}")
