"""Figures and numbers for the JCP version of the paper (paper_jcp/).

Writes paper_jcp/figures_new/*.pdf and paper_jcp/figures_new/numbers.json.
Palette: validated categorical slots (blue, orange, aqua, yellow) in fixed entity
order MLP, FNO, U-Net, DeepONet; conventional reference in neutral dark gray.
Every series also carries its own marker (contrast vs white < 3:1 for slots 2-4).
"""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

OUT = Path(__file__).resolve().parents[2] / "paper_jcp" / "figures_new"
OUT.mkdir(parents=True, exist_ok=True)
EV = 1.60218
EFS = [0.023953, 0.067097, 0.098348, 0.123456]
EF_EV = {e: e / EV for e in EFS}
COL = {"mlp": "#257de0", "fno": "#f47230", "unet": "#00b894", "deeponet": "#f2a600", "conv": "#404040"}
MRK = {"mlp": "o", "fno": "s", "unet": "^", "deeponet": "D", "conv": "o"}
NAME = {"mlp": "MLP", "fno": "FNO", "unet": "U-Net", "deeponet": "DeepONet", "conv": "Conventional"}
SURR = ["mlp", "fno", "unet", "deeponet"]
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": "#606060", "xtick.color": "#404040", "ytick.color": "#404040",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})
NUM = {}


def panel(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- theory check
th = pickle.load(open(C.RES / "theory_check.pkl", "rb"))
jc = pickle.load(open(C.RES / "jacobian_check.pkl", "rb"))
g = lambda k: np.array([o[k] for o in th])
NUM["contraction"] = {k: dict(median=float(np.median(g(k))), min=float(g(k).min()), max=float(g(k).max()),
                              frac_below_1=float(np.mean(g(k) < 1)))
                      for k in ["gammaInf_0.5", "gamma2_0.5", "specrad_0.5", "specrad_1.0", "condJ", "mb_rel"]}
i_max = int(np.argmax(g("condJ")))
NUM["condJ_argmax"] = dict(Ef_eV=th[i_max]["key"][0] / EV, Ub=th[i_max]["ub"], specrad=float(th[i_max]["specrad_0.5"]))
NUM["identity"] = {}
for s in SURR:
    o = [x[s] for x in th if s in x]
    gap = np.array([x["predgap2"] for x in o])
    c5 = np.array([x["cor5Inf"] for x in o]); e = np.array([x["errInf"] for x in o])
    fin = np.isfinite(c5)
    NUM["identity"][s] = dict(n=len(o), gap_median=float(np.median(gap)), gap_q90=float(np.quantile(gap, 0.9)),
                              eta_rel_fp_median=float(np.median([x["eta_rel"] for x in o])),
                              u_rel_median=float(np.median([x["u_rel"] for x in o])),
                              cor5_finite=float(fin.mean()), cor5_ratio_median=float(np.median(c5[fin] / e[fin])),
                              neg_pred_frac=float(np.mean([x["neg_pred"] < 0 for x in o])))

fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axs[0]
series = [("gammaInf_0.5", r"$\|DT_{0.5}\|_\infty$", "#9c9c9c", "--"), ("gamma2_0.5", r"$\|DT_{0.5}\|_2$", "#606060", "-."),
          ("specrad_0.5", r"$\rho(DT_{0.5})$", "#257de0", "-"), ("specrad_1.0", r"$\rho(DT_{1})$", "#f47230", "-")]
for k, lab, c, ls in series:
    v = np.sort(g(k)); ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, ls=ls, label=lab)
ax.axvline(1.0, color="#404040", lw=0.8)
ax.set_xlim(0.2, 2.0); ax.set_xlabel("value at the converged solution $U^\\star$"); ax.set_ylabel("fraction of conditions")
ax.legend(frameon=False, loc="lower right"); panel(ax, "(a)")
ax = axs[1]
for s in SURR:
    o = [x[s] for x in th if s in x]
    ax.loglog([x["pred2"] for x in o], [x["err2"] for x in o], MRK[s], ms=4, mfc=COL[s], mec="white", mew=0.5,
              color=COL[s], label=f"{NAME[s]} ({len(o)})", alpha=0.9)
lim = [1e-4, 3e0]; ax.plot(lim, lim, color="#404040", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r"identity prediction $\|J_\star^{-1}(\hat r-q_e^2\hat\eta)\|_2$")
ax.set_ylabel(r"actual error $\|\hat U^\star-U^\star\|_2$"); ax.legend(frameon=False, loc="upper left"); panel(ax, "(b)")
fig.tight_layout(); fig.savefig(OUT / "fig_theory_check.pdf"); plt.close(fig)

# ---------------------------------------------------------------- mechanism
OFFLINE_TEST = {"mlp": 1.373e-3, "unet": 2.795e-3, "deeponet": 5.203e-3, "fno": 6.065e-4}   # paper Table 3
NUM["shift_ratio"] = {s: NUM["identity"][s]["eta_rel_fp_median"] / OFFLINE_TEST[s] for s in SURR}
NUM["jacobian"] = {}
for s in SURR:
    je = np.array([x[s]["jac_err_star"] for x in jc])
    sr = np.array([x[s]["specrad_sur"] for x in jc if "specrad_sur" in x[s]])
    sl = np.array([x[s]["slow_err"] for x in jc if "slow_err" in x[s]])
    NUM["jacobian"][s] = dict(jac_err_median=float(np.median(je)), specrad_median=float(np.median(sr)),
                              specrad_min=float(sr.min()), specrad_max=float(sr.max()),
                              frac_specrad_ge1=float(np.mean(sr >= 1)), slow_frac_median=float(np.median(sl)))
NUM["slow_conv_start_median"] = float(np.median([x["slow_u0"] for x in jc]))
NUM["n_slow_median"] = float(np.median([x["n_slow"] for x in jc]))

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax = axs[0]
for i, s in enumerate(SURR):
    a, b = OFFLINE_TEST[s], NUM["identity"][s]["eta_rel_fp_median"]
    ax.plot([i, i], [a, b], color="#c8c8c8", lw=1.2, zorder=1)
    ax.plot(i, a, marker="o", ms=6, mfc="white", mec=COL[s], mew=1.5, ls="none", zorder=2)
    ax.plot(i, b, marker=MRK[s], ms=6, mfc=COL[s], mec="white", mew=0.6, ls="none", zorder=3)
    ax.text(i + 0.12, np.sqrt(a * b), f"{b / a:.0f}$\\times$", fontsize=7.5, va="center", color="#404040")
ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([NAME[s] for s in SURR], rotation=20)
ax.set_xlim(-0.4, 3.6); ax.set_ylabel("density RelL2")
ax.plot([], [], "o", mfc="white", mec="#606060", label="offline test set")
ax.plot([], [], "o", mfc="#606060", mec="white", label=r"at own fixed point $\hat U^\star$")
ax.legend(frameon=False, loc="upper left", fontsize=7); panel(ax, "(a)")
ax = axs[1]
data = [np.array([o["specrad_0.5"] for o in th])] + [np.array([x[s]["specrad_sur"] for x in jc if "specrad_sur" in x[s]]) for s in SURR]
labs = ["Conv."] + [NAME[s] for s in SURR]; cols = [COL["conv"]] + [COL[s] for s in SURR]
rng = np.random.default_rng(0)
for i, (d, c) in enumerate(zip(data, cols)):
    ax.plot(i + rng.uniform(-0.18, 0.18, len(d)), d, ".", ms=2.5, color=c, alpha=0.7)
    ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="#202020", lw=1.2)
ax.axhline(1.0, color="#404040", lw=0.8, ls="--")
ax.set_xticks(range(5)); ax.set_xticklabels(labs, rotation=20); ax.set_ylabel(r"spectral radius at the fixed point")
ax.set_ylim(0.55, 1.03); panel(ax, "(b)")
ax = axs[2]
data = [np.array([x["slow_u0"] for x in jc])] + [np.array([x[s]["slow_err"] for x in jc if "slow_err" in x[s]]) for s in ["mlp", "fno", "unet"]]
labs = ["Conv.\nstart", "MLP", "FNO", "U-Net"]; cols = [COL["conv"], COL["mlp"], COL["fno"], COL["unet"]]
for i, (d, c) in enumerate(zip(data, cols)):
    ax.plot(i + rng.uniform(-0.18, 0.18, len(d)), d, ".", ms=2.5, color=c, alpha=0.7)
    ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="#202020", lw=1.2)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylim(0, 1.02)
ax.set_ylabel("fraction of initial error\nin slow modes ($|\\lambda|>0.7$)"); panel(ax, "(c)")
fig.tight_layout(); fig.savefig(OUT / "fig_mechanism.pdf"); plt.close(fig)

# ---------------------------------------------------------------- acceleration
CS, CN = 63.9, 1.92  # ms per TMM density evaluation / FNO prediction (Table 6 of the paper)
rows = [  # label, mean TMM calls, mean NN calls, source
    ("Conventional ($\\alpha=1$, then 0.5)", 13.06, 0.0, "paper"),
    ("FNO-GD", 11.09, 6.48, "paper"), ("FNO-DC", 9.14, 9.06, "paper"), ("FNO-CC", 9.15, 10.00, "paper"),
    ("10-step FNO warm start", 9.93, 10.0, "paper"),
]
py = {}
for tag in ["conv_a05", "conv_a1", "aa3", "aa5", "ctrl10", "fnofp_a05", "fnofp_a1", "fnofp_aa3"]:
    recs = [r for r in C.load("h_" + tag) if r["converged"]]
    py[tag] = dict(n=len(recs), calls=float(np.mean([r["calls"] for r in recs])), nn=float(np.mean([r["nn"] for r in recs])),
                   u_rel_vs_conv=float(np.median([C.rel(r["u"], q["u"]) for r in recs
                                                  for q in [{C.key(x): x for x in C.load("h_conv_a05")}[C.key(r)]]])))
NUM["acceleration_python"] = py
rows += [("Undamped ($\\alpha=1$)", py["conv_a1"]["calls"], 0.0, "new"),
         ("Anderson, $m=3$", py["aa3"]["calls"], 0.0, "new"),
         ("FNO fixed point + Anderson", py["fnofp_aa3"]["calls"], py["fnofp_aa3"]["nn"], "new"),
         ("Pure FNO", 0.0, 36.41, "paper")]
t0 = 13.06 * CS
NUM["cost_model"] = {r[0]: dict(tmm=r[1], nn=r[2], t_ms=r[1] * CS + r[2] * CN, speedup=t0 / (r[1] * CS + r[2] * CN)) for r in rows}
fig, ax = plt.subplots(figsize=(6.6, 3.1))
y = np.arange(len(rows))[::-1]
for yi, (lab, s, n, src) in zip(y, rows):
    ax.barh(yi, s * CS, height=0.62, color="#257de0", edgecolor="white", linewidth=1.0)
    ax.barh(yi, n * CN, left=s * CS, height=0.62, color="#f47230", edgecolor="white", linewidth=1.0)
    ax.text(s * CS + n * CN + 12, yi, f"{t0 / (s * CS + n * CN):.2f}$\\times$", va="center", fontsize=7.5, color="#202020")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel("modelled self-consistent-loop time per condition (ms)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#257de0", label="TMM density evaluations"), Patch(color="#f47230", label="FNO predictions")],
          frameon=False, loc="lower right"); ax.set_xlim(0, 950); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(OUT / "fig_acceleration.pdf"); plt.close(fig)

# ---------------------------------------------------------------- bistability
def curve(tag, Ef):
    d = {r["idx"]: r for r in C.load(tag) if r["Ef"] == Ef}
    idx = sorted(d)
    return np.array([d[i]["ub"] for i in idx]), np.array([d[i]["J"] if d[i].get("converged") else np.nan for i in idx])


Ef = EFS[0]
ub, Jcf = curve("conventional", Ef); _, Jcr = curve("conventional_reverse", Ef)
_, Jff = curve("fno", Ef); _, Jfr = curve("fno_reverse", Ef)
Jp = np.nanmax(Jcf)
NUM["bistability"] = dict(Ef_eV=Ef / EV, Ub=[0.29, 0.30],
                          conv_fwd=[float(Jcf[29] / Jp), float(Jcf[30] / Jp)], conv_rev=[float(Jcr[29] / Jp), float(Jcr[30] / Jp)],
                          fno_fwd=[float(Jff[29] / Jp), float(Jff[30] / Jp)], fno_rev=[float(Jfr[29] / Jp), float(Jfr[30] / Jp)])
f = {C.key(r): r for r in C.load("conventional")}; rv = {C.key(r): r for r in C.load("conventional_reverse")}
du = [C.rel(rv[k]["u"], f[k]["u"]) for k in rv if rv[k].get("converged") and f[k].get("converged")]
NUM["bistability"]["conv_fwd_rev_u_rel_median"] = float(np.median(du))
NUM["bistability"]["n_pairs_diff_gt_1e-3"] = int(np.sum(np.array(du) > 1e-3))
s = C.summarize(C.paired("fno_reverse", ref_tag="conventional_reverse"))
NUM["bistability"]["fno_rev_vs_conv_rev"] = {k: float(v) for k, v in s.items()}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
for ax, sl in zip(axs, [slice(0, 36), slice(22, 36)]):
    ax.plot(ub[sl], Jcf[sl] / Jp, "-", color=COL["conv"], label="Conventional, forward")
    ax.plot(ub[sl], Jcr[sl] / Jp, "--", color=COL["conv"], label="Conventional, reverse")
    ax.plot(ub[sl], Jff[sl] / Jp, "s", ms=4.5, mfc=COL["fno"], mec="white", mew=0.5, color=COL["fno"], label="FNO, forward")
    ax.plot(ub[sl], Jfr[sl] / Jp, "s", ms=6.5, mfc="none", mec=COL["fno"], mew=1.0, label="FNO, reverse")
    ax.set_xlabel(r"bias $U_b$ (V)"); ax.set_ylabel(r"$J/J_p$")
axs[0].legend(frameon=False, loc="upper left"); panel(axs[0], "(a)"); panel(axs[1], "(b)")
axs[1].axvspan(0.285, 0.305, color="#eeeeee", zorder=0)
fig.tight_layout(); fig.savefig(OUT / "fig_bistability.pdf"); plt.close(fig)

# ---------------------------------------------------------------- grid transfer
NUM["grid_transfer"] = {}
for t in ["fno_dx2", "unet_dx2"]:
    recs = C.load(t); s = C.summarize(C.paired(t, ref_tag="conventional_dx2"))
    NUM["grid_transfer"][t] = dict(conv=int(sum(r.get("converged", False) for r in recs)), **{k: float(v) for k, v in s.items()})
c1 = {C.key(r): r for r in C.load("conventional")}; c2 = {C.key(r): r for r in C.load("conventional_dx2")}
d = [abs(c1[k]["J"] - c2[k]["J"]) / abs(c2[k]["J"]) for k in c1 if k[1] > 0 and c1[k].get("converged")]
NUM["grid_transfer"]["disc_J_diff_mean"] = float(np.mean(d)); NUM["grid_transfer"]["disc_J_diff_max"] = float(np.max(d))
NUM["grid_transfer"]["conv_dx2_calls"] = float(np.mean([r["calls"] for r in C.load("conventional_dx2") if r.get("converged")]))
NUM["grid_transfer"]["fno_dx2_iters"] = float(np.mean([r["iterations"] for r in C.load("fno_dx2") if r.get("converged")]))
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
for ax, Ef in zip(axs, EFS):
    ub2, J2 = curve("conventional_dx2", Ef); _, Jf2 = curve("fno_dx2", Ef); ub1, J1 = curve("conventional", Ef)
    p = np.nanmax(J2)
    ax.plot(ub1, J1 / p, ":", color="#9c9c9c", lw=1.2, label="Conventional, 1 nm")
    ax.plot(ub2, J2 / p, "-", color=COL["conv"], label="Conventional, 0.5 nm")
    ax.plot(ub2, Jf2 / p, "s", ms=3.5, mfc=COL["fno"], mec="white", mew=0.4, label="FNO zero-shot, 0.5 nm")
    ax.set_title(f"$E_f={EF_EV[Ef]:.4f}$ eV", fontsize=8); ax.set_xlabel(r"$U_b$ (V)")
axs[0].set_ylabel(r"$J/J_p$ (0.5 nm reference)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT / "fig_grid_transfer.pdf"); plt.close(fig)

# ---------------------------------------------------------------- figures of merit, seeds, pure surrogates
def fom(tag, Ef, ref=None):
    ub, J = curve(tag, Ef)
    if np.isnan(J[1:]).sum() > 1 or np.all(np.isnan(J[1:])):   # one isolated failure is skipped
        return None
    ip = int(np.nanargmax(J[1:]) + 1); iv = ip + int(np.nanargmin(J[ip:]))
    return dict(Vp=float(ub[ip]), Jp=float(J[ip]), PVCR=float(J[ip] / J[iv]), Vv=float(ub[iv]))


NUM["fom"] = {}
for Ef in EFS:
    r = fom("conventional", Ef)
    row = dict(ref=r)
    for t in ["fno", "mlp"]:
        q = fom(t, Ef)
        row[t] = None if (q is None or r is None) else dict(dVp=q["Vp"] - r["Vp"], dJp=q["Jp"] / r["Jp"] - 1, dPVCR=q["PVCR"] / r["PVCR"] - 1)
    NUM["fom"][f"{Ef / EV:.4f}"] = row
NUM["pure_python"] = {}
for t in SURR:
    recs = C.load(t); s = C.summarize(C.paired(t))
    NUM["pure_python"][t] = dict(conv=int(sum(r.get("converged", False) for r in recs)), **{k: float(v) for k, v in s.items()})
NUM["seeds"] = {}
for m, root in (("mlp", "seeds"), ("fno", "seeds_hpc")):
    for sd in (1, 2, 3):
        summ = json.load(open(C.RES / root / f"{m}_seed{sd}" / "summary.json"))
        for k in ("val_total", "val_rel_n_phys"):
            tag = f"{m}_s{sd}_{k}"; recs = C.load(tag); s = C.summarize(C.paired(tag))
            NUM["seeds"][tag] = dict(test_rel_n=summ[k]["test"]["rel_n_phys"], val_total=summ[k]["val"]["total"],
                                     conv=int(sum(r.get("converged", False) for r in recs)),
                                     u_rel=float(s["u_rel"]), J_rel=float(s["J_rel"]), n_rel=float(s["n_rel"]))
NUM["dagger"] = {}
for t in ["dagger_mlp_r0", "dagger_mlp_r1", "dagger_mlp_r1c", "dagger_fno_r0", "dagger_fno_r1", "dagger_fno_r1_last"]:
    recs = C.load(t); s = C.summarize(C.paired(t))
    NUM["dagger"][t] = dict(conv=int(sum(r.get("converged", False) for r in recs)), u_rel=float(s["u_rel"]),
                            u_rel_med=float(s["u_rel_med"]), J_rel=float(s["J_rel"]), iters=float(s["iters"]))
json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1, default=float)
print("ok", sorted(p.name for p in OUT.iterdir()))
