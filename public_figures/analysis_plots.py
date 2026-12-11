"""Published theory, mechanism, continuation, grid and modelled-cost drawing sections."""
from figure_io import OUT, table, read, relabel
from cost_label import relabel_cost
import matplotlib.pyplot as plt
import numpy as np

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


theory=read("theory.json")
th=theory["rows"]
jc=read("projected.json")
g=lambda k:np.array([o[k] for o in th])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axs[0]
series = [("gammaInf_0.5", r"$\|DT_{0.5}\|_\infty$", "#9c9c9c", "--"), ("gamma2_0.5", r"$\|DT_{0.5}\|_2$", "#606060", "-."),
          ("specrad_0.5", r"$\rho(DT_{0.5})$", "#257de0", "-"), ("specrad_1.0", r"$\rho(DT_{1})$", "#f47230", "-")]
for k, lab, c, ls in series:
    v = np.sort(g(k)); ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, ls=ls, label=lab)
ax.axvline(1.0, color="#404040", lw=0.8)
ax.set_xlim(0.2, 1.04*max(max(g(k)) for k, *_ in series)); ax.set_xlabel("value at the converged solution $U^\\star$"); ax.set_ylabel("fraction of conditions")
ax.legend(frameon=False, loc="lower right"); panel(ax, "(a)")
ax = axs[1]
for s in SURR:
    o = [x[s] for x in th if s in x]
    ax.loglog([x["pred2"] for x in o], [x["err2"] for x in o], MRK[s], ms=4, mfc=COL[s], mec="white", mew=0.5,
              color=COL[s], label=f"{NAME[s]} ({len(o)})", alpha=0.9)
values = [x[s][k] for x in th for s in SURR if s in x for k in ("pred2", "err2")]
lim = [min(values)/1.3, max(values)*1.3]; ax.plot(lim, lim, color="#404040", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r"first-order prediction $\|J_\star^{-1}(\hat r-q_e^2\hat\eta)\|_2$")
ax.set_ylabel(r"actual error $\|\hat U^\star-U^\star\|_2$"); ax.legend(frameon=False, loc="upper left"); panel(ax, "(b)")
fig.tight_layout(); relabel(fig); fig.tight_layout(); fig.savefig(OUT / "fig_theory_check.pdf"); plt.close(fig)

OFFLINE_TEST = {"mlp": 1.373e-3, "unet": 2.795e-3, "deeponet": 5.203e-3, "fno": 6.065e-4}   # paper Table 3
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax = axs[0]
for i, s in enumerate(SURR):
    a, b = OFFLINE_TEST[s], theory["eta"][s]
    ax.plot([i, i], [a, b], color="#c8c8c8", lw=1.2, zorder=1)
    ax.plot(i, a, marker="o", ms=6, mfc="white", mec=COL[s], mew=1.5, ls="none", zorder=2)
    ax.plot(i, b, marker=MRK[s], ms=6, mfc=COL[s], mec="white", mew=0.6, ls="none", zorder=3)
    ax.text(i + 0.12, np.sqrt(a * b), f"{b / a:.0f}$\\times$", fontsize=7.5, va="center", color="#404040")
ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels([NAME[s] for s in SURR], rotation=20)
ax.set_xlim(-0.4, 3.6); ax.set_ylim(ax.get_ylim()[0], 0.5); ax.set_ylabel("density RelL2")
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
ax.set_xticks(range(5)); ax.set_xticklabels(labs, rotation=20); ax.set_ylabel("spectral radius\n(fixed-point formula)")
ax.set_ylim(min(0.55, min(min(v) for v in data)-0.02), max(1.03, max(max(v) for v in data)+0.02)); panel(ax, "(b)")
ax = axs[2]
data = [np.array([x["slow_u0"] for x in jc])] + [np.array([x[s]["slow_err"] for x in jc if "slow_err" in x[s]]) for s in ["mlp", "fno", "unet"]]
labs = ["Conv.\nstart", "MLP", "FNO", "U-Net"]; cols = [COL["conv"], COL["mlp"], COL["fno"], COL["unet"]]
for i, (d, c) in enumerate(zip(data, cols)):
    ax.plot(i + rng.uniform(-0.18, 0.18, len(d)), d, ".", ms=2.5, color=c, alpha=0.7)
    ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="#202020", lw=1.2)
ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylim(-0.03, 1.04*max(max(v) for v in data))
ax.set_ylabel("slow-mode projection\n(norm ratio)"); panel(ax, "(c)")
fig.tight_layout(); relabel(fig); fig.tight_layout(); fig.savefig(OUT / "fig_mechanism.pdf"); plt.close(fig)

CS, CN = 63.9, 1.92  # ms per TMM density evaluation / FNO prediction (Table 6 of the paper)
rows = [  # label, mean TMM calls, mean NN calls, source
    ("Conventional ($\\alpha=1$, then 0.5)", 13.06, 0.0, "paper"),
    ("FNO-GD", 11.09, 6.48, "paper"), ("FNO-DC", 9.14, 9.06, "paper"), ("FNO-CC", 9.15, 10.00, "paper"),
    ("10-step FNO warm start", 9.93, 10.0, "paper"),
]
py=read("cost_calls.json")
rows += [("Undamped ($\\alpha=1$)", py["conv_a1"]["calls"], 0.0, "new"),
         ("Anderson, $m=3$", py["aa3"]["calls"], 0.0, "new"),
         ("FNO fixed point + Anderson", py["fnofp_aa3"]["calls"], py["fnofp_aa3"]["nn"], "new"),
         ("Pure FNO", 0.0, 36.41, "paper")]
t0 = 13.06 * CS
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
fig.tight_layout(); fig.savefig(OUT / "fig_acceleration.pdf"); plt.close(fig); relabel_cost(OUT/"fig_acceleration.pdf")


records = table("sweep_currents.csv")
def curve(tag, Ef):
    rr = sorted((r for r in records if r["tag"]==tag and float(r["ef"])==Ef), key=lambda r:int(r["idx"]))
    assert len(rr)==36
    return np.array([float(r["ub"]) for r in rr]), np.array([float(r["J"] or "nan") for r in rr])

Ef = EFS[0]
ub, Jcf = curve("conventional", Ef); _, Jcr = curve("conventional_reverse", Ef)
_, Jff = curve("fno", Ef); _, Jfr = curve("fno_reverse", Ef)
Jp = np.nanmax(Jcf)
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

