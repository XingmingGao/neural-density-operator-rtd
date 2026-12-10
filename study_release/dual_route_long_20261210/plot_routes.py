"""Redraw from the adjacent case table. No experiment code or network required."""
import csv
from math import fsum, isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BATCHES = ("aa_aitken", "confirm_full", "full_rank1")
INK, GRAY, GRAY_BAR = "#17232b", "#47545c", "#73818a"
COLORS = ("#077367", "#265d92")


def summaries():
    with (HERE/"route_cases.csv").open(encoding="utf8", newline="") as f:
        source = list(csv.DictReader(f))
    assert len(source) == 432 and {r["batch"] for r in source} == set(BATCHES)
    result = []
    for batch in BATCHES:
        rows = [r for r in source if r["batch"] == batch]
        assert len(rows) == len({(r["level"],r["bias_index"]) for r in rows}) == 144
        assert all(int(r["common"]) == int(r["baseline_ok"])*int(r["route_ok"]) for r in rows)
        paired = [r for r in rows if int(r["common"])]
        extra = [r for r in rows if not int(r["common"])]
        assert len(paired) == 143 and [(r["level"],r["bias_index"]) for r in extra] == [("1","13")]
        assert all(isfinite(float(r[c])) and float(r[c]) > 0
                   for r in rows for c in ("baseline_s","route_s"))
        for name, selected in [("common",paired),("extra",extra),("all",rows)]:
            b,a = (fsum(float(r[c]) for r in selected) for c in ("baseline_s","route_s"))
            errors = [float(r["current_rel_to_TMM"]) for r in selected if r["current_rel_to_TMM"]]
            assert len(errors) == (0 if name=="extra" else 139)
            result.append(dict(batch=batch, subset=name, n=len(selected),
                               baseline_ok=sum(int(r["baseline_ok"]) for r in selected),
                               route_ok=sum(int(r["route_ok"]) for r in selected),
                               baseline_s=b, route_s=a, time_ratio=b/a if name != "extra" else "",
                               baseline_tmm=sum(int(r["baseline_tmm"]) for r in selected),
                               route_tmm=sum(int(r["route_tmm"]) for r in selected),
                               current_pairs=len(errors), mean_current_rel=fsum(errors)/len(errors) if errors else ""))
    with (HERE/"route_denominators.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    return {(r["batch"],r["subset"]):r for r in result}


def figure(data):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                         "pdf.fonttype":42, "text.color":INK, "axes.labelcolor":GRAY})
    fig = plt.figure(figsize=(7.45,4.48), facecolor="white")
    titles = ("Density replacement", "Ranked initialization")
    routes = ("Pure FNO", "FNO-ranked start + TMM")
    for i, batch in enumerate(BATCHES[:2]):
        x = .032 + .502*i
        def text(y, label, **kw):
            return fig.text(x, y, label, va="top", **kw)
        text(.971, f"({'ab'[i]})  {titles[i]}", size=13, weight="bold")
        text(.909, ("FNO density throughout the solve" if i==0 else
                    "FNO selects the start; TMM solves"), color=GRAY, size=9)
        ratio = data[batch,"common"]["time_ratio"]
        fmt = ".1f" if i == 0 else ".2f"
        text(.815, f"{ratio:{fmt}}\N{MULTIPLICATION SIGN}", weight="bold", color=COLORS[i], size=19)
        fig.text(x+.136,.784,"on 143 joint successes", size=9, va="center")
        for subset, bottom, width, ticks in [
                ("common",.516,67,[0,20,40,60]), ("all",.177,267,[0,80,160,240])]:
            if subset == "all":
                text(.435, "All 144 attempts", weight="bold", size=10)
                fig.text(x+.197,.433,
                         f"({data[batch,'all']['time_ratio']:{fmt}}\N{MULTIPLICATION SIGN} time ratio)",
                         va="top", color=GRAY, size=8.5)
            ax = fig.add_axes((x,bottom,.433,.181))
            ax.set_xlim(0,width)
            ax.set_ylim(-.42,1.55)
            ax.set_yticks([])
            ax.set_xticks(ticks, labels=[f"{t} s" if t==ticks[-1] else str(t) for t in ticks])
            ax.tick_params(axis="x", length=2.2, width=.5, pad=2.4, labelsize=7.5, colors=GRAY)
            for sp in ("left","top","right"):
                ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#abb4ba")
            ax.spines["bottom"].set_linewidth(.55)
            for y, key, label, color in [(1,"baseline_s","TMM AA+Aitken",GRAY_BAR),
                                         (0,"route_s",routes[i],COLORS[i])]:
                value = data[batch,subset][key]
                ax.text(0,y+.15,label,va="bottom",size=8)
                ax.barh(y,value,height=.23,color=color)
                ax.text(value+.017*width,y,f"{value:.2f} s",va="center",size=8)
        text(.096, ("At 0.04188 eV and 0.13 V, FNO met its\nown stop; TMM exhausted its budget." if i==0 else
                    "At the same bias and Fermi level, both\nTMM solves exhausted their budgets."),
             size=8.2, color=GRAY, linespacing=1.26)
    fig.savefig(HERE/"route_comparison.pdf", metadata={"CreationDate":None, "ModDate":None})
    fig.savefig(HERE/"route_comparison.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    figure(summaries())
