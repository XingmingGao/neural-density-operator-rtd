"""Recalculate Table 1 without running a solver or loading a neural network."""
import argparse
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = {"mlp": "MLP", "fno": "FNO", "unet": "U-Net", "deeponet": "DeepONet"}
HASH = {
    "conventional": "0f7870744c3a6af74054db559d149658d723b0e89e73225c18b5ae837fc51cbd",
    "fno": "66503c7a9360f43ebaf240b6c4de8de1936325b0bfa7be660a31b462a2704091",
    "mlp": "2aa34521b4642362b2724ebd7c35d237cba11f1b869daefc5203b67bd06c2a37",
    "unet": "a703b0bb8b34c15d091ca0f4684dab22ba8d4162ae8d26b2954a7667d5c0770f",
    "deeponet": "076297013485905d54af5e0c15b0da6c4b01388cec6093d33c5fb7d707d288f6",
    "theory_check": "8870a90e7b8325eae38a458de2c32dc18d8ecf71a7816fe8f7a15d4fbdb21564",
}
GRID = {(e,i) for e in (.023953,.067097,.098348,.123456) for i in range(36)}
QUANTILES = (0,25,50,75,90,100)

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def records(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH[path.stem]:
        raise ValueError(f"Not the measured input: {path.name}")
    rows = pickle.loads(data)
    idx = {(round(r["Ef"],6),int(round(100*r["ub"])) if path.stem=="theory_check"
            else int(r["idx"])):r for r in rows}
    if len(idx)!=len(rows) or any(abs(i/100-r["ub"])>1e-12 for (_,i),r in idx.items()):
        raise ValueError(f"Duplicate or inconsistent condition: {path.name}")
    return idx

def from_benchmark(folder):
    base = records(folder/"conventional.pkl")
    theory = records(HERE.parent/"extensions/results/theory_check.pkl")
    assert set(base)==GRID and set(theory)=={k for k,r in base.items() if r["converged"]}
    rows = []
    for tag,name in MODELS.items():
        trial = records(folder/f"{tag}.pkl")
        assert trial.keys()==base.keys()
        for k in sorted(base):
            b,r = base[k],trial[k]
            ok,ref_ok = bool(r["converged"]),bool(b["converged"])
            row = dict(model=name,ef_internal=k[0],idx=k[1],bias_V=b["ub"],
                       model_stopped=int(ok),reference_stopped=int(ref_ok),
                       potential_rel_l2="",current_abs_rel="",vector_gap_pct="")
            paired = ok and ref_ok
            assert paired==(k in theory and tag in theory[k])
            if paired:
                delta = r["u"]-b["u"]
                rel = np.linalg.norm(delta)/np.linalg.norm(b["u"])
                o = theory[k][tag]
                np.testing.assert_allclose([rel,np.linalg.norm(delta[1:-1])],[o["u_rel"],o["err2"]],rtol=1e-12)
                row.update(potential_rel_l2=rel,vector_gap_pct=100*o["predgap2"])
                if k[1]:
                    row["current_abs_rel"] = abs(r["J"]/b["J"]-1)
            rows.append(row)
    return rows

def recalculate(rows):
    facts=[]
    assert len(rows)==len(MODELS)*len(GRID)
    for name in MODELS.values():
        part = [r for r in rows if r["model"]==name]
        assert len(part)==len(GRID) and {(float(r["ef_internal"]),int(r["idx"])) for r in part}==GRID
        paired,js=[],[]
        for r in part:
            ok,ref_ok=int(r["model_stopped"]),int(r["reference_stopped"])
            assert ok in (0,1) and ref_ok in (0,1) and abs(float(r["bias_V"])-int(r["idx"])/100)<1e-12
            assert (r["potential_rel_l2"]!="")==(r["vector_gap_pct"]!="")==bool(ok and ref_ok)
            assert (r["current_abs_rel"]!="")==bool(ok and ref_ok and int(r["idx"]))
            if ok and ref_ok:
                paired.append(r)
                if int(r["idx"]):
                    js.append(float(r["current_abs_rel"]))
        gaps=[float(r["vector_gap_pct"]) for r in paired]
        facts.append(dict(model=name,planned=len(part),converged=sum(int(r["model_stopped"]) for r in part),
                          paired=len(paired),current_n=len(js),
                          potential_rel_l2_mean=np.mean([float(r["potential_rel_l2"]) for r in paired]),
                          current_mean_pct=100*np.mean(js),
                          **{f"gap_{q}_pct":np.percentile(gaps,q) for q in QUANTILES}))
    return facts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,help="Original measured directory containing the five hash-pinned forward PKLs")
    p.add_argument("--write-cases",type=Path,help="Create a fresh per-case CSV from those PKLs")
    a=p.parse_args()
    if a.write_cases and not a.benchmark:
        p.error("--write-cases requires --benchmark")
    rows=from_benchmark(a.benchmark) if a.benchmark else read_csv(HERE/"cases.csv")
    facts=recalculate(rows)
    expected=read_csv(HERE/"model_facts.csv")
    assert len(expected)==len(facts)
    for fact,target in zip(facts,expected):
        assert fact.keys()==target.keys() and fact["model"]==target["model"]
        for col,v in fact.items():
            if col!="model":
                np.testing.assert_allclose(float(v),float(target[col]),rtol=1e-13,atol=0,equal_nan=False)
        print("{model}: {converged}/{planned} stopped; U n={paired}, mean={potential_rel_l2_mean:.8g}; "
              "J n={current_n}, mean={current_mean_pct:.8g}%".format(**fact))
    if a.write_cases:
        with a.write_cases.open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

if __name__=="__main__":
    main()
