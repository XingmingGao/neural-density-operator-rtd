"""Register immutable historical inputs; no GPU training or test evaluation."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from phase3_api import HERE,ROOT,V1,CRITERIA,entry_path
import artifacts as art
from protocol import atomic,MODEL
from train import read,load
import torch


def main():
    torch.set_num_threads(1)
    fact=read(HERE/"run01/protocol.json")["inherited"]
    old=V1/"run_seed50"
    roots=art.FROZEN/"extensions/results/seeds_hpc"
    original_hist=ROOT/"NEW/summit/data/models/FNO/history.json"
    train_source=art.FROZEN/"extensions/rtd_py/train_seeds.py"
    supplement=ROOT/"work/term_review_20261210/support/s1_legacy_en.tex"
    def rel(p):return p.relative_to(ROOT).as_posix()
    index=[]
    def put(name,seed,criterion,history,epoch,val,origin,path=None,reason=None):
        target=entry_path(name,seed,criterion)
        rec=dict(name=name,seed=seed,criterion=criterion,epoch_one_based=epoch,
                 history=rel(history),history_sha256=art.sha(history),val=val,origin=origin,
                 trained_epochs=1500,updates=112500,dataset_sha256=art.SHA[art.DATASET],
                 split_hashes=fact["split_hashes"])
        if path is not None:
            ck=load(path)
            if ck["model"]!=MODEL or ck["stats"]!=fact["stats"] or ck["input_names"]!=fact["input_names"]:
                raise ValueError(f"archive metadata mismatch {path}")
            rec.update(status="ready",checkpoint=rel(path),sha256=art.sha(path))
        else:
            rec.update(status="unavailable",reason=reason)
        # A completed C replay can independently establish a ready physical entry.
        if target.exists() and read(target)!=rec:
            if path is None and read(target)["status"]=="ready" and name=="C":
                return
            raise RuntimeError(f"conflicting manifest {target}")
        atomic(target,rec)
        index.append(rec)
    for seed in (50,1,2):
        folder=roots/f"fno_seed{seed}"
        history=original_hist if seed==50 else folder/"history.json"
        h=read(history)
        if len(h)!=1500 or [r["epoch"] for r in h]!=list(range(1500)):
            raise ValueError("incomplete archived history")
        for criterion in CRITERIA:
            metric="total" if criterion=="val_total" else "rel_n_phys"
            row=min(h,key=lambda r:r["val"][metric])
            path=art.ORIGINAL_CHECKPOINT if seed==50 else folder/f"best_{criterion}.pt"
            if seed==50 and criterion=="val_rel_n_phys":
                put("BASELINE",seed,criterion,history,row["epoch"]+1,row["val"],"main FNO history",
                    reason="No archived checkpoint identified for physical-selected epoch; never substitute val_total.")
                continue
            ck=load(path)
            if ck["best"]["epoch"]!=row["epoch"]:
                raise ValueError("checkpoint selection disagrees with full validation history")
            if seed!=50:
                summary=read(folder/"summary.json")
                if (ck["best"]["metric"]!=criterion or ck["best"]["score"]!=row["val"][metric]
                     or summary["seed"]!=seed or summary[criterion]["epoch"]!=row["epoch"]):
                    raise ValueError("supplemental identity mismatch")
            put("BASELINE",seed,criterion,history,row["epoch"]+1,row["val"],
                "original reported seed-50 baseline" if seed==50 else "S1.4 archived extra-seed baseline",path)
    history=old/"C/history.json"
    h=read(history)
    if len(h)!=1500 or h[:50]!=read(old/"pilot_C_0.01/history.json"):
        raise ValueError("missing original C pilot history")
    for criterion,k in CRITERIA.items():
        row=min(h,key=lambda r:r["val"][k])
        path=old/"C/best.pt" if criterion=="val_total" else None
        if path and (row["epoch"]!=354 or load(path)["best_epoch"]!=354 or art.sha(path)!=read(old/"C/published.json")["sha256"]):
            raise ValueError("published C checkpoint mismatch")
        put("C",50,criterion,history,row["epoch"],row["val"],"original full seed-50 C history",path,
            reason="No archived physical-best C weight; recovery requires verified trajectory, not just a history row.")
    artifact=lambda f:dict(path=rel(f),sha256=art.sha(f))
    atomic(HERE/"archive_inventory.json",dict(supplement=artifact(supplement),
           baseline_retraining_source=artifact(train_source),new_seeds_confirmed=[1,2],references=index,
           dataset=artifact(art.DATASET),offline_split="stored splits.test_idx; 2075 states / 171 cases",
           offline_selection="none; both selection rules use validation only",epoch_convention="one-based in registry"))
    for r in index: print(r["name"],r["seed"],r["criterion"],r["epoch_one_based"],r["status"])


if __name__=="__main__":main()
