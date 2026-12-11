"""Verify publications against validation histories. No inference or test metrics."""
import csv
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=HERE/"run01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    proto=read(OUT/"protocol.json")
    if read(OUT/"active.json")["status"]!="complete":
        raise RuntimeError("training has not completed")
    for name,h in proto["code"].items():
        if sha(HERE/name)!=h:
            raise RuntimeError("driver changed")
    jobs={}
    for name,seed in proto["method_order"]:
        key=f"{name}_s{seed}"
        done=read(OUT/key/"completed.json")
        hist=read(OUT/key/"history.json")
        if (done["total_epochs"]!=len(hist) or len(hist)!=1500 or done["updates_total"]!=112500
                or [r["epoch"] for r in hist]!=list(range(1,1501))):
            raise RuntimeError("incorrect budget")
        for path,h in done["published"].items():
            if sha(ROOT/path)!=h: raise RuntimeError("checkpoint mismatch")
        jobs[key]=dict(new_epochs=done["new_epochs"],total_epochs=1500,published_as=done["published_as"],
                       updates_new=done["new_epochs"]*75)
    rows=[]
    summaries={}
    for file in sorted((HERE/"registry").glob("*.json")):
        r=read(file)
        c=r["criterion"]
        h=read(ROOT/r["history"])
        if sha(ROOT/r["history"])!=r["history_sha256"] or len(h)!=1500:
            raise RuntimeError(f"stale history: {file}")
        archived=r["name"]=="BASELINE"
        key=("total" if archived else "base") if c=="val_total" else ("rel_n_phys" if archived else "rel_phys")
        expected=min(h,key=lambda q:q["val"][key])
        if expected["epoch"]+int(archived)!=r["epoch_one_based"] or r["val"]!=expected["val"]:
            raise RuntimeError("selector does not agree with first strict validation minimum")
        if r["status"]=="ready" and sha(ROOT/r["checkpoint"])!=r["sha256"]:
            raise RuntimeError("registry checksum mismatch")
        v=r["val"]
        rows.append(dict(name=r["name"],seed=r["seed"],criterion=c,status=r["status"],epoch_1=r["epoch_one_based"],
                         val_loss=v["total" if archived else "base"],val_physical_RelL2=v["rel_n_phys" if archived else "rel_phys"],
                         val_charge_MAE=v["charge_error" if archived else "charge"],trained_epochs=r["trained_epochs"],
                         origin=r["origin"],checkpoint=r.get("checkpoint",""),sha256=r.get("sha256",""),
                         note=r.get("reason","")))
        summaries[file.name]=sha(file)
    tmp=HERE/"training_selectors.csv.tmp"
    with tmp.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,HERE/"training_selectors.csv")
    report=dict(training_complete=True,phase="phase3_step1_training_only",jobs=jobs,
                new_epochs=sum(j["new_epochs"] for j in jobs.values()),new_updates=sum(j["updates_new"] for j in jobs.values()),
                verified_registry=summaries,ready=sum(r["status"]=="ready" for r in rows),
                unavailable=sum(r["status"]!="ready" for r in rows),selector_table_sha256=sha(HERE/"training_selectors.csv"),
                C50_replay=read(OUT/"C_s50/replay_verdict.json"),protocol_sha256=sha(OUT/"protocol.json"),
                scope="validation only; evaluator owns test, endpoints, spectrum and CPU timings")
    tmp=HERE/"handoff_complete.json.tmp"
    tmp.write_text(json.dumps(report,indent=2),encoding="utf8")
    os.replace(tmp,HERE/"handoff_complete.json")
    print({k:report[k] for k in ("ready","unavailable","new_epochs","new_updates","C50_replay")})
    for r in rows:
        print(r["name"],r["seed"],r["criterion"],r["epoch_1"],r["status"],r["val_physical_RelL2"])


if __name__=="__main__":main()
