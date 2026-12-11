"""Synthetic only: include a failed reference and an absent same-seed comparator."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode=True
import aggregate as A
from domain import C,np
import domain as E


def csvrows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


class Accounting(unittest.TestCase):
    def test_unattempted_time(self):
        self.assertIsNone(A.sum_time({0:{"t_loop_s":2.},1:{}},[0,1]))
        self.assertIsNone(A.sum_time({},[]))
        self.assertEqual(A.reduction({},None,[]),(None,0))

    def test_end_to_end(self):
        grid=((0,0),(0,1),(1,13))
        ref={k:dict(converged=k!=(1,13),J=1.) for k in grid}
        with tempfile.TemporaryDirectory(prefix="synthetic_",dir=E.HERE) as temp, \
             patch.object(E,"OUT",Path(temp)),patch.object(C,"GRID",grid),patch.object(C,"references",return_value=ref):
            rows=[]
            def write(root,rule,tmm,base=False):
                for c,i in grid:
                    fail=tmm and (c,i)==(1,13)
                    u=np.ones(3)
                    steps=C.CAP[rule] if fail else 4 if base else 2
                    row=dict(rule=rule,c=c,i=i,status="budget" if fail else "converged",updates=steps,
                             calls=steps+int(not fail),endpoint_step_V=1 if fail else 1e-7,
                             t_loop_s=(100 if fail else 4) if tmm else 1,J_raw=1.,u_rel=0.,
                             neg_pre_nodes=1 if base else 0,neg_post_nodes=0)
                    if (c,i)!=(1,13):
                        row["e_J"]=0. if i else None
                    C.save(C.point_path(root,rule,c,i),row,u=u)
                    if not tmm:
                        C.writej(root/"rho"/rule/f"ef{c}_b{i:02}.json",dict(status="ok",source="mock",
                                 u_sha256=C.ahash(u),ad_status="smooth_transform",rho_map=.65,rho_paper_fixedpoint=.64))
            write(E.OUT/"full/TMM","aa_aitken",True)
            for seed in E.SEEDS:
                for v in E.VARIANTS:
                    first=None
                    for sel in E.SELECT:
                        name=E.label(v,seed,sel)
                        available=not (v=="BASELINE" and seed==50 and sel==E.SELECT[1])
                        r=dict(id=name,name=v,seed=seed,criterion=sel,status="ready" if available else "unavailable",
                               epoch_one_based=1,dataset_sha256="dataset",split_hashes={"test":"split"})
                        rows.append(r)
                        if not available:
                            continue
                        if first is None:
                            first=name
                            folder=E.OUT/"full"/name
                            for rule in C.RULES:
                                write(folder,rule,False,base=v=="BASELINE")
                            C.writej(folder/"offline.json",dict(test_states=2075,test_cases=171,split_sha256="split",
                                     dataset_sha256="dataset",density_rel_mean=.01,charge_error_mean=.02))
                        r["measured_as"]=first
            A.finish(rows)
            rr=csvrows(E.OUT/"seed_metrics.csv")
            z=next(x for x in rr if x["variant"]=="AC" and x["seed"]=="50" and x["criterion"]==E.SELECT[0])
            self.assertEqual((z["N"],z["eJ_N"],z["matched_step_N"]),("2","1","2"))
            self.assertEqual(tuple(map(float,(z["pair_speedup"],z["all144_cost_ratio"],z["reduction_pct"]))),(4.,36.,50.))
            missing=next(x for x in rr if x["variant"]=="AC" and x["seed"]=="50" and x["criterion"]==E.SELECT[1])
            self.assertEqual((missing["baseline_id"],missing["matched_step_N"],missing["reduction_pct"]),("","0",""))
            g=next(x for x in csvrows(E.OUT/"multiseed_summary.csv") if x["variant"]=="AC" and
                   x["selection"]==E.STUDY[E.SELECT[1]] and x["seed_cohort"]=="matched_three_way_seeds")
            self.assertEqual((g["seeds"],g["seed_N"]),("1,2","2"))
            self.assertEqual(C.readj(E.OUT/"COMPLETE.json")["unique_surrogates"],9)
            self.assertTrue(all(C.sha(E.OUT/p)==s for p,s in C.readj(E.OUT/"COMPLETE.json")["outputs"].items()))


if __name__=="__main__":
    unittest.main()
