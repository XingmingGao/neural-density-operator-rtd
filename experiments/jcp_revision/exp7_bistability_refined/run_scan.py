"""Figure 8 continuations. Run in a fresh directory; no training or tuning."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "work/fupeng_full_local_20261209/extensions/rtd_py"
BENCH = SRC.parent / "results/benchmark"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE.parent / "exp2_fno_ablation/training"))
import solver as S
import artifacts as A

EF, TOL = 0.023953, 1.e-6
MODELS = ("TMM", "FNO", "C")
PINS = {
    "conventional": "0f7870744c3a6af74054db559d149658d723b0e89e73225c18b5ae837fc51cbd",
    "conventional_reverse": "1cc6844779ebfe0d938f9b26bca2807c6f687f5fd49467f61c7b80477ec428dd",
    "fno": "66503c7a9360f43ebaf240b6c4de8de1936325b0bfa7be660a31b462a2704091",
    "fno_reverse": "0265f5be79ec3b778a60e7b8152c5d61668f0968b06aeab03aad94ce6bffac04",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--step-mv", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "full":
        gate = json.loads((out.parent/"smoke"/"complete.json").read_text("utf8"))
        assert gate["mode"]=="smoke" and gate["step_mV"]==args.step_mv and gate["driver_sha256"]==A.sha(Path(__file__))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dev = S.Device(bcxs=1)
    f0 = S.contact_density(dev, EF)
    nx = dev.doping(f0)
    cpath = A.OUT/"C/best.pt"
    registry = json.loads((HERE.parent/"exp2_multiseed_final/training/registry/C_s50_val_total.json").read_text())
    assert registry["status"]=="ready" and ROOT/registry["checkpoint"]==cpath and A.sha(cpath)==registry["sha256"]
    assert A.sha(SRC/"solver.py")=="d82b2d62af30b43f920ffeebe75c330765a8b06c3495c4d06be62ccd11269623"
    sur = {"FNO": A.load_variant("BASELINE"), "C": A.load_variant("C")}
    weights = {"C": A.sha(cpath), "FNO": A.sha(A.ORIGINAL_CHECKPOINT)}
    archive = {}
    for tag, sha in PINS.items():
        path = BENCH/(tag+".pkl")
        assert A.sha(path)==sha
        data = pickle.loads(path.read_bytes())
        rows = {10*int(r["idx"]):r for r in data if r["Ef"]==EF}
        assert sorted(rows)==list(range(0,351,10))
        assert all(r["converged"] and np.isclose(r["F0"], f0,rtol=1e-13,atol=0)
                   and abs(r["ub"]-mv/1000)<1e-14 for mv,r in rows.items())
        archive[tag]=rows
    t0=perf_counter()
    protocol=dict(mode=args.mode,step_mV=args.step_mv,Ef_internal=EF,Ef_eV=EF/S.EV,F0=float(f0),
                  tolerance_V=TOL,damping="first update 1, subsequent updates 0.5",caps={"TMM":2001,"FNO":20001,"C":20001},
                  contact_grid_nodes=dev.J+1,pytorch=str(torch.__version__),numpy=np.__version__,weights=weights,
                  coarse_archive=PINS,driver_sha256=A.sha(Path(__file__)),solver_sha256=A.sha(SRC/"solver.py"),
                  turning_point="forward endpoint is also the reverse starting state; no independent reseeding",
                  jump="unique abrupt crossing of J/Jp=0.5 in scan order; brackets at adjacent grid points; Jp=archived coarse TMM forward maximum")
    write_json(out/"protocol.json",protocol)
    fields=["model","grid","direction","bias_mV","J_raw","step_res_V","updates","ok","origin"]
    states={}
    with (out/"points.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        def emit(model,grid,direction,mv,node,origin):
            u,j,res,k,ok=node
            assert u.shape==(dev.J+1,) and abs(u[0])<1e-11 and abs(u[-1]+mv/1000*S.Q)<1e-11
            w.writerow(dict(model=model,grid=grid,direction=direction,bias_mV=mv,J_raw=j if ok else "",
                           step_res_V=res,updates=k,ok=int(ok),origin=origin))
            f.flush()
            states[f"{model}_{grid}_{direction}_{mv}"]=u.copy()
            if not ok:
                np.savez_compressed(out/"partial_states.npz",**states)
                raise RuntimeError(f"Unconverged {model}/{grid}/{direction}/{mv}; branch not advanced")

        def solve(model,mv,u0):
            v=-mv/1000*S.Q
            rr=S.gummel(dev,u0,v,EF,nx,tol=TOL,max_updates=protocol["caps"][model],
                        density_fn=None if model=="TMM" else lambda u:sur[model](u,f0))
            j=S.current_density(dev,rr.u,v,EF) if rr.converged else np.nan
            return rr.u,float(j),float(rr.residuals[-1]),rr.iterations,bool(rr.converged and np.isfinite(j) and rr.residuals[-1]<TOL)

        for model in MODELS:
            if model!="C":
                tag="conventional" if model=="TMM" else "fno"
                for dr,rr in (("forward",archive[tag]),("reverse",archive[tag+"_reverse"])):
                    for mv,r in sorted(rr.items()):
                        node=(r["u"],r["J"],r["residuals"][-1],r["iterations"],r["converged"])
                        if mv==260 and dr=="forward": anchor=node
                        emit(model,"coarse",dr,mv,node,"Figure 8 archive")
                if args.mode=="smoke":
                    replay=solve(model,270,anchor[0]+dev.bias_increment(.01))
                    np.testing.assert_allclose(replay[0],archive[tag][270]["u"],rtol=1e-9,atol=1e-10)
                    np.testing.assert_allclose(replay[1],archive[tag][270]["J"],rtol=1e-8,atol=1e-15)
            else:
                # C is not in the original Figure 8. Construct its own forward anchor.
                u=np.zeros(dev.J+1)
                stop=260 if args.mode=="smoke" else 350
                for mv in range(0,stop+1,10):
                    node=solve(model,mv,u if mv==0 else u+dev.bias_increment(.01))
                    emit(model,"coarse","forward",mv,node,"new coarse continuation")
                    if mv==260: anchor=node
                    u=node[0]
                if args.mode=="full":
                    # Original benchmark.py re-solves the initial 0.35 V reverse point.
                    for mv in range(350,-1,-10):
                        node=solve(model,mv,u if mv==350 else u+dev.bias_increment(-.01))
                        emit(model,"coarse","reverse",mv,node,"new coarse continuation")
                        u=node[0]
            ds=args.step_mv
            top=330 if args.mode=="full" else 260+2*ds
            node=anchor
            emit(model,"refined","forward",260,node,"converged forward anchor")
            for mv in range(260+ds,top+1,ds):
                node=solve(model,mv,node[0]+dev.bias_increment(ds/1000))
                emit(model,"refined","forward",mv,node,"continued")
            emit(model,"refined","reverse",top,node,"shared turn")
            for mv in range(top-ds,259,-ds):
                node=solve(model,mv,node[0]+dev.bias_increment(-ds/1000))
                emit(model,"refined","reverse",mv,node,"continued")
            print(model,"finished",args.mode,"elapsed",round(perf_counter()-t0,2),"s",flush=True)
    np.savez_compressed(out/"states.npz",**states)
    write_json(out/"complete.json",dict(protocol,elapsed_s=perf_counter()-t0,rows=len(states),points_sha256=A.sha(out/"points.csv"),states_sha256=A.sha(out/"states.npz")))


if __name__=="__main__":
    main()
