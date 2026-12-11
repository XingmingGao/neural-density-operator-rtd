"""Re-evaluate the published fixed-point formula with the deployed density map."""
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("RTD_RUN", HERE.parents[1]/"fupeng_full_local_20261209"))
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(RUN/"extensions"/"rtd_py"))
import numpy as np
import jacobian_check as J
import common as C


def projected(sur, u, f0):
    import torch
    x=torch.as_tensor(sur.channels(u,f0),dtype=torch.float32)
    zero=torch.zeros(x.shape[-1]-2)
    def output(delta, raw=False):
        inputs=x.clone()
        inputs[0,0,1:-1]=x[0,0,1:-1]+delta/float(sur.stats["u_std"])
        y=sur.model(inputs)[0,0,:]
        if raw:
            return (torch.expm1(y*float(sur.stats["n_std"])+float(sur.stats["n_mean"]))*float(sur.stats["n_scale"]))[1:-1]
        return sur.inverse(y)[1:-1]
    raw=output(zero,True).detach().numpy()
    assert not np.any(raw==0), "nondifferentiable clipping threshold"
    assert np.array_equal(output(zero).detach().numpy(),sur(u,f0)[1:-1])
    mat=torch.autograd.functional.jacobian(output,zero,vectorize=True)
    direction=torch.cos(torch.arange(zero.numel(),dtype=zero.dtype))
    _,check=torch.autograd.functional.jvp(output,zero,direction)
    error=torch.linalg.vector_norm(mat@direction-check)/(torch.linalg.vector_norm(check)+1e-30)
    assert error.item()<1e-4 and (not np.any(raw<0) or torch.all(mat[raw<0]==0)), (error,raw.min())
    return mat.double().numpy()


def work(job):
    J.surrogate_jac=projected
    return J.one(job)


if __name__=="__main__":
    refs=[r for r in C.load("conventional") if r.get("converged")]
    learned={s:{C.key(r):r for r in C.load(s) if r.get("converged")} for s in J.SURR}
    jobs=[(r,{s:d.get(C.key(r)) for s,d in learned.items()}) for r in refs]
    with Pool(5) as pool:
        records=pool.map(work,jobs,chunksize=1)
    assert len(records)==143
    summary={}
    for s in J.SURR:
        rho=[r[s]["specrad_sur"] for r in records if "specrad_sur" in r[s]]
        summary[s]=dict(n=len(rho),relative_derivative_error=float(np.median([r[s]["jac_err_star"] for r in records])),
                        rho_median=float(np.median(rho)),rho_max=float(max(rho)),above_one=sum(v>1 for v in rho))
    with open(HERE/"projected.pkl","wb") as f: pickle.dump(records,f)
    (HERE/"projected.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)
