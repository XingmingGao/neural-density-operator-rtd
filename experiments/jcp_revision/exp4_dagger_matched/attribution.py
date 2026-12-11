"""Describe actual presentation counts and conventional residuals in each training arm."""
import argparse
from shared import *
activate()
import numpy as np
import solver as S
from train_matched import schedule


def main(out):
    d,x,g=load_inputs();dev=S.Device()
    idx=d["splits"]["train_idx"]
    U=np.vstack([d["u"][idx].numpy(),x["U"]])
    N=np.vstack([d["n"][idx].numpy(),x["N"]])
    NX=np.vstack([d["NX"][idx].numpy(),np.stack([dev.doping(f) for f in x["F0"]])])
    r=np.array([np.abs(S.newton_direction(dev,u,n,nx)[0]).max()/(2*S.Q) for u,n,nx in zip(U,N,NX)])
    assert np.isfinite(r).all() and len(r)==15855
    near=np.array(sorted(v for s in g.values() for j,v in s.items() if max(s)-j<=2))
    assert len(near)==1093
    pools={"original":np.arange(9565),"aggregated":np.arange(9565,len(r)),"near":near+9565}
    q10=float(np.quantile(r[:9565],.1))
    desc=[dict(pool=name,states=len(ix),p10_V=float(np.quantile(r[ix],.1)),median_V=float(np.median(r[ix])),
               p90_V=float(np.quantile(r[ix],.9)),within_1e6=int((r[ix]<1e-6).sum())) for name,ix in pools.items()]
    csvout(out/"pool_residuals.csv",desc)
    rr=[]
    for arm in ARMS:
        batches,_=schedule(arm,near)
        counts=np.bincount(batches.ravel(),minlength=len(r))
        oo=np.arange(len(r))<9565
        rr.append(dict(arm=arm,draws=int(counts.sum()),original_draws=int(counts[oo].sum()),
                       added_draws=int(counts[~oo].sum()),original_lowest_decile_threshold_V=q10,
                       original_lowest_decile_draws=int(counts[oo&(r<=q10)].sum()),
                       original_within_1e6_draws=int(counts[oo&(r<1e-6)].sum()),
                       all_within_1e6_draws=int(counts[r<1e-6].sum()),
                       mean_halfstep_residual_V=float(counts@r/counts.sum())))
    csvout(out/"batch_composition.csv",rr)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=HERE/"run01");main(ap.parse_args().out)
