"""Small constructed fixtures only. Never read checkpoints, integrate, or train."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import core as C
import run
import spectra as D
import tables

np=C.np


class Tests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory(dir=C.HERE)
        self.addCleanup(td.cleanup)
        self.out=Path(td.name)

    def test_half_including_first_and_strict(self):
        s=NS(Q=1.,apply_update=lambda u,d,a:np.r_[u[0],u[1:-1]-a*d,u[-1]],
             newton_direction=lambda dev,u,n,nx:(u[1:-1]-1,None,None))
        old=[]
        def net(u,f0):
            old.append(u[1])
            return np.ones(3)
        u,m=C.solve(s,None,net,1,None,np.zeros(3),"half",None)
        self.assertEqual(old[:3],[0.,.5,.75])
        self.assertEqual(m["status"],"converged")
        self.assertEqual(m["calls"],m["updates"]+1)
        self.assertLess(abs(u[1]-1)/2,C.TOL)
        with patch.dict(C.CAP,half=2):
            u,m=C.solve(s,None,net,1,None,np.zeros(3),"half",None)
        self.assertEqual((m["status"],m["updates"],u[1]),("budget",2,.75))

    def test_aa_history_reset(self):
        s=NS(Q=1.,newton_direction=lambda dev,u,n,nx:(u[1:-1]-1,None,None))
        lens=[]
        def proposal(u,d,g,h):
            lens.append(len(h))
            return np.r_[u[0],u[1:-1]-d,u[-1]],[1]
        for k in range(2):
            u,r=C.solve(s,None,lambda u,f:np.ones(3),1,None,np.zeros(3),"aa_aitken",proposal)
        self.assertEqual(lens,[0,0])

    def test_density_ad_clamp_and_units(self):
        import torch
        torch.set_num_threads(1)
        class Net:
            stats=dict(u_mean=0.,u_std=2.)
            input_names=["u","other"]
            dtype=torch.float32
            def channels(self,u,f):
                return np.stack((u/2,np.full_like(u,f)))[None]
            def model(self,x):
                return x[:,0:1]*6
            def inverse(self,y):
                return torch.clamp_min(y,0)
            def __call__(self,u,f):
                return np.maximum(3*u,0)
            def raw_inverse_unclamped(self,u,f):
                return 3*u
        y,d,status=D.density_jac(Net(),np.array([0.,-.1,0.,.4,.1]),1,"baseline")
        np.testing.assert_allclose(d,np.diag([0,3,3]))
        self.assertEqual(status,"clamp_kink_subgradient")

    def test_full_map_derivative_at_nonroot(self):
        A=np.array([[-3.,.2],[.2,-4.]])
        M=np.array([[.5,.1],[-.2,.7]])
        beta,q=1.5,2.
        u=np.array([.3,.2])
        def pieces(x):
            n=2+M@x
            B=A-beta*np.diag(n)
            return n,np.linalg.solve(B,A@x+q*(n-.4))
        def step(x):
            return x-.5*pieces(x)[1]
        n,d=pieces(u)
        paper,actual=D.map_derivatives(A,beta,q,n,d,M)
        h=1e-6
        fd=np.column_stack([(step(u+e*h)-step(u-e*h))/(2*h) for e in np.eye(2)])
        np.testing.assert_allclose(actual,fd,atol=1e-9)
        self.assertGreater(np.linalg.norm(paper-actual,2),.01)
        root,exact=D.map_derivatives(A,beta,q,n,np.zeros_like(d),M)
        np.testing.assert_allclose(root,exact)

    def test_cache_identity_rejected(self):
        p=self.out/"cache.npz"
        mat=np.eye(134)
        C.save(p,dict(identity={"u":"wrong"},matrix_sha256=C.ahash(mat),origin="computed"),Dn=mat)
        with self.assertRaises(RuntimeError):
            D.checked(p,{"u":"right"})
        C.save(p,dict(identity={"u":"right"},matrix_sha256="wrong",origin="computed"),Dn=mat)
        with self.assertRaises(RuntimeError):
            D.checked(p,{"u":"right"})

    def test_provenance_and_resume(self):
        p=self.out/"version.json"
        C.bind(p,dict(seed=50))
        C.bind(p,dict(seed=50))
        with self.assertRaises(RuntimeError):
            C.bind(p,dict(seed=51))
        path=C.point_path(self.out,"half",0,0)
        C.save(path,dict(status="nonfinite",inherited_gap=False),u=np.zeros(3))
        dev=NS(J=2,doping=lambda f:None)
        s=NS(newton_direction=lambda *args:None)
        refs={(0,i):dict(F0=1,converged=True) for i in (0,1)}
        with patch.object(C,"RULES",("half",)):
            run.scan(self.out,[(0,0),(0,1)],refs,s,dev,None,lambda u,f:u)
        self.assertEqual(C.load(C.point_path(self.out,"half",0,1))[0]["status"],"not_reached")

    def test_denominators(self):
        import csv
        refs={k:dict(converged=(k!=(1,13))) for k in C.GRID}
        for v in C.MODELS:
            for rule in C.RULES:
                for c,i in C.GRID:
                    status="converged"
                    if v=="C" and (c,i)==(1,12):
                        status="nonfinite"
                    if v=="C" and c==1 and i>12:
                        status="not_reached"
                    r=dict(c=c,i=i,status=status,updates=2,t_loop_s=.1,calls=3)
                    if status=="converged" and refs[c,i]["converged"]:
                        r.update(u_rel=.1,e_J=.2 if i else None)
                    C.save(C.point_path(self.out/v/"full",rule,c,i),r)
        tables.report(self.out,refs)
        cover=C.readj(self.out/"coverage.json")
        self.assertEqual(cover["all8_common"],120)
        with (self.out/"accuracy_timing.csv").open() as f:
            rows=list(csv.DictReader(f))
        r=next(r for r in rows if r["variant"]=="baseline" and r["cohort"]=="all8_ref143")
        self.assertEqual((r["u_rel_N"],r["e_J_N"]),("120","116"))

    def test_conflict(self):
        with patch.object(C,"blockers",return_value=[99]):
            with self.assertRaises(RuntimeError):
                run.quiet()

    def test_unpublished_B_never_reaches_loader(self):
        import b_release
        with patch.object(b_release,"REV",self.out), patch.object(run,"module",side_effect=AssertionError("loader called")):
            with self.assertRaises(FileNotFoundError):
                run.deploy("B")


if __name__=="__main__":
    unittest.main(verbosity=2)
