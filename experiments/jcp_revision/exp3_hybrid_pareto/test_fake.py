"""Tiny deterministic arrays only. No solver import, real density or checkpoint."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
import numpy as np
from engine import A, B, ORIGINAL, fixed_family, original, project, slow_projector
from report import report, summarize

sys.path.insert(0,str(run.PROGRAM))
import run_ranked as R


class Device:
    J = 3
    A = np.array([-2.,-2.]),np.array([.1]),np.array([.1])

    def doping(self, f):
        return np.zeros(4)

    def bias_increment(self):
        return np.array([0.,0.,0.,-.01])


class Toy:
    Q, KT = 1.,1.

    @staticmethod
    def contact_density(dev,ef):
        return 1.

    @staticmethod
    def density(dev,u,vl,ef,return_nodes=False):
        n = np.ones(4)*(.02+vl*.1)
        return (n,[1]) if return_nodes else n

    @staticmethod
    def density_fixed_nodes(dev,u,vl,ef,nodes):
        return Toy.density(dev,u,vl,ef)

    @staticmethod
    def newton_direction(dev,u,n,nx):
        d = (u-n)[1:-1]
        return d, 2*d, None

    @staticmethod
    def apply_update(u,d,a):
        v = u.copy()
        v[1:-1] -= a*d
        return v

    @staticmethod
    def current_density(dev,u,vl,ef):
        return vl*(1+sum(u))


class Sur:
    def __init__(self):
        self.calls = 0

    def __call__(self,u,f):
        self.calls += len(np.atleast_2d(u))
        return np.ones_like(u)*(.0201+.1*u[...,-1:])


class Tests(unittest.TestCase):
    def setUp(self):
        mock = patch.object(R.M,"S",Toy,create=True)
        mock.start()
        self.addCleanup(mock.stop)

    def test_actual_ranked_retry(self):
        # Force a plateau: k=5 consumes a TMM call but no accepted update;
        # k=6 starts at the original start. Successful rank pays for calibration.
        starts = []
        class Scripted(R.M.Case):
            def direction(self,u,n):
                if self.tmm:
                    starts.append(u.copy())
                return np.full(2,.001), 0. if self.tmm==7 else 1.
        z = np.zeros(4)
        for method in ORIGINAL:
            starts.clear()
            sur = Sur()
            args = Device(),sur,0.,1.,z,2
            mem = [(z.copy(),np.zeros(4)),(z.copy()+.01,np.zeros(4))]
            with patch.object(R.M,"Case",Scripted):
                _,_,row = original(R,args,z,mem,method)
            self.assertEqual(row["tmm_loop"],7)
            self.assertEqual(row["fallback"],method!="baseline")
            self.assertEqual(row["tmm_steps"],6-int(method!="baseline"))
            self.assertEqual(row["fno_inputs"],3 if method=="rank_fno" else 0)
            if method!="baseline":
                np.testing.assert_array_equal(starts[-1],z)
        mem = [(z,None)]
        with patch.object(R.M,"Case",Scripted),patch.object(R.M,"LIMIT",3):
            u,_,row = original(R,args,z,mem,"poly")
        self.assertEqual(mem,[])
        self.assertEqual(row["status"],"budget")
        self.assertEqual(row["tmm_steps"],3)
        self.assertFalse(np.array_equal(u,starts[-1]))

    def test_failed_fno_has_no_corrections(self):
        args = Device(),Sur(),0.,1.,np.zeros(4),0.
        with patch.object(R.M,"LIMIT",1):
            group = list(fixed_family(R.M,lambda:R.M.Case(*args),np.zeros(4)))
        self.assertTrue(all(sw is None and r["tmm_loop"]==0 and r["status"]=="fno_budget" for _,sw,r in group))

    def test_stale_gate_refused(self):
        with tempfile.TemporaryDirectory(dir=run.HERE,prefix="fake_") as dest:
            batch = Path(dest)
            smoke = batch/"smoke"
            smoke.mkdir()
            with self.assertRaises(FileNotFoundError):
                run.verify_smoke(batch,{})
            csv = smoke/"cases.csv"
            csv.write_text("fake",encoding="utf8")
            run.save(smoke/"gate.json",dict(status="pass",mode="smoke",errors=[],hashes={"x":"1"},
                                          cases_sha256=run.sha(csv)))
            run.verify_smoke(batch,{"x":"1"})
            with self.assertRaises(ValueError):
                run.verify_smoke(batch,{"x":"2"})
            csv.write_text("changed",encoding="utf8")
            with self.assertRaises(ValueError):
                run.verify_smoke(batch,{"x":"1"})

    def test_oblique_projector(self):
        dev = Device()
        dev.A = np.ones(2),np.zeros(1),np.zeros(1)
        # Prescribe a nonnormal DT with eigenvalues .8 and .2, not a symmetric projector.
        dt = np.array([[.8,1.2],[0,.2]])
        dn = 2*(np.eye(2)-dt)-np.eye(2)
        class Linear(Toy):
            @staticmethod
            def density(dev,u,vl,ef,return_nodes=False):
                return np.zeros(4),[1]
            @staticmethod
            def density_fixed_nodes(dev,u,vl,ef,nodes):
                return np.r_[0,dn@u[1:-1],0]
        p,n = slow_projector(Linear,dev,dict(u=np.zeros(4),ub=0.,Ef=0.))
        self.assertEqual(n,1)
        self.assertAlmostEqual(project(p,np.array([0.,1.])),2.)
        self.assertTrue(np.isnan(project(p,np.zeros(2))))

    def test_three_point_fake_pipeline(self):
        dev = Device()
        points,make = run.scan(R,dev,Sur(),0,3,[*A,"fixed"])
        refs, arch, history = [],[],{}
        for i,items in points.items():
            n = Toy.density(dev,None,-i/100,R.M.EFS[0])
            u = np.r_[0,n[1:-1],-i/100]
            refs.append(dict(Ef=R.M.EFS[0],idx=i,ub=i/100,u=u,converged=True,
                             J=Toy.current_density(dev,u,-i/100,0),n_last=n))
            arch.append(dict(ok=True,u=u))
            for row,_,_,_ in items:
                history[0,i,row["method"]] = dict(tmm=row["tmm_loop"],ok=str(row["output_ok"]),
                    fallback=str(row["fallback"]),residual=row["loop_r"],fno_inputs=row["fno_inputs"])
        with tempfile.TemporaryDirectory(dir=run.HERE,prefix="fake_") as dest:
            out = Path(dest)
            with patch.dict(os.environ,MPLCONFIGDIR=str(out/"mpl-cache")):
                rows = list(run.diagnose(R.M,dev,make,points,refs,arch,history,out))
                self.assertEqual(run.check(rows,"smoke",.1),[])
                report(rows,out)
                from PIL import Image
                with Image.open(out/"exp3_pareto_plot.png") as im:
                    self.assertGreater(im.width,800)
                    self.assertLess(im.convert("L").getextrema()[0],128)
            for i in range(3):
                with np.load(out/f"e0_i{i:02d}.npz") as states:
                    for m in B:
                        np.testing.assert_array_equal(states["fixed_0_end"],states[m+"_switch"])
                    if i:
                        np.testing.assert_array_equal(states["fixed_0_start"],pure+dev.bias_increment())
                    pure = states["fixed_0_end"]
            stats = summarize(rows)
            self.assertEqual(stats[6]["certified"],0)
            self.assertNotIn("speedup_joint",stats[6])
            self.assertEqual(stats[6]["tmm_loop"],0)
            self.assertEqual(stats[6]["cert_tmm"],3)
            self.assertEqual(stats[9]["tmm_with_cert"],12)
            rows[-1]["switch_hash"] = "wrong"
            self.assertTrue(run.check(rows,"smoke",.1))


if __name__=="__main__":
    unittest.main()
