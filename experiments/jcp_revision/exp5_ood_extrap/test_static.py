"""Synthetic fixtures only: no solver, predictor, checkpoint load or real solve."""
import csv
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import design as d
import report as rep
import run as cli
import worker as w

np=d.np


class DesignTests(unittest.TestCase):
    def test_equilibrium_roundoff_only(self):
        ref={(1,1,"TMM"):dict(ok=True,J=.003),(1,2,"FNO"):dict(ok=True,J=12.),
             (1,3,"TMM"):dict(ok=False,J=20.),(1,0,"TMM"):dict(ok=True,J=30.)}
        a=d.zero_current_band(ref)["atol_raw"]
        self.assertEqual(a,8*np.finfo(float).eps*.003)
        for raw in (0.,-1.07e-20,1.e-23,-a,a):
            self.assertTrue(d.equilibrium_current_ok(raw,a))
        for raw in (np.nextafter(a,np.inf),-2*a,float("inf"),float("nan"),None):
            self.assertFalse(d.equilibrium_current_ok(raw,a))

    def test_inventory_and_strata(self):
        g=d.grid()
        self.assertEqual(len(set(g)),112)
        self.assertEqual(len(d.SMOKE),3)
        for c in range(6):
            self.assertEqual([i for k,i in g if c==k],list(d.indices(c)))
        self.assertEqual(sum(d.stratum(c,i)=="bias_strict" for c,i in g),20)
        self.assertAlmostEqual(d.EFS[5]/d.EV,.17164,places=5)

    def test_complete_window_and_eligibility(self):
        y=np.interp(np.arange(46),[0,24,30,45],[0,9,1,3])
        self.assertEqual(d.landmarks(y),dict(peak=24,valley=30,status="ok",pvcr=9.))
        s=d.select(0,y)
        self.assertEqual(len(s),5)
        self.assertIn(36,s)
        self.assertIn(45,s)
        self.assertNotIn("observed_peak",sum(s.values(),[]))
        t=d.select(4,y[:36])
        for role in ("pre_peak","observed_peak","observed_post_peak_min","far_endpoint"):
            self.assertIn(role,sum(t.values(),[]))
        y[23]=np.nan
        self.assertEqual(d.landmarks(y)["status"],"incomplete_reference_window")
        self.assertEqual(d.landmarks(np.arange(36))["pvcr"],None)

    def test_cumulative_budget(self):
        self.assertEqual(cli.budget(dict(used_s=42),99999),42)
        ledger=dict(used_s=100,lease=dict(started_epoch=3,granted_s=1700))
        self.assertEqual(cli.budget(ledger,23),120)
        self.assertEqual(cli.budget(ledger,9000),1800)

    def test_guard_deadline(self):
        self.assertEqual(cli.subprocess_stage("does_not_exist",[],0,{}),124)


class Fixtures(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.out=Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=d.HERE)))
        for mod in (d,w,rep,cli):
            self.stack.enter_context(patch.object(mod,"OUT",self.out))
        self.p=w.Physics.__new__(w.Physics)
        self.p.dev=NS(J=4,bias_increment=lambda:np.array([0.,0.,0.,0.,-.01*d.EV]),
                      A=(np.full(3,2.),np.zeros(2),np.zeros(2)),doping=lambda f:np.zeros(5))
        self.p.f0={k:1. for k in range(6)}
        self.arc={(c,i,m):dict(ok=True,J=float(np.exp(-((i-22)/10)**2)),u=np.zeros(5))
                  for c in range(4) for i in range(36) for m in d.METHODS}
        self.p.arc=self.arc
        self.stack.enter_context(patch.object(rep,"archives",return_value=self.arc))

    def pair(self,c=0,i=36):
        u=np.array([0.,.2,.1,.4,-i/100*d.EV])
        uh=u+np.array([0.,.1,-.02,.03,0.])
        residual=np.array([.001,.002,-.001])
        nt=lambda v:2+.1*v
        nh=lambda v:nt(v)+.03
        self.p.s=NS(density=lambda dev,v,vl,ef,return_nodes=False:(nt(v),()) if return_nodes else nt(v),
                    density_fixed_nodes=lambda dev,v,vl,ef,nodes:nt(v),
                    newton_direction=lambda dev,v,n,nx:(None,residual+2*(v-u)[1:-1]+
                                                       d.EV**2*(n-nt(u))[1:-1],None))
        self.p.sur=lambda v,f:nh(v)
        for m,v,n,raw in (("TMM",u,nt(u),2.),("FNO",uh,nh(uh),3.)):
            raw=raw if i else 0.
            d.save(d.path(c,i,m),dict(status="converged",ok=True,gap=False,can_continue=True,
                   J_raw=raw,J_A_cm2=raw*d.SCALE,tmm=int(m=="TMM"),nn=int(m=="FNO"),updates=0,
                   f0=1.,seconds=1.),u=v,n=n)
        return residual

    def test_paired_units_and_zero_bias(self):
        for c,i in ((0,36),(4,0)):
            self.pair(c,i)
            a,b=[d.load(d.path(c,i,m)) for m in d.METHODS]
            r=d.paired(a,b,i)
            self.assertEqual(r["e_J_c"],.5 if i else None)
            self.assertAlmostEqual(r["e_Q"],abs(sum(b[1]["n"])-sum(a[1]["n"]))/sum(a[1]["n"]))
            a[0]["status"]="budget"
            self.assertEqual(d.paired(a,b,i),{})

    def test_real_vector_formula_on_affine_fixture(self):
        residual=self.pair()
        info=self.p.jac(0,36)
        self.assertEqual(info["status"],"ok")
        info,a=d.load(d.path(0,36,"jac"))
        np.testing.assert_allclose(a["r_star"],residual)
        np.testing.assert_allclose(a["p_ref_adjusted"],a["e"],atol=1e-10)
        self.assertGreater(info["vector_gap"],0)
        self.assertLess(info["ref_adjusted_gap"],1e-8)
        before=d.path(0,36,"jac").stat().st_mtime_ns
        self.p.jac(0,36)
        self.assertEqual(d.path(0,36,"jac").stat().st_mtime_ns,before)
        d.path(0,36,"jac").unlink()  # disposable fixture: simulate interrupt before final commit
        self.p.s.density_fixed_nodes=lambda dev,v,vl,ef,nodes:2+.1*v if not nodes else None
        self.assertEqual(self.p.jac(0,36)["status"],"ok")

    def test_budget_lineage(self):
        self.pair()
        a,b=d.load(d.path(0,36,"TMM"))
        a.update(ok=False,status="budget")
        d.save(d.path(0,36,"TMM"),a,**b)
        _,source,gap=self.p.start(0,37,"TMM")
        self.assertEqual((source,gap),("budget",True))
        a.update(can_continue=False,status="nonfinite_residual")
        d.save(d.path(0,36,"TMM"),a,**b)
        self.p.solve(0,37,"TMM")
        self.assertEqual(d.load(d.path(0,37,"TMM"))[0]["status"],"not_reached")

    def test_paper_loop_with_toy_density(self):
        # Exercise the archived iteration driver, but never import the physical solver.
        spec=w.importlib.util.spec_from_file_location("synthetic_case",d.ENGINE)
        matrix=w.importlib.util.module_from_spec(spec)
        spec.loader.exec_module(matrix)
        s=NS(Q=d.EV,density=lambda *args:np.ones(5),
             current_density=lambda dev,u,vl,ef:abs(vl),
             newton_direction=lambda dev,u,n,nx:(u[1:-1]-n[1:-1],u[1:-1]-n[1:-1],None),
             apply_update=lambda u,du,a:np.r_[u[0],u[1:-1]-a*du,u[-1]])
        self.p.m,self.p.s,matrix.S=matrix,s,s
        self.p.sur=lambda u,f:np.full(5,1.01)
        for m in d.METHODS:
            self.p.solve(4,0,m)
            r,a=d.load(d.path(4,0,m))
            self.assertTrue(r["ok"])
            self.assertEqual(r["tmm"]+r["nn"],2)
            self.assertEqual(r["updates"],1)
            self.assertEqual(r["check_step"],0.)
        self.p.sur=lambda u,f:np.full(5,np.nan)
        self.p.solve(4,1,"FNO")
        self.assertEqual(d.load(d.path(4,1,"FNO"))[0]["status"],"nonfinite_residual")

    def test_full_stratified_schedule_preserves_failures(self):
        for c,i in d.grid():
            self.pair(c,i)
            for m in d.METHODS:
                r,a=d.load(d.path(c,i,m))
                raw=(i/100)*np.exp(-((i-18)/7)**2)+i/1000
                r.update(J_raw=raw,J_A_cm2=raw*d.SCALE)
                if c==4 and i==35 and m=="FNO":
                    r.update(ok=False,status="budget",J_raw=None,J_A_cm2=None)
                d.save(d.path(c,i,m),r,**a)
        def jac(c,i):
            ok=d.load(d.path(c,i,"FNO"))[0]["ok"]
            d.save(d.path(c,i,"jac"),dict(status="ok" if ok else "no_pair",actual=.2,pred=.19,vector_gap=.05)
                   if ok else dict(status="no_pair"))
        self.p.jac=jac
        self.p.full()
        plan=d.readj(self.out/"selection.json")
        self.assertEqual(len({(c,i) for c,i,_ in plan}),30)
        self.assertEqual(d.load(d.path(4,35,"jac"))[0]["status"],"no_pair")
        rep.report()
        with (self.out/"jac_landmark_coverage.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),24)
        self.assertTrue(any(r["selection"]=="outside_new_interval" for r in rows))

    def test_smoke_gate_and_incomplete_report(self):
        for c,i in d.SMOKE:
            self.pair(c,i)
        self.stack.enter_context(patch.dict(os.environ,EXP5_END="9999999999"))
        self.assertTrue(self.p.smoke())
        self.assertEqual(len(list((self.out/"points").glob("*_TMM.npz"))),3)
        d.writej(self.out/"active.json",dict(stage="solve",c=1,i=36,method="TMM",progress=64))
        rep.report()
        with (self.out/"exp5_ood_metrics.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),112)
        self.assertEqual(sum(r["paired"]=="True" for r in rows),3)
        self.assertTrue(any(r["TMM_status"]=="interrupted_uncommitted" for r in rows))
        from matplotlib.image import imread
        for name in ("exp5_ood_iv.png","exp5_ood_theorem6.png"):
            img=imread(self.out/name)
            self.assertGreater(img.std(),.03)
            self.assertGreater(img.shape[1],700)

    def test_gate_fails_on_missing_reference(self):
        for c,i in d.SMOKE:
            self.pair(c,i)
        r,a=d.load(d.path(5,0,"TMM"))
        r.update(status="budget",ok=False)
        d.save(d.path(5,0,"TMM"),r,**a)
        self.stack.enter_context(patch.dict(os.environ,EXP5_END="9999999999"))
        self.assertFalse(self.p.smoke())
        self.assertFalse(d.path(0,36,"jac").exists())

    def test_provenance(self):
        cli.verify(dict(schema=1),create=True)
        with self.assertRaises(RuntimeError):
            cli.verify(dict(schema=2))


if __name__=="__main__":
    unittest.main(verbosity=2)
