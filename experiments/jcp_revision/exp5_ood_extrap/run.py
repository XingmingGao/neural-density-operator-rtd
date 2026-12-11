"""Single entry point. Default is read-only preflight, never a physical solve."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

START = time.monotonic()
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from design import OUT
os.environ["MPLCONFIGDIR"] = str(OUT/"mplcache")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
from design import TOTAL, archives, grid, protocol, readj, stratum, writej

RESERVE = 25  # time for tables and figures, inside the same 1800 s allowance


@contextlib.contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"supervisor.lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def preflight():
    from collections import Counter
    p = protocol()
    histories = archives()
    print("Preflight only: no physics. 8 checked anchors;", len(histories), "archived states;",
          dict(Counter(stratum(c,i) for c,i in grid())))
    return json.loads(json.dumps(p))


def subprocess_stage(script,args,deadline,env):
    if time.monotonic() >= deadline:
        return 124
    with (OUT/"console.log").open("a",encoding="utf-8") as f:
        proc = subprocess.Popen([sys.executable,"-B","-u",str(HERE/script),*args],env=env,
                                stdout=f,stderr=subprocess.STDOUT)
        try:
            return proc.wait(timeout=max(0.,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            return 124
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def budget(ledger, now):
    used=ledger.get("used_s",0.)
    if ledger.get("lease"):
        lease=ledger["lease"]
        # A killed supervisor cannot refund unobserved work. No overnight time
        # is charged after a clean pause/smoke; an orphaned lease is conservative.
        used += min(lease["granted_s"],max(0.,now-lease["started_epoch"]))
    return min(TOTAL,used)


def run(phase):
    with exclusive():
        ledger_path=OUT/"budget.json"
        prior=readj(HERE/"run01"/"budget.json")
        if prior["lease"] or prior["limit_s"]!=TOTAL or not 0 < prior["used_s"] < TOTAL:
            raise ValueError("Unsettled or invalid predecessor budget")
        ledger=readj(ledger_path) if ledger_path.exists() else dict(
            used_s=prior["used_s"],carry_from="run01/budget.json",carry_s=prior["used_s"])
        if ledger.get("carry_s")!=prior["used_s"] or ledger["used_s"]<ledger["carry_s"]:
            raise ValueError("Invalid run02 carry")
        if phase=="report":
            # Regenerate only immutable-record summaries; never restore compute time.
            verify(preflight())
            from report import report
            report()
            return 0
        old_used=budget(ledger,time.time())
        stop=START+TOTAL-old_used
        if stop-time.monotonic() <= RESERVE:
            print("No remaining numerical allowance. Use 'report' to inspect partial results.")
            return 124
        env=dict(os.environ)
        token=uuid.uuid4().hex
        env.update(EXP5_END=str(time.time()+stop-time.monotonic()-RESERVE),EXP5_TOKEN=token)
        ledger.update(limit_s=TOTAL,used_s=old_used,status="running",phase=phase,
                      lease=dict(token=token,started_epoch=time.time()-(time.monotonic()-START),
                                 granted_s=TOTAL-old_used))
        writej(ledger_path,ledger)
        rc=1
        def stamp(status, final=False):
            data=dict(ledger,status=status)
            if final:
                elapsed=time.monotonic()-START
                data.update(used_s=min(TOTAL,old_used+elapsed),actual_invocation_s=elapsed,
                            overrun_s=max(0.,old_used+elapsed-TOTAL),lease=None)
            writej(ledger_path,data)
        status="preflight_failed"
        try:
            verify(preflight(),create=True)
            if phase=="full" and not ((OUT/"smoke_gate.json").exists() and readj(OUT/"smoke_gate.json")["passed"]):
                status="smoke_required"
                print("Physical smoke has not passed. Full run refused.")
                return 3
            rc=subprocess_stage("worker.py",[phase],stop-RESERVE,env)
            status={0:"smoke_passed" if phase=="smoke" else "finished_scheduled_attempts",
                    3:"smoke_gate_failed",124:"wall_budget_stopped"}.get(rc,"worker_crash")
            stamp(status)
            post=subprocess_stage("report.py",[],stop,env)
            if post:
                status += "_report_timeout" if post==124 else "_report_failed"
                rc=rc or post
        except KeyboardInterrupt:
            status="interrupted_resumable"
            rc=130
        finally:
            stamp(status,True)
            print(status,"cumulative seconds:",round(readj(ledger_path)["used_s"],2))
        return rc


def verify(p,create=False):
    dest=OUT/"protocol.json"
    if dest.exists():
        if readj(dest)!=p:
            raise RuntimeError("Stale protocol or source/weight/archive mismatch: refusing reuse.")
    elif create and not (OUT/"points").exists() and not (OUT/"smoke_gate.json").exists():
        writej(dest,p)
    else:
        raise RuntimeError("Missing provenance; refusing unbound run.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",nargs="?",default="check",choices=["check","smoke","full","all","report"])
    phase=ap.parse_args().phase
    if phase=="check":
        preflight()
    else:
        sys.exit(run(phase))
