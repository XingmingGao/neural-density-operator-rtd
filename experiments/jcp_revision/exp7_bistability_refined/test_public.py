"""Relocated public replay; no solver, Torch, weights, state vectors or Git required."""
import csv
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = HERE.relative_to(ROOT)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicReplay(unittest.TestCase):
    def test_relocated_pins_and_peak_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"clean checkout"
            frozen = [s.split("  ",1)[1] for s in (HERE/"release.sha256").read_text().splitlines()]
            peak = load("exp7_peak", HERE/"peak_audit/audit_peaks.py")
            stage2 = EXP.parent/"exp2_multiseed_final/evaluation/run01"
            deps = [(stage2 if n in {"checkpoint_catalog.csv","scanned_points.csv","tmm_attempts.csv"}
                     else Path("public_figures/data"))/n for n in peak.PINS]
            for p in [*(EXP/n for n in ["release.sha256",*frozen]), *deps]:
                (root/p).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/p, root/p)
            def run(script, command):
                return subprocess.run([sys.executable,"-I","-S","-B",str(root/EXP/script),command],
                                      cwd=tmp, capture_output=True, text=True)
            for script, arg, message in [("public_replay.py","check","14/4/2"),
                                         ("peak_audit/audit_peaks.py","--check","24 seed/rule/energy")]:
                proc = run(script,arg)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(message,proc.stdout)
            for p,script,arg in [(root/EXP/"run01/full/points.csv","public_replay.py","check"),
                                 (root/stage2/"scanned_points.csv","peak_audit/audit_peaks.py","--check")]:
                with p.open("ab") as f:
                    f.write(b"\n")
                self.assertNotEqual(run(script,arg).returncode,0)

    def test_reject_duplicate_and_missing_shared_current(self):
        m = load("exp7_public", HERE/"public_replay.py")
        with (HERE/"run01/full/points.csv").open(newline="",encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            m.reconstruct([*rows,rows[0]])
        next(r for r in rows if r["origin"]=="shared turn")["J_raw"] = "0"
        with self.assertRaisesRegex(ValueError,"Shared current"):
            m.reconstruct(rows)


if __name__ == "__main__":
    unittest.main()
