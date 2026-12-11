"""Offline release entry point. Run with Python 3.10+ (without -O)."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP7 = HERE.parent/"experiments"/"jcp_revision"/"exp7_bistability_refined"
NAMES = """fig1_workflow_comparison architecture_mlp architecture_unet architecture_deeponet
architecture_fno fig6_pure_operator_by_ef fig12_p1_density_vs_potential_transfer fig_theory_check
fig_mechanism fig8_iv_curve_comparison fig8_refined fig_grid_transfer exp5_ood_iv
exp5_ood_theorem6 exp3_pareto_plot fig7_fno_speedup_error_pareto fig_acceleration
fig2_dataset_construction fig13_offline_dataset_distribution fig9_residual_convergence_case
fig10_profile_comparison_case fig11_error_heatmap exp6_learning_curves""".split()

def manifest(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))

def audit():
    # These assets are UTF-8 text: permit Git LF/CRLF conversion.
    for name, expected in manifest("checksums.json").items():
        actual = hashlib.sha256((HERE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise ValueError(f"Release checksum mismatch: {name}")
    index = manifest("tables.json")
    for key, entry in index.items():
        with (HERE/"tables"/(key+".csv")).open(encoding="utf8", newline="") as f:
            rows=list(csv.reader(f))
        assert len(rows)==entry["data_rows"]+1 and all(len(r)==entry["columns"] for r in rows),key
    from table_checks import check_values
    check_values(HERE)
    print(f"Verified release inputs and {len(index)} display tables.", flush=True)

def render(dest):
    dest=dest.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    if any(dest.iterdir()):
        raise ValueError("--out must be an empty or new directory")
    with tempfile.TemporaryDirectory(prefix="mpl-",dir=dest) as tmp:
        env={**os.environ,"PUBLIC_FIGURE_OUTPUT":str(dest),"MPLCONFIGDIR":tmp,"MPLBACKEND":"Agg"}
        for script,args in [("architecture_panels",[str(dest)]),("legacy_plots",[]),
                            ("analysis_plots",[]),("revision_figures",[])]:
            subprocess.run([sys.executable,"-B",str(HERE/(script+".py")),*args],env=env,check=True)
        # Reuse the experiment's figure-only replay; its PNG is not a paper input.
        out8 = Path(tmp)/"exp7"
        subprocess.run([sys.executable,"-B",str(EXP7/"public_replay.py"),
                        "render","--out",str(out8)],env=env,check=True)
        shutil.copyfile(out8/"fig8_refined.pdf",dest/"fig8_refined.pdf")
    outputs={p.stem:p for p in dest.glob("*.pdf")}
    assert set(outputs)==set(NAMES),set(outputs)^set(NAMES)
    for p in outputs.values():
        b=p.read_bytes()
        assert b.startswith(b"%PDF-") and b.rstrip().endswith(b"%%EOF") and len(b)>3000,p.name
    print(f"Rendered {len(outputs)} PDF assets: 12 main figures (four panels for Figure 2) and 8 S1 figures.")

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest="cmd",required=True)
    cmd.add_parser("check")
    cmd.add_parser("render").add_argument("--out",type=Path,required=True)
    cmd.add_parser("pixels",help="compare existing renders with the release's 96 dpi Poppler checks").add_argument("--out",type=Path,required=True)
    cmd.add_parser("table").add_argument("id",choices=list(manifest("tables.json")))
    a=cli.parse_args()
    if not __debug__:
        cli.error("Run without -O: the source plotting routines contain data checks.")
    audit()
    if a.cmd=="render":
        render(a.out)
    if a.cmd=="pixels":
        expected=manifest("render_reference.json")
        assert set(expected)==set(NAMES)
        for name,record in expected.items():
            b=subprocess.check_output(["pdftoppm","-r","96","-singlefile",str(a.out/(name+".pdf"))])
            if hashlib.sha256(b).hexdigest()!=record["public_raster"]:
                raise ValueError(f"Raster differs: {name} (check renderer versions)")
        print("All 23 outputs match the recorded public rerender at 96 dpi.")
    if a.cmd=="table":
        print((HERE/"tables"/(a.id+".csv")).read_text(encoding="utf8"),end="")

if __name__=="__main__":
    main()
