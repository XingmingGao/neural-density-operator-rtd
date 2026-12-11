"""Check frozen replay inputs as bytes. Never import solver code or deserialize models."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = "experiments/jcp_revision/"
A = J+"exp2_fno_ablation/"
M = J+"exp2_multiseed_final/"
F = J+"exp6_cosine_final/"
W = "work/fupeng_full_local_20261209/"
S = "NEW/summit/"
MX = S+"experiments/aitken_matrix_20261209/"
PROFILES = ("exp1", "u50", "ablation-train", "ablation-eval", "multiseed-train",
            "multiseed-eval", "exp3", "exp4", "exp5", "exp6", "exp6-go")


def read(rel):
    return json.loads((ROOT/rel).read_text(encoding="utf-8-sig"))


def pins(profile):
    p = {}
    ood = read(J+"exp5_ood_extrap/run02/protocol.json")["hashes"]
    audit = read(A+"training/run_seed50/protocol.json")
    matrix = S+"releases/fno_initial_guess_20261209/study_release/programs/aitken_matrix/run_matrix.py"
    if profile in ("exp1", "u50"):
        base = J+"exp1_013v_diag/"
        d = read(base+"run01/protocol.json")
        p.update({W+"extensions/rtd_py/solver.py":d["solver"],matrix:d["matrix"],base+"diagnose.py":d["script"]})
        for method in ("FNO","TMM"):
            p[MX+f"aa_aitken_{method}_s0_ef1.pkl"] = d[method+"_records"]
        if profile=="u50":
            u = read(base+"u50_run02/protocol.json")
            p[base+"run01/full/b13_adaptive_aa3.npz"] = u["source_hash"]
            p[base+"u50_trapezoid.py"] = u["script"]
    if profile.startswith(("ablation","multiseed")):
        p.update(audit["input_hashes"])
        p.update({A+"training/"+k:v for k,v in audit["source_hashes"].items()})
    if profile in ("ablation-eval","multiseed-eval","exp4","exp5"):
        p.update({k:ood[k] for k in (J+"probe.json",MX+"protocol.json")})
        p[W+"extensions/results/benchmark/conventional.pkl"] = read(F+"static_provenance.json")["inputs"][W+"extensions/results/benchmark/conventional.pkl"]
    if profile=="ablation-eval":
        for v in ("A","B","C"):
            rel = A+"training/run_seed50/"+v+"/"
            p[rel+"best.pt"] = read(rel+"published.json")["sha256"]
        p[A+"training/run_seed50_B_squared_v2/B/best.pt"] = p[A+"training/run_seed50/B/best.pt"]
        p[A+"evaluation/runs/seed50_01/reference_index.json"] = "923f83fa3ca33e97f3da4dc73f31f2675601936ca343e21a4efc0ba51071fc7f"
        for level in (0,3):
            k = MX+f"aa_aitken_FNO_s0_ef{level}.pkl"
            p[k] = ood[k]
    if profile.startswith("multiseed"):
        t = read(M+"training/run01/protocol.json")
        p.update({M+"training/"+k:v for k,v in t["code"].items()})
        if profile=="multiseed-train":
            for rel,key in [("C/best.pt","previous_C_sha256"),("C/history.json","previous_C_history_sha256"),
                            ("pilot_C_0.01/resume.pt","pilot_sha256")]:
                p[A+"training/run_seed50/"+rel] = t[key]
        else:
            for level in (0,3):
                k = MX+f"aa_aitken_TMM_s0_ef{level}.pkl"
                p[k] = ood[k]
            for name,digest in read(M+"training/handoff_complete.json")["verified_registry"].items():
                rel = M+"training/registry/"+name
                p[rel] = digest
                row = read(rel)
                p[row["history"]] = row["history_sha256"]
                if row["status"]=="ready":
                    p[row["checkpoint"]] = row["sha256"]
    if profile=="exp3":
        p.update(read(J+"exp3_hybrid_pareto/run01/full/gate.json")["hashes"])
        p[S+"experiments/hybrid_search_20261209/confirm_full/protocol.json"] = "67cfe4f9a0fdfe3f50bdb46fb8336d0718e23b7a6154678d560b61152e36a08e"
    if profile=="exp4":
        p.update({k.replace(chr(92),"/"):v for k,v in read(J+"exp4_dagger_matched/run01/protocol.json")["hashes"].items()})
    if profile=="exp5":
        p.update(ood)
        p[J+"exp5_ood_extrap/run01/budget.json"] = "280bc7506e5aa168a00e0e68cbfcbab557819ce569860ab641d028e28708a3c0"
    if profile.startswith("exp6"):
        static = read(F+"static_provenance.json")
        p.update(static["inputs"])
        p.update({F+k:v for k,v in static["scripts"].items()})
        if profile=="exp6-go":
            manifest = read(F+"runs/20261210T201339_583663Z/manifest.json")
            p.update({r["path"].replace(chr(92),"/"):r["sha256"] for r in manifest["stage_reports"].values()})
    return p


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=PROFILES)
    ap.add_argument("--root", type=Path, default=ROOT, help="prepared replay root (pins always come from this release)")
    ap.add_argument("--list", action="store_true", help="print expected SHA-256 and destination; no archive reads")
    args = ap.parse_args()
    failed = []
    for rel,expected in sorted(pins(args.profile).items()):
        if args.list:
            print(expected, rel, sep="  ")
            continue
        path = args.root/rel
        if not path.is_file():
            failed.append("MISSING "+rel)
        elif digest(path)!=expected:
            failed.append("MISMATCH "+rel)
    if failed:
        raise SystemExit("\n".join(failed))
    if not args.list:
        print("PASS:",args.profile,"fixed input bytes; native runtime and intermediate gates still apply")


if __name__=="__main__":
    main()
