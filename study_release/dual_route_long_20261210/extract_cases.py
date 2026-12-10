"""Audit trusted local archives and export one paired row per case and batch."""
import argparse
import csv
import hashlib
import io
import json
import math
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATRIX = "aitken_matrix_20261209"
SEARCH = "hybrid_search_20261209"
GRID = {(i, j) for i in range(4) for j in range(36)}
FAIL = {(1, 13)}
HASH = {
    f"{MATRIX}/per_case.csv": "1f0aaf4d534a022960915ec1d5421a50f31596cd23f99ab63c3dc8316a6327e0",
    f"{SEARCH}/confirm_full/cases.csv": "2f129c976d5e01743dd3b2634a09a24049d3fbffeffe842cd458de62b32ddcfd",
    f"{SEARCH}/full_rank1/cases.csv": "4791f5289b69a43a234d328313a8e05beafabce3915407e610ef1311e0b78ab8",
    f"{SEARCH}/confirm_full/protocol.json": "67cfe4f9a0fdfe3f50bdb46fb8336d0718e23b7a6154678d560b61152e36a08e",
    f"{SEARCH}/full_rank1/protocol.json": "4cd5a8426e81cf37328c39c83dd2c807566012e3e3ac856968facf50e155fbd5",
}
for method, digests in {
    "TMM": ["decfd8729e11715638576d8d0d3e66033756ab69c8fe448cea66cdea43e40fd8",
            "dac827524678d1bdfa377d780746c5c10842a962a6341c194b9ff0f762f34b9f",
            "8cdeafe26270907d51e6b34a69d1fe3e4cdb6d0a57af448a1ba09e597c4684e0",
            "d151659561bfe9eca62934f3fa8ad902df4cbc28506d91da1ed32cb71fa13982"],
    "FNO": ["cbcc1fe4832f11fc8d042040c45f13e195c42edf87cddea284758156d88e60eb",
            "2cb1ab97fa984520e395d93a99f29fe306e61a91bc26e6c7d9bd09a9e795d500",
            "b67c0230c21b70fed2a27cbecf383d739479794104574338202af4819bc0c240",
            "f48bd6f3efe3e84106af7daa7bb75229a7b7afa27bceb95b1629bed3412a4257"],
}.items():
    for i, digest in enumerate(digests):
        HASH[f"{MATRIX}/aa_aitken_{method}_s0_ef{i}.pkl"] = digest


def extract(root):
    def read(name):
        b = (root / name).read_bytes()
        if hashlib.sha256(b).hexdigest() != HASH[name]:
            raise ValueError(f"Input digest mismatch: {name}")
        return b

    def csvrows(name):
        return list(csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))))

    def same(a, b):
        x, y = (float(v) if v != "" else math.nan for v in (a, b))
        assert (math.isnan(x) and math.isnan(y)) or x == y, (a, b)

    rows = csvrows(f"{MATRIX}/per_case.csv")
    levels = sorted({float(r["ef_eV"]) for r in rows})
    by_case = {(r["group"], r["method"], levels.index(float(r["ef_eV"])),
                round(100*float(r["bias_V"]))): r for r in rows}
    assert len(rows) == len(by_case) == 2304 and len(levels) == 4
    combos = {(g,m) for g,m,_,_ in by_case}
    assert len(combos) == 16
    common = {k for k in GRID if all(by_case[g,m,*k]["status"] == "converged"
              and by_case[g,m,*k]["in_reference"] == "True" for g,m in combos)}
    assert GRID-common == FAIL
    raw = {}
    for m in ("TMM", "FNO"):
        for i in range(4):
            scan = pickle.loads(read(f"{MATRIX}/aa_aitken_{m}_s0_ef{i}.pkl"))
            assert len(scan) == 36
            for j, p in enumerate(scan):
                r = by_case["aa_aitken",m,i,j]
                assert (p["idx"], p["group"], p["method"], p["seed"]) == (j,"aa_aitken",m,0)
                assert p["ok"] == (p["status"] == "converged") and p["status"] == r["status"]
                assert (r["in_common"] == "True") == ((i,j) in common)
                for c, v in [("bias_V", p["ub"]), ("ef_eV", p["ef"]/1.60218),
                             ("loop_s", p["t_loop"]), ("stopping_residual", p["res"]),
                             ("updates", p["updates"]), ("TMM", p["tmm"]), ("NN", p["nn"]), ("J", p["J"])]:
                    same(r[c], v)
                raw[m,i,j] = p
    out = []

    def pair(batch, k, b, a):
        i,j = k
        ok = b[0] and a[0]
        assert ok == (k not in FAIL)
        ref = raw["TMM",i,j]
        same(b[3], ref["J"])
        err = abs(a[3]-b[3])/abs(b[3]) if ok and j else ""
        out.append(dict(batch=batch, level=i, bias_index=j, ef_eV=levels[i], bias_V=j/100,
                        common=int(ok), baseline_ok=int(b[0]), route_ok=int(a[0]),
                        baseline_s=b[1], route_s=a[1], baseline_tmm=b[2], route_tmm=a[2],
                        baseline_current=b[3] if b[0] else "", route_current=a[3] if a[0] else "",
                        current_rel_to_TMM=err))
        return err

    for k in sorted(GRID):
        p, q = (raw[m,*k] for m in ("TMM","FNO"))
        assert q["ok"] and q["tmm"] == 0
        err = pair("aa_aitken", k, *[(r["ok"],r["t_loop"],r["tmm"],r["J"]) for r in (p,q)])
        same(err, by_case["aa_aitken","FNO",*k]["J_rel_to_group_TMM"])
    for batch,third in [("confirm_full","refined"),("full_rank1","poly")]:
        protocol = json.loads(read(f"{SEARCH}/{batch}/protocol.json"))
        for i in range(4):
            name = f"aa_aitken_TMM_s0_ef{i}.pkl"
            assert protocol["inputs"][name] == HASH[f"{MATRIX}/{name}"]
        cases = csvrows(f"{SEARCH}/{batch}/cases.csv")
        sel = {(r["method"],int(r["level"]),int(r["idx"])): r for r in cases}
        assert len(sel) == len(cases) == 432 and all(r["rep"]=="0" for r in cases)
        assert set(sel) == {(m,*k) for k in GRID for m in ("baseline","rank_fno",third)}
        for k in sorted(GRID):
            b,a = (sel[m,*k] for m in ("baseline","rank_fno"))
            for r in (b,a):
                same(r["bias_V"], k[1]/100)
                assert (r["ok"] == "True") == (r["ref_ok"] == "True") == (k not in FAIL)
            err = pair(batch, k, *[(r["ok"]=="True",float(r["seconds"]),int(r["tmm"]),
                                    float(r["current"])) for r in (b,a)])
            same(err, a["rel_current"])
    with (HERE/"route_cases.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    (HERE/"input_sha256.txt").write_text("".join(f"{v}  {k}\n" for k,v in sorted(HASH.items())), encoding="ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiments", type=Path, help="local NEW/summit/experiments directory")
    extract(p.parse_args().experiments)
