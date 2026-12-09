"""Rebuild the plotting tables from the archived endpoint and timing measurements."""
import argparse
import csv
import hashlib
import math
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = {"fno": "FNO", "mlp": "MLP", "unet": "U-Net", "deeponet": "DeepONet"}
METHODS = ("baseline", "rank_fno")
THEORY = "8870a90e7b8325eae38a458de2c32dc18d8ecf71a7816fe8f7a15d4fbdb21564"
TIMINGS = {
    "full_rank1": "4791f5289b69a43a234d328313a8e05beafabce3915407e610ef1311e0b78ab8",
    "confirm_full": "2f129c976d5e01743dd3b2634a09a24049d3fbffeffe842cd458de62b32ddcfd",
    "repeat108": "8a0264352159bde7fcd25864a8f5636c9035a0d2572cf2019f99080d54dffb03",
}


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source digest: {path.name}")
    return data


def write(folder, name, rows):
    with (folder / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def endpoint(source):
    records = pickle.loads(checked(source, THEORY))
    rows = []
    assert len(records) == len({r["key"] for r in records}) == 143
    for tag, model in MODELS.items():
        for r in sorted(records, key=lambda r: r["key"]):
            if tag not in r:
                continue
            a = r[tag]
            ef, idx = r["key"]
            assert round(r["Ef"], 6) == ef and math.isclose(idx / 100, r["ub"], abs_tol=1e-12)
            values = [a["err2"]/1.60218, a["pred2"]/1.60218, 100*a["predgap2"]]
            assert all(math.isfinite(v) and v > 0 for v in values)
            rows.append(dict(source_id=f"{tag}:{ef:.6f}:{idx}", model=model, observed_eV=values[0],
                             predicted_eV=values[1], vector_gap_pct=values[2]))
    assert len(rows) == 429
    return rows


def timing(source):
    out = []
    for batch,digest in TIMINGS.items():
        raw = checked(source / batch / "cases.csv", digest).decode("utf-8-sig")
        rows = [r for r in csv.DictReader(raw.splitlines()) if r["method"] in METHODS]
        with (source / batch / "summary.csv").open(encoding="utf-8-sig",newline="") as f:
            summaries = {(int(r["rep"]),r["method"]):r for r in csv.DictReader(f)}
        repeats = [0,1] if batch == "repeat108" else [0]
        levels = (0,2,3) if batch == "repeat108" else (0,1,2,3)
        grid = {(i,j) for i in levels for j in range(36)}
        assert len(rows) == len(repeats)*len(METHODS)*len(grid)
        for rep in repeats:
            tables = {}
            for m in METHODS:
                sel = [r for r in rows if r["method"]==m and int(r["rep"])==rep]
                tables[m] = {(int(r["level"]),int(r["idx"])):r for r in sel}
                assert tables[m].keys() == grid and len(sel) == len(grid)
                for (_,i),r in tables[m].items():
                    assert math.isclose(float(r["bias_V"]),i/100)
                    assert float(r["seconds"]) > 0 and r["ok"] in ("True","False")
            common = {k for k in grid if all(tables[m][k]["ok"]=="True" for m in METHODS)}
            assert grid-common == (set() if batch=="repeat108" else {(1,13)})
            for m in METHODS:
                data = tables[m]
                failed = {k for k in grid if data[k]["ok"]=="False"}
                assert failed == grid-common
                paired_s,failed_s,all_s = [math.fsum(float(data[k]["seconds"]) for k in keys)
                                           for keys in (common,failed,grid)]
                s = summaries[rep,m]
                for value, column in [(len(grid),"attempted"),(len(common),"paired"),
                                      (paired_s,"paired_s"),(failed_s,"failed_s"),(all_s,"all_s")]:
                    assert math.isclose(value,float(s[column]),rel_tol=1e-11)
                out.append(dict(source_id=f"{batch}:{rep}:{m}", batch=batch, rep=rep, method=m,
                                paired_n=len(common), attempted_n=len(grid), paired_s=paired_s,
                                failed_s=failed_s, inclusive_s=all_s))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--theory", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    ep, tm = endpoint(args.theory), timing(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out, "endpoint.csv", ep)
    write(args.out, "timing.csv", tm)
