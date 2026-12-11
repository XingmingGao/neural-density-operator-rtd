"""Read-only static protocol. No numerical dependencies or source imports."""
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCAL = ROOT / "work/fupeng_full_local_20261209"
STUDY = LOCAL / "study"
SRC = LOCAL / "extensions/rtd_py"
BENCH = SRC.parent / "results/benchmark"
SUMMIT = ROOT / "NEW/summit"
TABLE = SUMMIT / "releases/fno_initial_guess_20261209/study_release/table1"
AUDIT = HERE.parent / "exp2_fno_ablation/training/run_seed50/protocol.json"
DATA = STUDY / "data/training/density_dataset_Nd.pt"
MODELS = ("mlp", "fno")
EPOCHS = 2000
SEEDS = {"mlp": 49, "fno": 50}
ORIGINAL_EPOCHS = {"mlp": 1000, "fno": 1500}


def original(model):
    return STUDY / "data/models" / model.upper() / "overall_best_n_operator_full.pt"


def archive(model, file):
    return SUMMIT / "data/models" / model.upper() / file


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def check():
    pins = {
        AUDIT: "a19f26b5ad9f4f347519b3836eb6fc0ce255b6c3d079574eb61038af6c10ac0a",
        original("mlp"): "583303558699aa7a3c3fbabc2427771bb77026c98e830a331358e1abcb38fd01",
        STUDY / "programs/offline_training_sources/MLP/train_mlp_n_operator.py":
            "94ffd01f0758c686f6d0d10aeb90520fed54c8faaa75c547d1fc02b22e1a2b52",
        SRC / "benchmark.py": "41f2432d60d149b48d18250b355864308e1a4b37d5d096eacb37369ae6d343e1",
        SRC / "solver.py": "d82b2d62af30b43f920ffeebe75c330765a8b06c3495c4d06be62ccd11269623",
        BENCH / "conventional.pkl": "0f7870744c3a6af74054db559d149658d723b0e89e73225c18b5ae837fc51cbd",
        BENCH / "mlp.pkl": "2aa34521b4642362b2724ebd7c35d237cba11f1b869daefc5203b67bd06c2a37",
        BENCH / "fno.pkl": "66503c7a9360f43ebaf240b6c4de8de1936325b0bfa7be660a31b462a2704091",
        TABLE / "cases.csv": "3b269137c87d981451222a7c6876cad571703b45063f41b7d39465b940b883e3",
        TABLE / "evaluate.py": "f10466462a92a9a86c2962b010f665753282ea5ed247d5b0e593d752c75de2b9",
        archive("mlp","history.json"): "2cd12939ced4919b8ccfb57b8105128fc65c15fb1148f7b575865eec91496d4b",
        archive("fno","history.json"): "70480d706fc44441b103efdf1d86f63a2ef02a97b55aea0ae474572381d9dd31",
        archive("mlp","summary.json"): "6aab01a8c7bf1cb8407b015ae514af8d688a67e5761e2fb9facf838334135d41",
        archive("fno","summary.json"): "4a0064bc72d47d77ca22c4b143a6bc30da5717edcbe968610b531382b611c2f0",
    }
    if sha(AUDIT) != pins[AUDIT]:
        raise ValueError("exp2 split audit changed")
    audit = read(AUDIT)
    pins.update({ROOT / k:v for k,v in audit["input_hashes"].items()})
    recipes = {}
    for m in MODELS:
        pins[archive(m,original(m).name)] = pins[original(m)]
    for p, digest in pins.items():
        if sha(p) != digest:
            raise ValueError(f"Source digest mismatch: {p}")
    for m in MODELS:
        s = read(archive(m,"summary.json"))
        history = read(archive(m,"history.json"))
        with zipfile.ZipFile(original(m)) as z:
            ops = list(pickletools.genops(z.read(next(n for n in z.namelist() if n.endswith("/data.pkl")))))
        for k, v in {"seed":SEEDS[m], "epochs":ORIGINAL_EPOCHS[m], "lambda_grad":0.01,
                     "selection_metric":"val_total"}.items():
            literal, = [ops[i+2][1] for i,(_,a,_) in enumerate(ops) if a == k]
            if literal != v or s["args"][k] != v:
                raise ValueError((m,k,literal,s["args"][k]))
        if ([h["epoch"] for h in history] != list(range(ORIGINAL_EPOCHS[m])) or
                min(history,key=lambda h:h["val"]["total"])["epoch"] != s["best"]["epoch"] or
                history[s["best"]["epoch"]]["val"] != s["best"]["diag"]["val"]):
            raise ValueError(m + " original history disagrees with selected checkpoint")
        recipes[m] = dict(args={k:v for k,v in s["args"].items() if k not in ("outdir","dataset")},
                          model=s["model"], best_epoch0=s["best"]["epoch"])
    return dict(schema=1, recipes=recipes, epochs=EPOCHS, schedule="epoch-end cosine, eta_min=0",
                split_hashes=audit["split_hashes"], split_states=audit["split_states"],
                split_cases=audit["split_cases"], inputs={p.relative_to(ROOT).as_posix():h for p,h in pins.items()},
                scripts={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})
