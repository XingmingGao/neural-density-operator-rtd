"""Read-only test inference using the published evaluator and the original weights."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from training.artifacts import COMMON, DATASET, ORIGINAL_CHECKPOINT, load_variant, sha


def main():
    sys.path.insert(0, str(COMMON.parent))
    import operator_training_common as common
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ck=torch.load(ORIGINAL_CHECKPOINT,map_location="cpu",weights_only=False)
    data=torch.load(DATASET,map_location="cpu",weights_only=False)
    args=SimpleNamespace(**ck["args"])
    common.set_seed(args.seed)
    loader=common.build_loaders(data,args)[-1]
    out={"source_sha256":sha(COMMON),"weights_sha256":sha(ORIGINAL_CHECKPOINT),
         "batch_size":args.batch_size,"saved_test":ck["test"]}
    for dev in ("cpu","cuda"):
        net=load_variant("baseline",dev)
        out[dev]=common.evaluate(net.model,loader,torch.device(dev),ck["stats"],args.lambda_grad)
    here=Path(__file__).resolve().parent
    with (here/"evaluation/runs/seed50_sqB_02/baseline/offline_states.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    out["formal_CPU_state_weighted"]={k:np.mean([float(r[k]) for r in rows]) for k in ("density_rel","charge_error")}
    (here/"baseline_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for k in ("saved_test","cuda","cpu","formal_CPU_state_weighted"):
        print(k,out[k])


if __name__=="__main__":
    main()
