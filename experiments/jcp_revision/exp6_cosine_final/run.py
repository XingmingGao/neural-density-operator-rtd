"""Default: verify source provenance only. All numerical work requires an explicit GO."""
import argparse
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
from design import HERE, MODELS, ROOT, SRC, STUDY, check, original, read, sha, write


def execute(run,protocol):
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    for key,sub in (("MPLCONFIGDIR","mpl"),("CUDA_CACHE_PATH","cuda"),("TORCH_HOME","torch"),
                    ("TEMP","tmp"),("TMP","tmp"),("TORCHINDUCTOR_CACHE_DIR","inductor")):
        path = run/"cache"/sub
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    os.environ["MPLBACKEND"] = "Agg"
    sys.path[:0] = [str(SRC),str(STUDY/"programs")]
    import numpy as np
    import torch
    import training as tr
    import closed_loop as cl
    import report
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("source training device is CUDA; no silent CPU fallback")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    write(run/"runtime.json",dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                                  torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                                  numpy=np.__version__,threads=torch.get_num_threads(),cudnn=torch.backends.cudnn.version(),
                                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32))
    d = tr.inputs(protocol)
    ref = cl.references()
    paths = {m+"_original":original(m) for m in MODELS}
    # The disposable one-update checkpoints exercise the real optimizer, scheduler,
    # validation, deployment reload and solver; never reuse them for formal training.
    smoke = run/"smoke"
    smoke.mkdir()
    smoke_paths = dict(paths)
    for m in MODELS:
        smoke_paths[m+"_cosine"] = tr.fit(smoke/m,m,d,protocol["recipes"][m],smoke=True)
    smoke_offline = []
    for tag,p in smoke_paths.items():
        m = tag.split("_")[0]
        smoke_offline.extend(tr.offline(smoke,tag,m,p,d,protocol["recipes"][m],smoke=True))
    cl.csv_out(smoke/"offline_val.csv",smoke_offline)
    if any(r["archive_replay"] is False for r in smoke_offline):
        raise ValueError("original validation metrics differ from the checkpoint; review before training")
    cl.scan(smoke/"conventional","conventional","conventional",None,ref,smoke=True)
    for tag,p in smoke_paths.items():
        cl.scan(smoke/tag,tag,tag.split("_")[0],p,ref,smoke=True)
    write(smoke/"passed.json",dict(original_replay=True,training_updates_per_model=1,
                                  grid="first Ef, first two ascending biases; original caps"))
    out = run/"formal"
    out.mkdir()
    for m in MODELS:
        paths[m+"_cosine"] = tr.fit(out/m,m,d,protocol["recipes"][m])
    offline = []
    for tag,p in paths.items():
        m = tag.split("_")[0]
        offline.extend(tr.offline(out,tag,m,p,d,protocol["recipes"][m]))
    # Persist offline endpoints even if a later branch fails.
    cl.csv_out(out/"offline.csv",offline)
    runs = {"conventional":cl.scan(out/"conventional","conventional","conventional",None,ref)}
    for tag,p in paths.items():
        runs[tag] = cl.scan(out/tag,tag,tag.split("_")[0],p,ref)
    drift = report.finish(out,runs,offline)
    for name in ("learning_curves.png","comparison.png"):
        with Image.open(out/name) as im:
            im.load()
            if min(im.size)<350 or im.convert("L").getextrema()[0]==im.convert("L").getextrema()[1]:
                raise ValueError("empty or malformed plot: "+name)
    return drift


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--go-after-stages-1-and-2-reported",action="store_true")
    mode.add_argument("--freeze-static",action="store_true",help="create the static provenance file once; no numerics")
    p.add_argument("--stage1-report",type=Path)
    p.add_argument("--stage2-report",type=Path)
    a = p.parse_args()
    protocol = check()
    snapshot = HERE/"static_provenance.json"
    if a.freeze_static and not snapshot.exists():
        write(snapshot,protocol)
    if not snapshot.is_file() or read(snapshot)!=protocol:
        raise RuntimeError("source/scripts disagree with frozen provenance; stop for review")
    if not a.go_after_stages_1_and_2_reported:
        print("Static provenance OK. MLP seed 49; FNO seed 50. No numerical work authorized.")
        return
    reports = {}
    for stage,path in enumerate((a.stage1_report,a.stage2_report),1):
        if not path or not path.is_file() or not path.stat().st_size:
            p.error(f"stage {stage} completion report is required; no numerical work started")
        path = path.resolve()
        reports[str(stage)] = dict(path=os.path.relpath(path,ROOT) if path.is_relative_to(ROOT) else path.name,
                                   sha256=sha(path))
    run = HERE/"runs"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run.mkdir(parents=True,exist_ok=False)
    write(run/"manifest.json",dict(**protocol,stage_reports=reports))
    t = time.perf_counter()
    try:
        drift = execute(run,protocol)
        status = "review_required" if drift else "completed"
        write(run/"status.json",dict(status=status,archive_mismatches=drift,seconds=time.perf_counter()-t))
        print(f"{status}: {run/'formal'/'RESULTS_zh.md'}")
    except BaseException as e:
        write(run/"status.json",dict(status="interrupted" if isinstance(e,KeyboardInterrupt) else "failed",
                                     reason=repr(e),traceback=traceback.format_exc(),seconds=time.perf_counter()-t))
        raise


if __name__=="__main__":
    main()
