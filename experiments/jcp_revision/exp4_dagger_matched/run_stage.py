"""Sequential numerical runner. Call only after reporting the multi-seed results."""
import argparse
import subprocess
from shared import *

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--after-multiseed-report",action="store_true",required=True)
    p.add_argument("--out",type=Path,default=HERE/"run01")
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    for stage in ("train_matched","evaluate","attribution","report"):
        cmd=[sys.executable,"-u","-B","-X","utf8",str(HERE/(stage+".py")),"--out",str(a.out)]
        if stage=="train_matched":cmd.append("--go")
        with (a.out/(stage+".log")).open("a",encoding="utf-8") as f:
            rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
        writej(a.out/"stage_status.json",dict(stage=stage,code=rc))
        print(stage,rc,flush=True)
        if rc:raise SystemExit(rc)
