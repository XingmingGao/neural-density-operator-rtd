"""Fail closed: only the published squared-charge B is eligible for evaluation."""
import hashlib
import json
import core as C

LOSS="per_state_signed_relative_charge_squared_mean"
REV=C.TRAIN/"run_seed50_B_squared_v2"
API=C.TRAIN/"run_seed50/B"


def attest():
    fin=C.readj(REV/"finished.json")
    proto=C.readj(REV/"protocol.json")
    pre=C.readj(REV/"predeclaration.json")
    src=C.readj(REV/"B/published.json")
    pub=C.readj(API/"published.json")
    chk=C.readj(API/"interface_check.json")
    comp=C.readj(API/"completed.json")
    sig=hashlib.sha256(json.dumps(proto,sort_keys=True).encode()).hexdigest()
    driver=C.sha(C.TRAIN/"b_squared.py")
    if not (pre["rule"]["objective_id"]==LOSS and pre["rule"]["seed"]==50
            and pre["corrected_driver_sha256"]==driver and proto["B_only_amendment"]==pre
            and fin["status"]=="published" and chk["status"]=="pass"
            and src==pub and pub["name"]=="B"
            and pub["objective_id"]==chk["objective_id"]==fin["objective_id"]==LOSS
            and pub["run_signature"]==chk["signature"]==fin["run_signature"]==comp["key"]["signature"]==sig
            and comp["updates"]==fin["updates"]==112500 and pub["epochs_completed"]==1500
            and C.sha(API/"best.pt")==C.sha(REV/"B/best.pt")==chk["sha256"]==pub["sha256"]==fin["sha256"]):
        raise RuntimeError("B-only v2 attestation mismatch: no evaluation permitted")
    return dict(objective_id=LOSS,checkpoint="training/run_seed50/B/best.pt",sha256=fin["sha256"],
                run_signature=sig,updates=fin["updates"],driver_sha256=driver,
                release_sha256=C.sha(REV/"finished.json"),predeclaration_sha256=C.sha(REV/"predeclaration.json"))
