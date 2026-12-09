"""Verify public data; assemble the FNO runtime without extracting an entire archive."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "fc99a3824273ba59a6732978f030b8d314d3cd57c616c5edf0f40362634005fb"
WEIGHTS = "29e22160b651a0c44625c8ca7802bde96c623b1ef00f6e99c1a393ba70ee4203"
MEMBER = "data/p1_same_state_probe/checkpoints/fno_offline_best/overall_best_n_operator_full.pt"
TRAIN = {
    "programs/operator_training_common.py": "8a32ed83cd2f2b927e07221e60aa849b21f6e56c981ddad1c3e101270c1270e4",
    "programs/offline_training_sources/FNO/train_fno_n_operator.py": "236024fa8668f1853f63c1426220f30442699dacd262dc738577667930bf5969",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")

def install(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input digest mismatch for {path.name}")
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Verify the core release without PyTorch or a checkpoint")
    modes.add_argument("--archive", type=Path, help="Official Quark v1.3.0 ZIP")
    modes.add_argument("--checkpoint", type=Path, help="Already extracted original FNO checkpoint")
    a = p.parse_args()
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in entries:
        sha, path = line.split("  ", 1)
        verify(ROOT / path, sha)
    print("Verified", len(entries), "release files.")
    if a.check:
        return
    if a.archive:
        verify(a.archive, ARCHIVE)
        with ZipFile(a.archive) as z:
            data = z.read(MEMBER)
    else:
        data = a.checkpoint.read_bytes()
    dest = ROOT / "study/data/models/FNO/overall_best_n_operator_full.pt"
    install(dest, data, WEIGHTS)
    for name, sha in TRAIN.items():
        install(ROOT / "study" / name, (ROOT.parent / name).read_bytes(), sha)
    print("Verified and assembled study/ for --run", ROOT.name)

if __name__ == "__main__":
    main()
