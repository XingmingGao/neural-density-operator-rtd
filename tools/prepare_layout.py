"""Restore the relative layout of the original hash-checked experiment drivers."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def local(value, prefixes):
    p = Path(value)
    if p.is_absolute() or p.anchor or ".." in p.parts or p.parts[0] not in prefixes:
        raise ValueError(f"Invalid manifest path: {value}")
    resolved = (ROOT / p).resolve()
    resolved.relative_to(ROOT / p.parts[0])
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    entries = json.loads((ROOT / "tools/runtime_layout.json").read_text("utf8"))
    pending = []
    for entry in entries:
        source = local(entry["source"], {"src", "reference_data"})
        target = local(entry["target"], {"work", "NEW"})
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"Source checksum mismatch: {entry['source']}")
        if target.exists():
            if target.read_bytes() != data:
                raise SystemExit(f"Refusing to replace a different file: {entry['target']}")
        else:
            pending.append((target, data))
    if args.check and pending:
        raise SystemExit(f"{len(pending)} missing runtime files; run without --check first.")
    for target, data in pending:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(data)
    print(f"Verified {len(entries)} source mappings; restored {len(pending)} runtime files.")


if __name__ == "__main__":
    main()
