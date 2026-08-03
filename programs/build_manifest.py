from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / "manifest"
CSV_PATH = MANIFEST_DIR / "file_inventory.csv"
SHA_PATH = MANIFEST_DIR / "sha256.txt"

EXCLUDED_RELATIVE_PATHS = {
    "manifest/file_inventory.csv",
    "manifest/sha256.txt",
    "reports/release_verification.json",
    "reports/release_verification.md",
    "reports/summit_verification.json",
    "reports/summit_verification.md",
}
EXCLUDED_SUFFIXES = {".aux", ".log", ".out", ".pyc"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    return (
        relative not in EXCLUDED_RELATIVE_PATHS
        and path.suffix.lower() not in EXCLUDED_SUFFIXES
        and ".git" not in path.relative_to(ROOT).parts
        and "__pycache__" not in path.relative_to(ROOT).parts
    )


def category(relative: Path) -> str:
    return relative.parts[0] if relative.parts else "root"


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p)):
        relative = path.relative_to(ROOT)
        stat = path.stat()
        rows.append(
            {
                "relative_path": relative.as_posix(),
                "category": category(relative),
                "size_bytes": stat.st_size,
                "modified_utc": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "sha256": sha256(path),
            }
        )

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "relative_path",
                "category",
                "size_bytes",
                "modified_utc",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    SHA_PATH.write_text(
        "\n".join(f"{row['sha256']}  {row['relative_path']}" for row in rows) + "\n",
        encoding="utf-8",
    )
    total_bytes = sum(int(row["size_bytes"]) for row in rows)
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {SHA_PATH}")
    print(f"Inventory: {len(rows)} files, {total_bytes / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
