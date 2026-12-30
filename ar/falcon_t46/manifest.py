#!/usr/bin/env python3
"""Write SHA256SUMS for results/, copy results/ to archive/ and check the copy.

Usage: manifest.py <T46 work dir>
"""
import hashlib
import shutil
import sys
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(sys.argv[1])
    results, archive = root / "results", root / "archive"
    files = sorted(p for p in results.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha(p)}  {p.relative_to(results).as_posix()}" for p in files]
    (results / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    shutil.copytree(results, archive, dirs_exist_ok=True)
    bad = [p for p in files if sha(archive / p.relative_to(results)) != sha(p)]
    size = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {size} bytes, archive mismatches: {len(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
