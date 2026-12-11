import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "reports" / "extended_v3_nine_models_audited"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ledger = REL / "freeze_manifest.csv"
    seal = json.loads((REL / "FREEZE.json").read_text(encoding="utf8"))["manifest_sha256"]
    if sha256(ledger) != seal:
        sys.exit("freeze_manifest.csv does not match FREEZE.json")
    with (ROOT / "tools" / "stripped_code.csv").open(encoding="utf8", newline="") as f:
        stripped = {r["path"]: r for r in csv.DictReader(f)}
    matched, edited, absent, bad = 0, 0, 0, []
    listed = set()
    with ledger.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            listed.add(row["path"])
            path = REL / row["path"]
            if not path.exists():
                absent += 1
            elif row["path"] in stripped:
                s = stripped[row["path"]]
                if s["ledger_sha256"] == row["sha256"] and sha256(path) == s["sha256"]:
                    edited += 1
                else:
                    bad.append(row["path"])
            elif path.stat().st_size != int(row["bytes"]) or sha256(path) != row["sha256"]:
                bad.append(row["path"])
            else:
                matched += 1
    exempt = {"freeze_manifest.csv", "FREEZE.json"}
    unlisted = [p.relative_to(REL).as_posix() for p in REL.rglob("*")
                if p.is_file() and p.relative_to(REL).as_posix() not in listed | exempt
                and "__pycache__" not in p.parts]
    print(f"Ledger seal verified ({seal[:12]}...)")
    print(f"{matched} committed files match the ledger byte for byte")
    print(f"{edited} code files match tools/stripped_code.csv (sealed files with comments removed)")
    print(f"{absent} ledger files are not included in this repository")
    if unlisted:
        print("Files in the release folder that the ledger does not list:")
        for p in unlisted:
            print("  " + p)
    if bad:
        print("Files that differ from the ledger:")
        for p in bad:
            print("  " + p)
        sys.exit(1)


if __name__ == "__main__":
    main()
