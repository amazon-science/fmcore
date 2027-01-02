"""Run a caller-supplied, fresh-session CLI on each prepared opening assignment."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("command", nargs="+", help="worker executable and arguments after --")
    args = parser.parse_args()
    root = args.directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    attempts = []
    if "repeats" not in manifest or "cases" not in manifest:
        parser.error("Prepare a fresh run with the current prepare.py.")
    for case, hashes in manifest["cases"].items():
        for attempt in range(1, manifest["repeats"] + 1):
            room = root / case / str(attempt)
            if (room / "response.md").exists():
                parser.error(f"An answer already exists in {room}. Prepare a fresh run.")
            for name, expected in hashes.items():
                path = room / name
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    parser.error(f"Packet missing or changed in {room}: {name}")
            attempts.append(room)
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=False)
    failed = 0
    for room in attempts:
        with (room / "assignment.md").open("rb") as brief:
            result = subprocess.run(args.command, cwd=room, stdin=brief, capture_output=True)
        record = receipts / room.relative_to(root)
        record.mkdir(parents=True)
        (record / "stderr.txt").write_bytes(result.stderr)
        (record / "exit.txt").write_text(f"{result.returncode}\n", encoding="utf-8")
        if result.returncode or not result.stdout.strip():
            (record / "stdout.txt").write_bytes(result.stdout)
            failed += 1
            continue
        with (room / "response.md").open("xb") as response:
            response.write(result.stdout)
    print(f"Captured {len(attempts) - failed} responses from {len(attempts)} attempts.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
