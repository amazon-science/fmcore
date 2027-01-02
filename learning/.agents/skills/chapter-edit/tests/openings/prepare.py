"""Prepare fresh, model-independent worker packets for opening regression tests."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[2]
WRITING = "writing-rules/SKILL.md"
WORDING = "chapter-edit/prompts/section-review.md"
CASES = {
    "design": ("design-assignment.md", None, ("chapter-write/prompts/running-example.md", WRITING)),
    "engagement": ("engagement-assignment.md", "bus-opening.md", ("chapter-edit/prompts/engagement-review.md",)),
    "wording": ("wording-assignment.md", "bus-opening.md", (WORDING, WRITING)),
    "references": ("wording-assignment.md", "reference-passage.md", (WORDING, WRITING)),
}


def packet(case, skills):
    brief, passage, rules = CASES[case]
    files = {f".agents/skills/{p}": (skills / p).read_bytes() for p in rules}
    task = (HERE / "inputs" / brief).read_text(encoding="utf-8")
    task += "\nAssigned instructions in this workspace:\n\n"
    task += "".join(f"- `{name}`\n" for name in files)
    if passage:
        body = (HERE / "inputs" / passage).read_text(encoding="utf-8")
        if case == "engagement":
            # Match the displayed labels, without exposing the Markdown escape.
            body = body.replace("(a\\)", "(a)").replace("(b\\)", "(b)")
        task += "\n## Supplied passage\n\n" + body
    files["assignment.md"] = task.encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new run directory outside the tracked sources")
    parser.add_argument("--skills", type=Path, default=SKILLS, help="skills directory of the revision under test")
    parser.add_argument("--case", action="append", choices=CASES, help="default: all cases")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases = dict.fromkeys(args.case or CASES)
    packets = {case: packet(case, args.skills) for case in cases}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for case, files in packets.items():
        manifest[case] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        for attempt in range(1, args.repeats + 1):
            room = args.output / case / str(attempt)
            for name, data in files.items():
                target = room / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    record = {"repeats": args.repeats, "cases": manifest}
    (args.output / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(packets) * args.repeats} independent assignments under {args.output}")


if __name__ == "__main__":
    main()
