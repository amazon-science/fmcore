"""Prepare fresh, model-independent packets for chapter worker and reader tests."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[2]
WRITING = "writing-rules/SKILL.md"
WORDING = "chapter-edit/prompts/section-review.md"
ENGAGEMENT = "chapter-edit/prompts/engagement-review.md"
WRITER = "chapter-write/SKILL.md"
BUS_CONTROL = "You replay the traveler’s request alongside 3 other translation requests, using the same arrival times in both tests."
BUS_PURPOSE = "**Could running several requests together finish the group sooner and still make the person first in line wait longer?**"
BUS_QUESTION = "What can you tell so far about what the 2 tests are meant to find out?"
REGION_QUESTION = "What is the chance that the order selected for the check was returned?"
REGION_DRAWS = {
    "region-1": "For her check, the manager draws 1 order at random from the region’s file. Every order in the file has the same chance of being drawn.",
    "region-2": "For her check, the manager draws 1 store at random, giving each store the same chance. She then draws 1 of that store’s orders, giving each of its orders the same chance.",
    "region-3": "For her check, the manager reviews the single order chosen by the regional audit system.",
}
CASES = {
    "design": ("design-assignment.md", None, ("chapter-write/prompts/running-example.md", WRITING)),
    "engagement": ("engagement-assignment.md", "bus-opening.md", (ENGAGEMENT,)),
    "wording": ("wording-assignment.md", "bus-opening.md", (WORDING, WRITING)),
    "references": ("wording-assignment.md", "reference-passage.md", (WORDING, WRITING)),
    "references-2": ("wording-assignment.md", "reference-passage.md", (WORDING, WRITING)),
    "service-note-1": ("service-assignment.md", "service-note-1.md", (WORDING, WRITING)),
    "service-note-2": ("service-assignment.md", "service-note-2.md", (WORDING, WRITING)),
    "region-write": ("region-write.md", None, (WRITER, WRITING)),
}
for version in (1, 2):
    CASES[f"dispatch-wording-{version}"] = ("dispatch-wording.md", None, (WORDING, WRITING))
    CASES[f"dispatch-engagement-{version}"] = ("dispatch-engagement.md", None, (ENGAGEMENT,))
LEARNER_CASES = ("bus-read-1", "bus-read-2", *REGION_DRAWS)


def fixture(name):
    return (HERE / "inputs" / name).read_text(encoding="utf-8")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Fixture must contain this span exactly once: {old}")
    return text.replace(old, new)


def bus_versions():
    original = fixture("bus-opening.md")
    moved = replace_once(original, " " + BUS_PURPOSE, "")
    moved = replace_once(moved, BUS_CONTROL, BUS_PURPOSE + " " + BUS_CONTROL)
    repeated_later = replace_once(original, BUS_CONTROL, BUS_CONTROL + " " + BUS_PURPOSE)
    return original, moved, repeated_later


def through_control(opening):
    # Stop immediately after the first experimental control, including its period.
    return opening[:opening.index(BUS_CONTROL) + len(BUS_CONTROL)]


def learner_packet(case):
    if case in REGION_DRAWS:
        prior = "You know how to calculate percentages."
        passage = fixture("region-body.md").strip() + "\n\n" + REGION_DRAWS[case]
        question = REGION_QUESTION
    else:
        prior = "You use PyTorch and know what a GPU does."
        original, moved, _ = bus_versions()
        passage = through_control(original if case == "bus-read-1" else moved)
        question = BUS_QUESTION
    paragraphs = "\n\n".join(f"P{i}. {p}" for i, p in enumerate(passage.split("\n\n"), 1))
    task = (
        f"# Read the passage\n\n{prior} Read down to the question. Answer in your own words. "
        "Show how you got there, quote the words you used, and say where you had to guess, if anywhere.\n\n"
        f"{paragraphs}\n\n{question}\n"
    )
    return {"assignment.md": task.encode()}


def packet(case, skills):
    if case in LEARNER_CASES:
        return learner_packet(case)
    brief, passage, rules = CASES[case]
    files = {f".agents/skills/{p}": (skills / p).read_bytes() for p in rules}
    task = fixture(brief)
    task += "\nAssigned instructions in this workspace:\n\n"
    task += "".join(f"- `{name}`\n" for name in files)
    body = fixture(passage) if passage else ""
    if case == "engagement":
        # Match the displayed labels, without exposing the Markdown escape.
        body = body.replace("(a\\)", "(a)").replace("(b\\)", "(b)")
    if case == "references-2":
        body = replace_once(body, "Compare (b) with (c)", "Compare (a) with (c)")
    if case.startswith("dispatch-"):
        version = case[-1]
        # Keep the comparison of services identical across narrative first readings.
        options = "2" if case.startswith("dispatch-engagement-") else version
        body = fixture(f"dispatch-scene-{version}.md") + "\n" + fixture(f"dispatch-options-{options}.md")
    if body:
        task += "\n## Supplied passage\n\n" + body
    files["assignment.md"] = task.encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new run directory outside the tracked sources")
    parser.add_argument("--skills", type=Path, default=SKILLS, help="skills directory of the revision under test")
    available = (*CASES, *LEARNER_CASES)
    parser.add_argument("--case", action="append", choices=available, help="default: all cases")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cases = dict.fromkeys(args.case or available)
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
