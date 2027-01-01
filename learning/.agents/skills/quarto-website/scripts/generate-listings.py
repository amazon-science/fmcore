"""Pre-render script: scans for textbook chapters and generates a YAML listing file.

A "textbook chapter" is a .qmd file at modules/Module/Chapter.qmd that:
  1. Has a `title:` field in its YAML front matter
  2. Has a companion folder (modules/Module/Chapter/) containing _0*.qmd section files

This script writes chapters.yml which index.qmd uses as its listing contents.
"""

from fnmatch import fnmatchcase
import glob
import os
import yaml


def extract_title(qmd_path: str) -> str:
    """Extract the title from a .qmd file's YAML front matter."""
    with open(qmd_path, "r") as f:
        in_frontmatter = False
        for line in f:
            stripped = line.strip()
            if stripped == "---":
                if not in_frontmatter:
                    in_frontmatter = True
                    continue
                else:
                    break
            if in_frontmatter and stripped.startswith("title:"):
                title = stripped[len("title:"):].strip().strip('"').strip("'")
                return title
    return ""


def find_textbook_chapters():
    """Find all valid textbook chapters and return them grouped by topic."""
    with open("_quarto.yml", encoding="utf-8") as project_file:
        render = yaml.safe_load(project_file)["project"].get("render", [])
    if isinstance(render, str):
        render = [render]
    excluded = [pattern[1:] for pattern in render if pattern.startswith("!")]
    topics = {}
    for qmd in sorted(glob.glob("modules/*/*.qmd")):
        if any(fnmatchcase(qmd, pattern) for pattern in excluded):
            continue
        basename = os.path.basename(qmd)
        if basename.startswith("_") or basename == "index.qmd":
            continue

        chapter_dir = os.path.splitext(qmd)[0]
        section_files = glob.glob(os.path.join(chapter_dir, "_0*.qmd"))
        if len(section_files) == 0:
            continue

        title = extract_title(qmd)
        if not title:
            continue

        topic = os.path.basename(os.path.dirname(qmd))
        if topic == "testing":
            topic = "TESTING"
        if topic not in topics:
            topics[topic] = []

        topics[topic].append({
            "title": title,
            "path": chapter_dir + ".html",
            "categories": [topic],
        })

    return topics


def main():
    topics = find_textbook_chapters()

    items = []
    for topic in sorted(topics, key=str.casefold):
        for chapter in sorted(topics[topic], key=lambda item: item["title"].casefold()):
            items.append(chapter)

    with open("chapters.yml", "w") as f:
        yaml.dump(items, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print(f"Generated chapters.yml with {len(items)} chapters across {len(topics)} topics")


if __name__ == "__main__":
    main()
