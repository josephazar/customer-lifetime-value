"""Content gate for the course. Run from the repository root:

    python scripts/verify_content.py

It checks, without executing anything:

1. every lesson in curriculum.yaml exists and its title starts with its id;
2. every notebook is fully executed, top to bottom, with no error outputs;
3. every lesson has the headings the lesson standard requires;
4. no blocked terms appear anywhere (an optional local list);
5. no absolute local paths or raw NumPy reprs leak into outputs;
6. every relative link in Markdown files and notebook Markdown resolves;
7. every notebook declares the portable `python3` kernelspec.

It exits with status 1 if any check fails, and prints a size and content table per lesson.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_HEADINGS = {
    "new": ["## What you will learn", "## Common mistakes", "## Try it yourself", "## Key takeaways", "## References"],
    "ported": ["## What you will learn", "## Try it yourself", "## Key takeaways", "## References"],
}

# Optional extra terms to block, one per line, read from a local file that is not part of the
# repository. Lines starting with "i:" are matched case-insensitively.
EXTRA_TERMS_FILE = ROOT / "private_notes" / "blocked_terms.txt"


def load_blocked_terms() -> list[re.Pattern]:
    if not EXTRA_TERMS_FILE.exists():
        return []
    patterns = []
    for line in EXTRA_TERMS_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("i:"):
            patterns.append(re.compile(rf"\b{re.escape(line[2:])}\b", re.I))
        else:
            patterns.append(re.compile(rf"\b{re.escape(line)}\b"))
    return patterns


BLOCKED = load_blocked_terms()
LOCAL_PATH = re.compile(r"/Users/[A-Za-z]|/home/[a-z]|[A-Z]:\\\\Users")
NUMPY_REPR = re.compile(r"\bnp\.(float|int|bool_)\d*\(")
MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")

TEXT_SUFFIXES = {".md", ".py", ".yaml", ".yml", ".txt", ".cfg", ".toml", ".json"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", "processed", "raw", "outputs", "private_notes"}


def iter_files(suffixes: set[str]):
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in suffixes and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            yield p


def notebook_text(nb: dict) -> tuple[list[str], list[str], list[str]]:
    """Return (markdown sources, code sources, text outputs) of a notebook."""
    md, code, outs = [], [], []
    for c in nb["cells"]:
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        (md if c["cell_type"] == "markdown" else code).append(src)
        for o in c.get("outputs", []):
            if "text" in o:
                outs.append("".join(o["text"]) if isinstance(o["text"], list) else o["text"])
            for key in ("text/plain", "text/markdown", "text/html"):
                v = o.get("data", {}).get(key)
                if v:
                    outs.append("".join(v) if isinstance(v, list) else v)
            if o.get("output_type") == "error":
                outs.append(o.get("ename", "") + ": " + o.get("evalue", ""))
    return md, code, outs


def check_links(text: str, base: Path, where: str, failures: list[str]) -> None:
    for target in MD_LINK.findall(text):
        if re.match(r"^(https?:|mailto:|#)", target):
            continue
        path = target.split("#")[0]
        if not path:
            continue
        if not (base / path).exists():
            failures.append(f"broken link in {where}: {target}")


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []
    cur = yaml.safe_load((ROOT / "curriculum.yaml").read_text())
    lessons = [lesson for part in cur["parts"] for lesson in part["lessons"]]

    # 1-3: lessons
    table = []
    for lesson in lessons:
        path = ROOT / lesson["path"]
        if not path.exists():
            failures.append(f"missing lesson {lesson['id']}: {lesson['path']}")
            continue
        nb = json.loads(path.read_text())
        md, code, outs = notebook_text(nb)
        first = md[0] if md else ""
        if not first.startswith(f"# {lesson['id']} "):
            failures.append(f"{lesson['id']}: title must start with '# {lesson['id']} '")
        headings = {line.strip() for s in md for line in s.splitlines() if line.startswith("## ")}
        for h in REQUIRED_HEADINGS[lesson["origin"]]:
            if h not in headings:
                failures.append(f"{lesson['id']}: missing heading '{h}'")
        figures = sum(1 for c in nb["cells"] for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        words = sum(len(s.split()) for s in md)
        plain = sum(s.count("In plain words") for s in md)
        em = sum(s.count("—") for s in md)
        if lesson["origin"] == "new":
            if figures < 3:
                warnings.append(f"{lesson['id']}: only {figures} figures")
            if plain == 0:
                warnings.append(f"{lesson['id']}: no 'In plain words' line")
            if em:
                warnings.append(f"{lesson['id']}: {em} em dashes in markdown")
        table.append((lesson["id"], len(nb["cells"]), len(code), words, figures, plain, em, lesson["tier"], lesson["origin"]))

    # 2, 4, 5, 6, 7: every notebook
    for path in sorted(list((ROOT / "notebooks").rglob("*.ipynb")) + list((ROOT / "case_studies").rglob("*.ipynb"))):
        if ".ipynb_checkpoints" in path.parts:
            continue
        rel = path.relative_to(ROOT)
        nb = json.loads(path.read_text())
        counts = [c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code"]
        if any(x is None for x in counts):
            failures.append(f"{rel}: has unexecuted code cells")
        elif counts != list(range(1, len(counts) + 1)):
            failures.append(f"{rel}: execution counts are not 1..n (not one clean top-to-bottom run)")
        if any(o.get("output_type") == "error" for c in nb["cells"] for o in c.get("outputs", [])):
            failures.append(f"{rel}: contains an error output")
        if nb.get("metadata", {}).get("kernelspec", {}).get("name") != "python3":
            failures.append(f"{rel}: kernelspec must be 'python3'")
        md, code, outs = notebook_text(nb)
        for label, texts in (("markdown", md), ("code", code), ("output", outs)):
            blob = "\n".join(texts)
            for pat in BLOCKED:
                for m in set(pat.findall(blob)):
                    failures.append(f"{rel}: blocked term '{m}' in {label}")
            m = LOCAL_PATH.search(blob)
            if m:
                failures.append(f"{rel}: absolute local path in {label}: ...{blob[max(0, m.start()-20):m.end()+30]!r}")
        m = NUMPY_REPR.search("\n".join(outs))
        if m:
            failures.append(f"{rel}: NumPy repr leaked into an output: {m.group(0)}")
        for s in md:
            check_links(s, path.parent, str(rel), failures)
        size_mb = path.stat().st_size / 1e6
        if size_mb > 6:
            failures.append(f"{rel}: {size_mb:.1f} MB is too large (limit 6 MB)")
        elif size_mb > 3:
            warnings.append(f"{rel}: {size_mb:.1f} MB")

    # 4, 6: text files
    for path in iter_files(TEXT_SUFFIXES):
        rel = path.relative_to(ROOT)
        if rel.as_posix() == "scripts/verify_content.py":
            continue
        text = path.read_text(errors="ignore")
        for pat in BLOCKED:
            for m in set(pat.findall(text)):
                failures.append(f"{rel}: blocked term '{m}'")
        if path.suffix == ".md":
            check_links(text, path.parent, str(rel), failures)

    print(f"{'id':<5} {'cells':>5} {'code':>5} {'md words':>8} {'figs':>5} {'plain':>5} {'em-':>4}  tier  origin")
    for row in table:
        print(f"{row[0]:<5} {row[1]:>5} {row[2]:>5} {row[3]:>8} {row[4]:>5} {row[5]:>5} {row[6]:>4}  {row[7]:<5} {row[8]}")
    print()
    for w in warnings:
        print(f"WARN  {w}")
    for f in failures:
        print(f"FAIL  {f}")
    print(f"\n{len(failures)} failures, {len(warnings)} warnings")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
