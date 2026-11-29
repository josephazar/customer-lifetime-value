"""Execute course notebooks in place, each from its own folder, the way a reader runs them.

Examples (from the repository root):

    python scripts/run_notebooks.py --tier fast          # quick lessons only
    python scripts/run_notebooks.py --tier all           # every lesson
    python scripts/run_notebooks.py --ids 1.1 4.3        # selected lessons
    python scripts/run_notebooks.py --tier all --case-studies   # also the download-backed case studies
    python scripts/run_notebooks.py --ids cs.4                  # one case study

Lessons and case studies are listed in curriculum.yaml. Case studies that ship their data
(tier fast or slow) run with the lessons; those that need a download into data/raw/
(tier data, see data/README.md) run only with --case-studies.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
import yaml
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]


def load_lessons() -> tuple[list[dict], list[dict]]:
    cur = yaml.safe_load((ROOT / "curriculum.yaml").read_text())
    lessons = [lesson for part in cur["parts"] for lesson in part["lessons"]]
    return lessons, cur.get("case_studies", [])


def execute(path: Path, kernel: str, timeout: int) -> tuple[bool, float, str]:
    nb = nbformat.read(path, as_version=4)
    ep = ExecutePreprocessor(timeout=timeout, kernel_name=kernel)
    start = time.time()
    try:
        ep.preprocess(nb, {"metadata": {"path": str(path.parent)}})
        ok, msg = True, ""
    except CellExecutionError as exc:
        # Report the exception name, value and the end of the traceback, not just the last line.
        lines = [ln for ln in str(exc).splitlines() if ln.strip()]
        ename = getattr(exc, "ename", "") or "CellExecutionError"
        evalue = getattr(exc, "evalue", "") or ""
        text = str(exc)
        cell_head = []
        if "------------------" in text:
            cell_head = [ln for ln in text.split("------------------")[1].splitlines() if ln.strip()][:3]
        msg = (f"{ename}: {evalue}"[:400] + "\n        in the cell starting: " + " | ".join(cell_head)
               + "\n        " + "\n        ".join(lines[-12:]))
        ok = False
    elapsed = time.time() - start
    # The kernelspec stays portable whatever kernel ran the notebook.
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
    if ok:
        nbformat.write(nb, path)
    return ok, elapsed, msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=["fast", "slow", "all"], default="fast")
    ap.add_argument("--ids", nargs="*", help="lesson ids such as 1.1 4.3 (overrides --tier)")
    ap.add_argument("--case-studies", action="store_true", help="also run case-study notebooks (needs data/raw)")
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel name (default: python3)")
    ap.add_argument("--timeout", type=int, default=900, help="per-cell timeout in seconds")
    args = ap.parse_args()

    lessons, case_studies = load_lessons()
    if args.ids:
        chosen = [lesson for lesson in lessons if lesson["id"] in set(args.ids)]
        missing = set(args.ids) - {lesson["id"] for lesson in chosen} - {cs["id"] for cs in case_studies}
        if missing:
            print(f"Unknown lesson ids: {sorted(missing)}")
            return 2
    elif args.tier == "all":
        chosen = list(lessons)
    else:
        chosen = [lesson for lesson in lessons if lesson["tier"] == args.tier]

    targets = [(lesson["id"], ROOT / lesson["path"]) for lesson in chosen]
    for cs in case_studies:
        if not cs["path"].endswith(".ipynb"):
            continue
        ships_data = cs["tier"] in ("fast", "slow")
        if args.ids:
            wanted = cs["id"] in set(args.ids)
        else:
            wanted = (ships_data and (args.tier == "all" or cs["tier"] == args.tier)) or \
                     (args.case_studies and not ships_data)
        if wanted:
            targets.append((cs["id"], ROOT / cs["path"]))

    failures = []
    for lesson_id, path in targets:
        ok, elapsed, msg = execute(path, args.kernel, args.timeout)
        status = "ok  " if ok else "FAIL"
        print(f"[{status}] {lesson_id:<6} {elapsed:7.1f}s  {path.relative_to(ROOT)}" + (f"\n        {msg}" if msg else ""))
        if not ok:
            failures.append(lesson_id)

    print(f"\n{len(targets) - len(failures)} of {len(targets)} notebooks executed cleanly.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
