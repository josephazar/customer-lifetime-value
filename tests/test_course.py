"""Fast structural tests for the course. Run with: pytest -q tests"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CURRICULUM = yaml.safe_load((ROOT / "curriculum.yaml").read_text())
LESSONS = [lesson for part in CURRICULUM["parts"] for lesson in part["lessons"]]


def test_lesson_ids_are_unique_and_ordered():
    ids = [lesson["id"] for lesson in LESSONS]
    assert len(ids) == len(set(ids))
    keys = [tuple(int(x) for x in i.split(".")) for i in ids]
    assert keys == sorted(keys)


def test_every_lesson_file_exists_and_matches_its_folder():
    for lesson in LESSONS:
        path = ROOT / lesson["path"]
        assert path.exists(), lesson["path"]
        part = lesson["id"].split(".")[0]
        assert path.parent.name.startswith(f"0{part}_"), (lesson["id"], lesson["path"])


def test_every_case_study_target_exists():
    for cs in CURRICULUM["case_studies"]:
        assert (ROOT / cs["path"]).exists(), cs["path"]


def test_every_notebook_in_the_tree_is_in_the_curriculum():
    listed = {lesson["path"] for lesson in LESSONS}
    found = {p.relative_to(ROOT).as_posix() for p in (ROOT / "notebooks").rglob("*.ipynb")
             if ".ipynb_checkpoints" not in p.parts}
    assert found == listed, sorted(found ^ listed)


def test_notebooks_are_valid_json_with_python3_kernel():
    for lesson in LESSONS:
        nb = json.loads((ROOT / lesson["path"]).read_text())
        assert nb["metadata"]["kernelspec"]["name"] == "python3", lesson["path"]


def test_content_gate_passes():
    spec = importlib.util.spec_from_file_location("verify_content", ROOT / "scripts" / "verify_content.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
