"""The agent guide's headline example runs as written, and the guide holds no version (#234)."""

import json
import re
from pathlib import Path

import pytest

from dol import TextFiles, wrap_kvs

GUIDE = Path(__file__).resolve().parents[2] / "CLAUDE.md"


def _guide_block(heading: str) -> str:
    """The first python block under ``heading`` in the guide."""
    if not GUIDE.exists():
        pytest.skip("an installed package has no guide beside it")
    text = GUIDE.read_text()
    section = text[text.index(heading) :]
    return re.search(r"```python\n(.*?)```", section, re.S).group(1)


def test_json_file_store_round_trips(tmp_path):
    JsonFileStore = wrap_kvs(
        TextFiles, value_decoder=json.loads, value_encoder=json.dumps
    )
    s = JsonFileStore(str(tmp_path))
    s["a"] = {"x": [1, 2]}
    assert s["a"] == {"x": [1, 2]}
    assert (tmp_path / "a").read_text() == '{"x": [1, 2]}'


def test_the_guides_building_stores_example_runs_as_written(tmp_path):
    code = _guide_block("## Core Pattern: Building Stores")
    scope = {}
    exec(code, scope)  # defines JsonFileStore and wraps instances
    s = scope["JsonFileStore"](str(tmp_path))
    s["k"] = {"a": 1}
    assert s["k"] == {"a": 1}


def test_the_guides_testing_example_runs_as_written(tmp_path):
    code = _guide_block("Always prototype with `dict`").replace(
        '"/data"', repr(str(tmp_path))
    )
    exec(code, {})


def test_guide_states_no_version():
    if not GUIDE.exists():
        pytest.skip("an installed package has no guide beside it")
    assert not re.search(r"Version \d+\.\d+", GUIDE.read_text())
