"""The agent guide's headline example runs as written, and the guide holds no version (#234)."""

import json
import re
from pathlib import Path

from dol import TextFiles, wrap_kvs

GUIDE = Path(__file__).resolve().parents[2] / "CLAUDE.md"


def test_json_file_store_round_trips(tmp_path):
    # the example under "Core Pattern: Building Stores"
    JsonFileStore = wrap_kvs(
        TextFiles, value_decoder=json.loads, value_encoder=json.dumps
    )
    s = JsonFileStore(str(tmp_path))
    s["a"] = {"x": [1, 2]}
    assert s["a"] == {"x": [1, 2]}
    assert (tmp_path / "a").read_text() == '{"x": [1, 2]}'


def test_guide_example_uses_text_files_and_states_no_version():
    if not GUIDE.exists():  # an installed package has no guide beside it
        return
    text = GUIDE.read_text()
    assert "wrap_kvs(TextFiles, value_decoder=json.loads" in text
    assert not re.search(r"Version \d+\.\d+", text)
