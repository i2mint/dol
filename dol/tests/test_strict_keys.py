"""Tests for dol.strict_keys: every refused shape raises before a file or folder is made."""

import os

import pytest

from dol import Files, strict_keys
from dol.atomic import temp_name
from dol.filesys import KeyValidationError, mk_dirs_if_missing
from dol.strict_keys import key_problem

BAD_KEYS = [
    ".x",
    "a/.git/b",
    "a//b",
    "a/",
    "./a",
    "a/./b",
    "a/../b",
    "/abs",
    "",
    "a/" + temp_name("data.json"),
]


@pytest.fixture
def store(tmp_path):
    return strict_keys(mk_dirs_if_missing(Files(str(tmp_path)))), tmp_path


@pytest.mark.parametrize("key", BAD_KEYS)
def test_refused_keys_raise_before_anything_is_made(store, key):
    s, root = store
    with pytest.raises(KeyValidationError):
        s[key] = b"x"
    with pytest.raises(KeyValidationError):
        s[key]
    with pytest.raises(KeyValidationError):
        del s[key]
    assert key not in s
    assert os.listdir(root) == []


def test_good_keys_roundtrip(store):
    s, root = store
    s["notes/a.txt"] = b"hi"
    assert s["notes/a.txt"] == b"hi" and list(s) == ["notes/a.txt"]
    del s["notes/a.txt"]


def test_default_files_behaviour_is_unchanged(tmp_path):
    plain = mk_dirs_if_missing(Files(str(tmp_path)))
    plain[".hidden"] = b"x"  # writable though invisible: what strict_keys is for
    assert (tmp_path / ".hidden").exists()


@pytest.mark.parametrize(
    "key", ["con", "NUL.txt", "a/com1.log", "a<b", "a:b", "x.", "x "]
)
def test_windows_rules_when_asked(key):
    assert key_problem(key, windows=True)
    assert key_problem(key, windows=False) is None or key in ("x.", "x ")


def test_windows_backslash_is_a_separator():
    assert key_problem("a\\.git", windows=True)


def test_custom_rules_replace_the_defaults(tmp_path):
    s = strict_keys(mk_dirs_if_missing(Files(str(tmp_path))), rules=())
    s[".ok"] = b"x"
    assert s[".ok"] == b"x"


def test_non_string_key_is_refused(store):
    s, _ = store
    with pytest.raises(KeyValidationError):
        s[3] = b"x"
