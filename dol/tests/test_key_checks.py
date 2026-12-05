"""Tests for dol.strict_keys: every refused shape raises before a file or folder is made."""

import os

import pytest

import dol.key_checks
from dol import Files, strict_keys
from dol.atomic import temp_name
from dol.filesys import KeyValidationError, mk_dirs_if_missing
from dol.key_checks import (
    hidden_name,
    key_problem,
    temp_file_shape,
)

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
    assert s["notes/a.txt"] == b"hi" and [k.replace(os.sep, "/") for k in s] == ["notes/a.txt"]
    del s["notes/a.txt"]


def test_default_files_behaviour_is_unchanged(tmp_path):
    plain = mk_dirs_if_missing(Files(str(tmp_path)))
    plain[".hidden"] = b"x"  # writable though invisible: what strict_keys is for
    assert (tmp_path / ".hidden").exists()


@pytest.mark.parametrize(
    "key",
    ["con", "NUL.txt", "Con.TXT", "a/com1.log", "COM0", "lpt0", "COM¹", "CONIN$",
     "con .txt", "a<b", "a:b", "NUL:stream", "x.", "x ", "a?b"],
)
def test_windows_rules(key):
    assert key_problem(key, windows=True)
    assert key_problem(key)  # portable by default
    assert key_problem(key, windows=False) is None  # POSIX-only: allowed


def test_posix_only_still_refuses_unstorable_names():
    assert key_problem("a\nb", windows=False)
    assert key_problem("a\x00b", windows=False)
    assert key_problem("x" * 300, windows=False)
    assert key_problem("é" * 200, windows=False)  # 400 bytes


@pytest.mark.parametrize("key", ["a.b", "file.name.txt", "~x", "a-b_c", "é"])
def test_ordinary_names_pass(key):
    assert key_problem(key) is None


def test_each_rule_alone():
    from dol.atomic import temp_name

    assert temp_file_shape(temp_name("x.json"))
    assert temp_file_shape("x.json") is None
    assert hidden_name(".git") and hidden_name("git") is None


def test_dict_methods_also_check(store):
    s, root = store
    assert s.get(".x", "dflt") == "dflt"
    assert s.pop(".x", "dflt") == "dflt"
    with pytest.raises(KeyValidationError):
        s.setdefault(".x", b"1")
    with pytest.raises(KeyValidationError):
        s.update({"ok": b"1", ".x": b"2"})
    assert not (root / ".x").exists()


def test_windows_backslash_is_a_separator():
    assert key_problem("a\\.git", windows=True)
    if os.sep == "/":
        assert key_problem("a\\.git", windows=False) is None  # one POSIX file name


def test_custom_rules_replace_the_defaults(tmp_path):
    s = strict_keys(mk_dirs_if_missing(Files(str(tmp_path))), rules=())
    s[".ok"] = b"x"
    assert s[".ok"] == b"x"


def test_wrapper_order_with_mk_dirs_either_way(tmp_path):
    s = mk_dirs_if_missing(strict_keys(Files(str(tmp_path))))
    with pytest.raises(KeyValidationError):
        s[".x/y"] = b"1"
    assert os.listdir(tmp_path) == []


def test_non_string_key_is_refused(store):
    s, _ = store
    with pytest.raises(KeyValidationError):
        s[3] = b"x"
