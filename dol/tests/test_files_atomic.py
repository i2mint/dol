"""Tests for ``Files(rootdir, atomic=True)`` (i2mint/dol#213, #210): writes through a
temporary file and a rename, so a killed write keeps the old value and a concurrent
reader never sees a partial one."""

import functools
import os
import subprocess
import sys
import textwrap
import threading

import pytest

from dol import Files, JsonFiles, TextFiles, atomic_write, interrupted_writes
from dol.atomic import DFLT_RETRY, TEMP_NAME_PATTERN
from dol.filesys import mk_dirs_if_missing

OLD, NEW = b"o" * 100_000, b"n" * 100_000

# A child that writes NEW through an atomic store, stops half way (after the temp file
# holds the first half), says so, and waits to be killed. Disable buffering in the
# child so even a buffer larger than the first chunk cannot hide it from the parent.
_HALF_WRITER = textwrap.dedent(
    """
    import sys, time
    from functools import partial
    from unittest.mock import patch
    from dol import Files, atomic

    def half_then_hang(data, who):
        def chunks():
            yield data[: len(data) // 2]
            print("half", flush=True)
            time.sleep(60)
            yield data[len(data) // 2 :]
        return chunks()

    atomic._as_chunks = half_then_hang
    with patch.object(atomic.os, "fdopen", partial(atomic.os.fdopen, buffering=0)):
        Files(sys.argv[1], atomic=True)["k"] = b"n" * 100_000
    """
)


def test_a_write_killed_half_way_leaves_the_old_value_whole(tmp_path):
    s = Files(str(tmp_path), atomic=True)
    s["k"] = OLD
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    child = subprocess.Popen(
        [sys.executable, "-c", _HALF_WRITER, str(tmp_path)],
        stdout=subprocess.PIPE,
        env=env,
    )
    try:
        assert child.stdout.readline().strip() == b"half"  # \r\n on Windows
        (temp,) = interrupted_writes(tmp_path)  # the half-written value, beside k
        assert os.path.getsize(temp) == len(NEW) // 2
    finally:
        child.kill()
        child.wait()
        child.stdout.close()
    assert s["k"] == OLD
    assert list(s) == ["k"]  # the temp left behind is not a key
    s["k"] = NEW  # and does not get in the way of the next write
    assert s["k"] == NEW


def test_a_concurrent_reader_never_sees_a_partial_value(tmp_path):
    s = Files(str(tmp_path), atomic=True)
    s["k"] = OLD
    seen, done = set(), threading.Event()

    def write():
        try:
            for i in range(200):
                s["k"] = NEW if i % 2 else OLD
        finally:
            done.set()

    writer = threading.Thread(target=write)
    writer.start()
    reads = 0
    while not done.is_set() or reads < 50:
        seen.add(s["k"])
        reads += 1
    writer.join()
    assert seen <= {OLD, NEW}


def test_atomic_sets_the_write_and_its_companion_defaults(tmp_path):
    s = Files(str(tmp_path), atomic=True)
    assert s._write is atomic_write
    assert s._read_retry is DFLT_RETRY
    assert s._strict_key_errors is True
    plain = Files(str(tmp_path))  # the default is unchanged
    assert (plain._write, plain._read_retry, plain._strict_key_errors) == (
        None,
        None,
        False,
    )


def test_explicit_read_options_win_over_the_atomic_defaults(tmp_path):
    s = Files(str(tmp_path), atomic=True, read_retry=None, strict_key_errors=False)
    assert s._write is atomic_write
    assert (s._read_retry, s._strict_key_errors) == (None, False)


@pytest.mark.parametrize(
    "conflict",
    [
        {"write_func": functools.partial(atomic_write, fsync=True)},
        {"write_open_kwargs": {"opener": None}},
    ],
)
def test_atomic_refuses_another_way_of_writing(tmp_path, conflict):
    with pytest.raises(ValueError, match="atomic=True"):
        Files(str(tmp_path), atomic=True, **conflict)


def test_strict_errors_under_atomic(tmp_path):
    s = Files(str(tmp_path), atomic=True)
    with pytest.raises(KeyError):
        s["missing"]
    with pytest.raises(KeyError):  # a key outside the root is still refused
        s["../escape"] = b"x"
    assert not (tmp_path.parent / "escape").exists()
    with pytest.raises(TypeError):  # a failure other than "missing" is itself
        s["k"] = "not bytes"
    with pytest.raises(KeyError):  # where the default store calls it a KeyError
        Files(str(tmp_path))["k"] = "not bytes"


def test_text_and_json_stores_write_atomically(tmp_path, monkeypatch):
    from dol import atomic

    calls = []
    real = atomic.os.replace
    monkeypatch.setattr(atomic.os, "replace", lambda *a: calls.append(a) or real(*a))
    t = TextFiles(str(tmp_path), atomic=True)
    t["a.txt"] = "hé"
    j = JsonFiles(str(tmp_path), atomic=True)
    j["b.json"] = {"x": 1}
    assert (t["a.txt"], j["b.json"]) == ("hé", {"x": 1})
    assert len(calls) == 2  # each went through a rename


def test_folders_are_made_by_mk_dirs_if_missing(tmp_path):
    s = mk_dirs_if_missing(Files)(str(tmp_path), atomic=True)
    key = os.path.join("a", "b", "k")  # keys use os.sep
    s[key] = b"v"
    assert s[key] == b"v"
    assert list(s) == [key]


def test_temps_are_skipped_even_when_hidden_files_are_listed(tmp_path):
    for name in ("k", ".k.0123abcd.tmp", ".hidden"):
        (tmp_path / name).write_bytes(b"")
    assert TEMP_NAME_PATTERN.fullmatch(".k.0123abcd.tmp")
    assert sorted(Files(str(tmp_path), atomic=True, include_hidden=True)) == [
        ".hidden",
        "k",
    ]
    assert sorted(Files(str(tmp_path), atomic=True)) == ["k"]
    # without atomic=True, include_hidden=True lists every hidden file, as before
    assert ".k.0123abcd.tmp" in Files(str(tmp_path), include_hidden=True)
    assert ".k.0123abcd.tmp" in list(Files(str(tmp_path), include_hidden=True))
