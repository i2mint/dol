"""Compare-and-set and create-once writes (i2mint/dol#229)."""

import json
import os
import subprocess
import sys
import threading

import pytest

from dol.atomic import (
    KeyConflict,
    WriteConflict,
    create_once,
    put_if_match,
    sha256_version as content_hash,
)


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "doc.json")


def test_returns_opaque_content_hash_version(path):
    version = put_if_match(path, b"{}")
    assert version == content_hash(b"{}")
    with open(path, "rb") as fp:
        assert content_hash(fp.read()) == version


def test_if_none_match_creates_then_refuses(path):
    put_if_match(path, b"1", if_none_match=True)
    with pytest.raises(WriteConflict) as conflict:
        put_if_match(path, b"2", if_none_match=True)
    assert conflict.value.expected is None
    assert conflict.value.actual == content_hash(b"1")
    assert open(path, "rb").read() == b"1"


def test_if_match_accepts_current_and_refuses_stale(path):
    v1 = put_if_match(path, b"1")
    v2 = put_if_match(path, b"2", if_match=v1)
    with pytest.raises(WriteConflict) as conflict:
        put_if_match(path, b"3", if_match=v1)
    assert (conflict.value.expected, conflict.value.actual) == (v1, v2)
    assert conflict.value.key.endswith("doc.json")
    assert open(path, "rb").read() == b"2"


def test_if_match_on_a_missing_file_conflicts_and_creates_nothing(path):
    with pytest.raises(WriteConflict) as conflict:
        put_if_match(path, b"x", if_match="deadbeef")
    assert conflict.value.actual is None
    assert not os.path.exists(path)


def test_chunk_iterables_are_refused_before_anything_is_written(path):
    with pytest.raises(TypeError):
        put_if_match(path, (b for b in [b"a", b"b"]))
    with pytest.raises(TypeError):
        create_once(path, [b"a"])
    assert not os.path.exists(path)


def test_errors_are_value_errors_and_key_conflict_is_a_write_conflict(path):
    assert issubclass(WriteConflict, ValueError) and issubclass(
        KeyConflict, WriteConflict
    )


def test_unlocked_section_warns(path):
    class Unheld:
        held = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with pytest.warns(UserWarning, match="could not lock"):
        put_if_match(path, b"1", lock=Unheld())
    import contextlib
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        put_if_match(path, b"2", lock=contextlib.nullcontext())  # nested use


def test_error_key_is_the_callers_path(tmp_path):
    (tmp_path / "t").mkdir()
    p = str(tmp_path / "t" / ".." / "x")
    put_if_match(p, b"1")
    with pytest.raises(WriteConflict) as conflict:
        put_if_match(p, b"2", if_none_match=True)
    assert conflict.value.key == p


def test_conditions_are_exclusive(path):
    with pytest.raises(ValueError):
        put_if_match(path, b"x", if_match="v", if_none_match=True)


def test_custom_version_seam(path):
    version = put_if_match(path, b"abc", version=len)
    assert version == 3
    put_if_match(path, b"abcd", if_match=3, version=len)
    with pytest.raises(WriteConflict):
        put_if_match(path, b"z", if_match=3, version=len)


def test_create_once(path):
    assert create_once(path, b"x") is True
    assert create_once(path, b"x") is False
    with pytest.raises(KeyConflict) as conflict:
        create_once(path, b"y")
    assert conflict.value.key.endswith("doc.json")
    assert open(path, "rb").read() == b"x"


def test_no_temp_files_are_left(path):
    put_if_match(path, b"1")
    with pytest.raises(WriteConflict):
        put_if_match(path, b"2", if_none_match=True)
    left = set(os.listdir(os.path.dirname(path))) - {"doc.json", "doc.json.lock"}
    assert not left  # no temp litter


def _slow_version(data):
    import time

    time.sleep(0.002)  # widen the read-check-write window: no lock => lost updates
    return content_hash(data)


def test_threads_never_lose_an_update(path):
    put_if_match(path, b"0", if_none_match=True, version=_slow_version)
    n_threads, per_thread = 6, 15

    def worker():
        done = 0
        while done < per_thread:
            stored = open(path, "rb").read()
            try:
                put_if_match(
                    path,
                    str(int(stored) + 1).encode(),
                    if_match=content_hash(stored),
                    version=_slow_version,
                )
                done += 1
            except WriteConflict:
                pass

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert int(open(path, "rb").read()) == n_threads * per_thread


_CHILD = """
import sys
from dol.atomic import WriteConflict, put_if_match
from dol.atomic import sha256_version as content_hash
path = sys.argv[1]
done = 0
while done < 10:
    stored = open(path, 'rb').read()
    try:
        put_if_match(path, str(int(stored) + 1).encode(), if_match=content_hash(stored))
        done += 1
    except WriteConflict:
        pass
"""


def test_processes_never_lose_an_update(path):
    put_if_match(path, b"0", if_none_match=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    procs = [
        subprocess.Popen([sys.executable, "-c", _CHILD, path], env=env)
        for _ in range(4)
    ]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0, 0]
    assert int(open(path, "rb").read()) == 40


def test_create_once_race_has_one_winner(path):
    results = []

    def worker(i):
        try:
            results.append(create_once(path, f"v{i}".encode()))
        except KeyConflict:
            results.append("conflict")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results.count(True) == 1 and results.count(False) == 0
    assert results.count("conflict") == 7


def _conflicting_write(path):
    """Runs in a worker process: a create-once write that finds the key taken."""
    put_if_match(path, b"1", if_none_match=True)
    put_if_match(path, b"2", if_none_match=True)


def test_conflicts_survive_pickling(path):
    import pickle

    for error in (WriteConflict("k", "v1", "v2"), KeyConflict("k", "v2")):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error)
        assert (copy.key, copy.expected, copy.actual) == (
            error.key,
            error.expected,
            error.actual,
        )
        assert str(copy) == str(error)


def test_conflict_raised_in_a_worker_process_reaches_the_parent(path):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1) as pool:
        with pytest.raises(WriteConflict) as conflict:
            pool.submit(_conflicting_write, path).result()
    assert conflict.value.key == path


def test_pickling_keeps_extra_attributes():
    import pickle

    error = WriteConflict("k", "v1", "v2")
    error.context = "while saving"
    assert pickle.loads(pickle.dumps(error)).context == "while saving"
