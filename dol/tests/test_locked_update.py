"""Tests for ``dol.locked_update`` (i2mint/dol#186): ``update_json``'s locked
read-modify-write, for one key of any read-write store."""

import contextlib
import os
import threading
import warnings

import pytest

from dol import JsonFiles, file_lock, locked_update


class _Recorder(dict):
    """A dict that logs reads and writes, and whether the lock was held for each."""

    def __init__(self, *args, lock_state):
        super().__init__(*args)
        self.log, self._lock_state = [], lock_state

    def __getitem__(self, k):
        self.log.append(("get", k, self._lock_state["held"]))
        return super().__getitem__(k)

    def __setitem__(self, k, v):
        self.log.append(("set", k, self._lock_state["held"]))
        super().__setitem__(k, v)


def _tracked_lock():
    state = {"held": False}

    @contextlib.contextmanager
    def lock():
        state["held"] = True
        try:
            yield True
        finally:
            state["held"] = False

    return state, lock


def test_reads_and_writes_inside_the_lock():
    state, lock = _tracked_lock()
    store = _Recorder({"k": {"n": 1}}, lock_state=state)
    assert locked_update(store, "k", lambda d: d.update(n=2), lock=lock()) is None
    assert store["k"] == {"n": 2}
    assert store.log[:2] == [("get", "k", True), ("set", "k", True)]


def test_missing_key_starts_from_default_and_a_no_op_writes_nothing():
    store = {}
    lock = threading.Lock()
    assert locked_update(store, "k", lambda d: len(d), lock=lock) == 0
    assert "k" not in store
    locked_update(store, "k", lambda lst: lst.append(1), lock=lock, default=list)
    assert store == {"k": [1]}


def test_default_none_requires_the_key():
    called = []
    with pytest.raises(KeyError, match="must exist"):
        locked_update({}, "k", called.append, lock=threading.Lock(), default=None)
    assert called == []


def test_a_failing_change_writes_nothing(tmp_path):
    # a file store reads a fresh copy: the mutation before the raise is never written
    store = JsonFiles(str(tmp_path))
    store["k.json"] = {"n": 1}

    def boom(d):
        d["n"] = 2
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        locked_update(store, "k.json", boom, lock=threading.Lock())
    assert store["k.json"] == {"n": 1}


def test_a_change_that_equals_but_differs_is_written(tmp_path):
    # 1 == True, but a store writes them differently (a dict store would not show it)
    store = JsonFiles(str(tmp_path))
    store["k.json"] = {"flag": 1}
    locked_update(
        store, "k.json", lambda d: d.update(flag=True), lock=threading.Lock()
    )
    assert store["k.json"]["flag"] is True


def test_an_immutable_value_is_refused():
    with pytest.raises(TypeError, match="in place"):
        locked_update({"k": "hello"}, "k", str.upper, lock=threading.Lock())


def test_a_stored_value_that_cannot_be_decoded_is_not_overwritten():
    class Undecodable(dict):
        def __getitem__(self, k):
            raise KeyError("payload")  # e.g. a value_decoder indexing a field

    store = Undecodable(k={"other": 1})
    with pytest.raises(KeyError, match="payload"):
        locked_update(store, "k", lambda d: d.update(a=1), lock=threading.Lock())
    assert dict.__getitem__(store, "k") == {"other": 1}


def test_other_read_errors_propagate():
    class Broken(dict):
        def __getitem__(self, k):
            raise PermissionError("denied")

    store = Broken()
    with pytest.raises(PermissionError):
        locked_update(store, "k", lambda d: d.update(a=1), lock=threading.Lock())
    assert dict.get(store, "k") is None  # nothing written over what was not read


def test_warns_when_the_lock_is_not_held():
    unheld = contextlib.nullcontext(False)
    with pytest.warns(UserWarning, match="could not hold the lock"):
        locked_update({}, "k", lambda d: d.update(a=1), lock=unheld)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        locked_update(
            {}, "k", lambda d: d.update(a=1), lock=contextlib.nullcontext(False),
            warn_unlocked=False,
        )
        locked_update({}, "k", lambda d: d.update(a=1), lock=contextlib.nullcontext())


def test_concurrent_updates_through_a_file_lock_lose_nothing(tmp_path):
    store = JsonFiles(str(tmp_path))
    path = os.path.join(str(tmp_path), "counter.json")

    def bump(d):
        d["n"] = d.get("n", 0) + 1

    def worker():
        for _ in range(25):
            locked_update(store, "counter.json", bump, lock=file_lock(path))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store["counter.json"] == {"n": 200}


def test_without_the_lock_the_same_updates_are_lost(tmp_path):
    # the control: this race does lose updates without a lock (the deterministic guard
    # that locked_update holds it is test_reads_and_writes_inside_the_lock)
    store = JsonFiles(str(tmp_path))
    barrier = threading.Barrier(8, timeout=30)

    def bump(d):
        n = d.get("n", 0)
        barrier.wait()  # every thread has read before any writes
        d["n"] = n + 1

    threads = [
        threading.Thread(
            target=locked_update,
            args=(store, "c.json", bump),
            kwargs={"lock": contextlib.nullcontext()},
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store["c.json"] == {"n": 1}
