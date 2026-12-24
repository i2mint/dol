"""Tests of ``dol.util.Pipe``: what is raised when a step fails."""

import json
import sys

import pytest

from dol import Pipe


def boom(x):
    raise ValueError("boom")


def test_a_failing_step_raises_its_own_error():
    pipe = Pipe(str.strip, json.loads)
    with pytest.raises(json.JSONDecodeError) as excinfo:
        pipe("  {not json  ")
    error = excinfo.value
    assert error.pos == 1 and error.doc == "{not json"
    assert error.error_context["Pipe"] is pipe
    assert error.error_context["func_index"] == 1
    assert error.error_context["func"] is json.loads
    assert error.error_context["func_input"] == "{not json"


def test_a_failing_first_step_raises_its_own_error():
    pipe = Pipe(bytes.decode, str.upper)
    with pytest.raises(UnicodeDecodeError) as excinfo:
        pipe(b"\xff")
    assert excinfo.value.error_context["func_index"] == 0
    assert excinfo.value.error_context["args"] == (b"\xff",)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="notes came with Python 3.11")
def test_the_error_has_a_note_that_says_where():
    with pytest.raises(ValueError) as excinfo:
        Pipe(abs, boom)(-3)
    (note,) = excinfo.value.__notes__
    assert str(excinfo.value) == "boom"
    assert "boom(x) (index=1)" in note and "on input 3" in note


@pytest.mark.skipif(sys.version_info < (3, 11), reason="notes came with Python 3.11")
def test_the_note_stays_short_for_a_long_input():
    with pytest.raises(ValueError) as excinfo:
        Pipe(lambda x, *_, y: x, boom)("a" * 10_000, *range(5_000), y="b" * 10_000)
    (note,) = excinfo.value.__notes__
    assert len(note) < 1000 and "boom(x) (index=1)" in note


def test_nested_pipes_keep_the_innermost_context():
    inner = Pipe(abs, boom)
    with pytest.raises(ValueError) as excinfo:
        Pipe(str.strip, int, inner)(" -3 ")
    assert excinfo.value.error_context["Pipe"] is inner
    assert excinfo.value.error_context["func_input"] == 3


def test_an_input_whose_repr_fails_does_not_replace_the_error():
    class BadRepr:
        def __repr__(self):
            raise RuntimeError("no repr")

    with pytest.raises(ValueError, match="boom"):
        Pipe(BadRepr, boom)()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="exceptions have no notes")
def test_an_error_object_raised_again_has_each_note_once():
    error = ValueError("one object")

    def step(x):
        raise error

    pipe = Pipe(step, str)
    for x in (1, 1, 2, 1):
        with pytest.raises(ValueError):
            pipe(x)
    assert len(error.__notes__) == 2  # on 1, and on 2
    assert error.error_context["args"] == (1,)
