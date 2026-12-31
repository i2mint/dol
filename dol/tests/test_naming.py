"""Prefixes and literal separators in naming templates."""

import pytest

from dol.naming import StrTupleDict, StrTupleDictWithPrefix


@pytest.mark.parametrize(
    "args, expected",
    [
        ((), "a/"),
        (("G",), "a/G/"),
        (("G", "H"), "a/G/H/"),
        (("G", "H", "I"), "a/G/H/I"),
    ],
)
def test_mk_prefix_can_omit_any_number_of_trailing_fields(args, expected):
    name = StrTupleDictWithPrefix("a/{x}/{y}/{z}", sep="/")
    assert name.mk_prefix(*args) == expected
    assert name.is_valid_prefix(expected)


def test_mk_prefix_rejects_a_field_after_a_gap():
    name = StrTupleDictWithPrefix("a/{x}/{y}/{z}", sep="/")
    with pytest.raises(ValueError, match="can't skip any fields"):
        name.mk_prefix("G", z="I")


def test_extract_treats_backslashes_as_literal_separators():
    name = StrTupleDict(r"{a}\{b}", sep="\\")
    assert name.extract("a", r"x\y") == "x"
    assert name.extract("b", r"x\y") == "y"


def test_prefix_escapes_literal_text_but_keeps_field_patterns():
    name = StrTupleDictWithPrefix(
        r"C:\Users\{user}\{num}.txt", format_dict={"num": r"\d+"}, sep="\\"
    )
    assert name.is_valid_prefix(name.mk_prefix("me"))
    assert name.is_valid_prefix(r"C:\Users\me\12.txt")
    assert not name.is_valid_prefix(r"C:\Users\me\12Xtxt")
    assert not name.is_valid_prefix(r"C:\Users\me\abc.txt")
