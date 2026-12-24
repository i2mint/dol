"""Each field type of a ``KeyTemplate``: its filter, and the codecs it takes part in."""

import pytest

from dol.paths import KeyTemplate

ONE = KeyTemplate(r"v_{ver:03.0f:\d+}.json", from_str_funcs={"ver": int})
TWO = KeyTemplate(r"{name:s:\w+}/{ver::\d+}")


def test_a_store_is_filtered_by_its_single_keys():
    store = {1: "a", 42: "b", -1: "c"}
    assert list(ONE.filt_iter("single")(store)) == [1, 42]


def test_a_template_of_two_fields_has_no_single_keys():
    with pytest.raises(ValueError, match="one field only.*has 2"):
        TWO.filt_iter("single")


def test_a_store_is_filtered_by_its_namedtuple_keys():
    good, bad = (TWO.dict_to_namedtuple(dict(name="a", ver=v)) for v in ("1", "x"))
    assert TWO.match_namedtuple(good) is True and TWO.match_namedtuple(bad) is False
    assert list(TWO.filt_iter("namedtuple")({good: 1, bad: 2})) == [good]


@pytest.mark.parametrize(
    "decoded, encoded", [("namedtuple", "str"), ("single", "tuple"), ("str", "str")]
)
def test_a_codec_without_converters_is_refused(decoded, encoded):
    with pytest.raises(ValueError, match=f"between {decoded!r} and {encoded!r}"):
        ONE.key_codec(decoded, encoded)


@pytest.mark.parametrize("decoded, key", [("single", 7), ("tuple", (7,))])
def test_a_codec_with_converters_works_both_ways(decoded, key):
    codec = ONE.key_codec(decoded)
    assert codec.encoder(key) == "v_007.json" and codec.decoder("v_007.json") == key
