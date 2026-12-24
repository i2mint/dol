"""Tests of ``dol.sources``."""

from types import SimpleNamespace

import pytest

from dol import Attrs


def test_attrs_lists_and_reads_the_attributes_of_the_object():
    obj = SimpleNamespace(x=1, y=SimpleNamespace(z=2), _hidden=3)
    attrs = Attrs(obj)
    assert attrs.src is obj
    assert sorted(attrs) == ["x", "y"]
    assert "x" in attrs and "_hidden" not in attrs
    assert attrs["x"].src == 1
    assert sorted(attrs["y"]) == ["z"] and attrs["y"]["z"].src == 2
    assert {k: v.src for k, v in attrs.items()} == {"x": 1, "y": obj.y}
    assert repr(obj) in repr(attrs)


def test_attrs_items_keep_the_key_filter_and_the_attribute_lister():
    obj = SimpleNamespace(y=SimpleNamespace(z=2, _hidden=3))
    attrs = Attrs(obj, key_filt=lambda k: not k.startswith("__"), getattrs=vars)
    assert sorted(attrs["y"]) == ["_hidden", "z"]


def test_attrs_of_a_module_file(tmp_path):
    path = tmp_path / "some_module.py"
    path.write_text("def foo():\n    return 42\n\n_private = 1\n")
    attrs = Attrs.module_from_path(str(path), name="some_module")
    assert list(attrs) == ["foo"]
    assert attrs["foo"].src() == 42


def test_a_missing_attribute_is_a_missing_key():
    attrs = Attrs(SimpleNamespace(x=1))
    assert "x" in attrs and "y" not in attrs
    assert attrs.get("y") is None
    for error in (KeyError, AttributeError):  # it was an AttributeError only
        with pytest.raises(error, match="no attribute 'y'") as raised:
            attrs["y"]
        assert (raised.value.name, raised.value.obj) == ("y", attrs.src)
