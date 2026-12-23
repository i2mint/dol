"""``del`` on a ``ZipFiles`` removes exactly one entry, by rewriting the archive."""

import os
import zipfile

import pytest

from dol.zipfiledol import ZipFiles


def _zip(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return ZipFiles(str(path))


def test_delete_removes_only_the_named_entry(tmp_path):
    z = _zip(tmp_path / "a.zip", {"a.txt": b"A", "b.txt": b"B", "c/d.txt": b"D"})
    del z["b.txt"]
    assert sorted(z) == ["a.txt", "c/d.txt"]
    assert z["a.txt"] == b"A" and z["c/d.txt"] == b"D"


def test_names_are_plain_names(tmp_path):
    """Spaces, wildcards and shell characters in a name or path are just characters."""
    folder = tmp_path / "with space; and $dollar"
    folder.mkdir()
    marker = tmp_path / "marker"
    names = {
        "*": b"star",
        "keep-1.txt": b"1",
        "keep-2.txt": b"2",
        f"x; touch {marker}": b"semi",
        "$(echo hi).txt": b"subst",
    }
    z = _zip(folder / "a b.zip", names)
    del z["*"]
    del z[f"x; touch {marker}"]
    del z["$(echo hi).txt"]
    assert sorted(z) == ["keep-1.txt", "keep-2.txt"]
    assert not marker.exists()


def test_deleting_a_missing_key_raises_key_error(tmp_path):
    path = tmp_path / "a.zip"
    z = _zip(path, {"a.txt": b"A"})
    before = path.read_bytes()
    with pytest.raises(KeyError):
        del z["nope.txt"]
    assert path.read_bytes() == before


def test_deleting_from_an_archive_that_does_not_exist_raises_key_error(tmp_path):
    with pytest.raises(KeyError):
        del ZipFiles(str(tmp_path / "none.zip"))["a.txt"]


def test_the_archive_is_unchanged_when_the_rewrite_fails(tmp_path, monkeypatch):
    path = tmp_path / "a.zip"
    z = _zip(path, {"a.txt": b"A", "b.txt": b"B", "c.txt": b"C"})
    before = path.read_bytes()
    calls = []
    real_writestr = zipfile.ZipFile.writestr

    def failing_writestr(self, *args, **kwargs):
        calls.append(args[0])
        if len(calls) == 2:
            raise OSError("disk full")
        return real_writestr(self, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", failing_writestr)
    with pytest.raises(OSError, match="disk full"):
        del z["a.txt"]
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == ["a.zip"]  # no temporary file left


def test_overwriting_a_key_keeps_the_other_entries(tmp_path):
    z = _zip(tmp_path / "a.zip", {"a.txt": b"A", "b.txt": b"B"})
    z["a.txt"] = b"new"
    assert sorted(z) == ["a.txt", "b.txt"]
    assert z["a.txt"] == b"new" and z["b.txt"] == b"B"


def test_entry_metadata_and_archive_comment_are_kept(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        info = zipfile.ZipInfo("a.txt", date_time=(2001, 2, 3, 4, 5, 6))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.comment = b"entry note"
        zf.writestr(info, b"A" * 1000)
        zf.writestr("b.txt", b"B")
        zf.comment = b"archive note"
    del ZipFiles(str(path))["b.txt"]
    with zipfile.ZipFile(path) as zf:
        (kept,) = zf.infolist()
        assert kept.date_time == (2001, 2, 3, 4, 5, 6)
        assert kept.compress_type == zipfile.ZIP_DEFLATED
        assert kept.comment == b"entry note"
        assert zf.comment == b"archive note"
        assert zf.read("a.txt") == b"A" * 1000
