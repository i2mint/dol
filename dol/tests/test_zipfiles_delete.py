"""``del`` on a ``ZipFiles`` removes exactly one entry, by rewriting the archive."""

import os
import zipfile

import pytest

from dol import zipfiledol
from dol.errors import DeletionsNotAllowed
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
    target = marker.as_posix()  # zipfile stores a backslash in a name as "/"
    names = {
        "*": b"star",
        "keep-1.txt": b"1",
        "keep-2.txt": b"2",
        f"x; touch {target}": b"semi",
        "$(echo hi).txt": b"subst",
    }
    z = _zip(folder / "a b.zip", names)
    del z["*"]
    del z[f"x; touch {target}"]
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
    real_copy = zipfiledol.shutil.copyfileobj

    def failing_copy(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise OSError("disk full")
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(zipfiledol.shutil, "copyfileobj", failing_copy)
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


def test_deleting_the_last_entry_leaves_an_empty_archive(tmp_path):
    path = tmp_path / "a.zip"
    z = _zip(path, {"a.txt": b"A"})
    del z["a.txt"]
    assert list(z) == [] and "a.txt" not in z
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
    z["b.txt"] = b"B"
    assert list(z) == ["b.txt"]


def test_deleting_from_an_empty_file_raises_key_error(tmp_path):
    path = tmp_path / "a.zip"
    path.write_bytes(b"")
    with pytest.raises(KeyError):
        del ZipFiles(str(path))["a.txt"]


def test_deleting_in_context_mode_is_refused(tmp_path):
    path = tmp_path / "a.zip"
    z = _zip(path, {"a.txt": b"A"})
    with z:
        with pytest.raises(DeletionsNotAllowed):
            del z["a.txt"]
    assert list(z) == ["a.txt"]


def _mark_encrypted(path, name):
    """Set the 'encrypted' flag bit of entry ``name`` in its local and central headers."""
    data = bytearray(path.read_bytes())
    encoded = name.encode()
    for signature, flag_at, name_at in ((b"PK\x03\x04", 6, 30), (b"PK\x01\x02", 8, 46)):
        start = 0
        while (i := data.find(signature, start)) >= 0:
            if data[i + name_at : i + name_at + len(encoded)] == encoded:
                data[i + flag_at] |= 0x1
            start = i + 1
    path.write_bytes(bytes(data))


def test_an_archive_keeping_an_encrypted_entry_is_refused(tmp_path):
    path = tmp_path / "a.zip"
    z = _zip(path, {"secret.txt": b"S", "plain.txt": b"P"})
    _mark_encrypted(path, "secret.txt")
    before = path.read_bytes()
    with pytest.raises(NotImplementedError, match="encrypted"):
        del z["plain.txt"]
    assert path.read_bytes() == before
    del z["secret.txt"]  # the encrypted entry itself can go
    assert list(z) == ["plain.txt"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions and symlinks")
def test_mode_is_kept_and_a_symlink_is_followed(tmp_path):
    target = tmp_path / "real.zip"
    _zip(target, {"a.txt": b"A", "b.txt": b"B"})
    os.chmod(target, 0o640)
    link = tmp_path / "link.zip"
    link.symlink_to(target)
    del ZipFiles(str(link))["b.txt"]
    assert link.is_symlink()
    assert list(ZipFiles(str(target))) == ["a.txt"]
    assert (os.stat(target).st_mode & 0o777) == 0o640


def test_a_read_only_archive_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "a.zip"
    z = _zip(path, {"a.txt": b"A", "b.txt": b"B"})
    before = path.read_bytes()
    real_access = zipfiledol.os.access
    monkeypatch.setattr(
        zipfiledol.os,
        "access",
        lambda p, mode: False if mode == os.W_OK else real_access(p, mode),
    )
    with pytest.raises(PermissionError):
        del z["a.txt"]
    assert path.read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == ["a.zip"]
