"""What ``ZipFiles`` takes as a path, and ``remove_some_entries_from_zip`` as names."""

import os
import zipfile

import pytest

from dol import zipfiledol
from dol.zipfiledol import ZipFiles, remove_some_entries_from_zip


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name in "abc":
            z.writestr(name, name)
    return path


@pytest.fixture
def read_only(path, monkeypatch):
    access = os.access
    monkeypatch.setattr(
        zipfiledol.os, "access", lambda p, mode: mode != os.W_OK and access(p, mode)
    )
    return path


def test_a_path_object_is_a_path(path):
    z = ZipFiles(path)
    del z["a"]
    z["d"] = b"D"
    assert sorted(z) == ["b", "c", "d"]
    assert z.zip_filepath == str(path)


def test_the_archive_is_the_same_after_a_change_of_folder(path, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    z = ZipFiles("a.zip")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert sorted(z) == ["a", "b", "c"]


def test_a_tilde_is_the_home_folder(path, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert sorted(ZipFiles("~/a.zip")) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "names, left",
    [
        (["a", "b"], ["c"]),
        ({"a"}, ["b", "c"]),
        ("a", ["b", "c"]),
        (["no such"], ["a", "b", "c"]),
        (lambda name: name != "a", ["a"]),
    ],
)
@pytest.mark.parametrize("remove_action", ["filter", "delete"])
def test_entries_are_removed_by_name_or_by_a_function(path, names, left, remove_action):
    z = remove_some_entries_from_zip(path, names, False, remove_action=remove_action)
    assert sorted(z) == left
    assert sorted(ZipFiles(path)) == (left if remove_action == "delete" else list("abc"))


def test_a_path_through_a_link_is_that_of_the_system(tmp_path):
    (tmp_path / "real" / "sub").mkdir(parents=True)
    try:
        (tmp_path / "link").symlink_to(tmp_path / "real" / "sub")
    except OSError:
        pytest.skip("links need a permission here")
    through_link = os.path.join(tmp_path, "link", "..", "a.zip")
    with zipfile.ZipFile(through_link, "w") as z:
        z.writestr("a", "a")
    assert list(ZipFiles(through_link)) == ["a"]


def test_the_names_may_come_from_a_generator(path):
    z = remove_some_entries_from_zip(path, (name for name in "ab"), False)
    assert list(z) == ["c"]


def test_a_missing_key_of_a_read_only_archive_is_a_missing_key(read_only):
    with pytest.raises(KeyError):
        del ZipFiles(read_only)["no such"]


def test_overwriting_a_key_of_a_read_only_archive_keeps_the_old_value(read_only):
    z = ZipFiles(read_only)
    before = read_only.read_bytes()
    with pytest.raises(PermissionError):
        z["a"] = b"new"
    assert z["a"] == b"a" and read_only.read_bytes() == before


def test_the_first_error_is_the_one_raised(path, monkeypatch):
    def fail(message):
        def failing(*args, **kwargs):
            raise OSError(message)

        return failing

    monkeypatch.setattr(zipfiledol.shutil, "copyfileobj", fail("disk full"))
    monkeypatch.setattr(zipfiledol.os, "remove", fail("in use"))
    with pytest.raises(OSError, match="disk full"):
        del ZipFiles(path)["a"]
