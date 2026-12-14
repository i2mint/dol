"""Atomic file writes: write to a sibling temp file, then ``os.replace`` it into place.

A crash (or an exception while producing the data) leaves the old content or the new,
never a torn or empty file. Dependency-free; ``atomic_write`` is the entry point, and
``atomic_delete`` its counterpart for removal, ``write_content_addressed`` its variant
for a name computed from the content. A write killed mid-way leaves its temp
file behind; ``interrupted_writes`` lists them (``TEMP_NAME_PATTERN`` is their name).

On Windows, a reader holding the destination open makes ``os.replace`` and ``os.unlink``
fail with ``PermissionError`` until it closes (Python's ``open`` does not share delete).
Both functions therefore retry that briefly, through a :class:`Retry` policy (its
``retry`` argument): by default Windows' ``PermissionError`` only, ~0.6 s in all.
Elsewhere the same error is a real permission problem, so nothing is retried.

``file_lock`` is its companion: an atomic replace is only safe against concurrent
appenders and readers when they all hold the same advisory lock. ``LockedAppender``
appends under that lock and follows the file when an atomic replace swaps it.

    >>> import os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "f.txt")
    >>> atomic_write(path, b"hello")
    >>> open(path).read(), os.listdir(os.path.dirname(path))
    ('hello', ['f.txt'])
    >>> atomic_write(path, (c.encode() for c in "ab"))  # chunks are streamed
    >>> open(path).read()
    'ab'
"""

import errno
import hashlib
import json
import os
import pathlib
import pickle
import re
import stat
import threading
import time
import unicodedata
import uuid
import warnings
import weakref
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, get_args

_BYTES_LIKE = (bytes, bytearray, memoryview)


def _fsync_dir(dirpath: str) -> None:
    """Best-effort fsync of a directory, so a rename survives power loss (POSIX only)."""
    try:
        fd = os.open(dirpath or ".", os.O_RDONLY)
    except OSError:  # e.g. Windows cannot open directories
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


#: What :data:`DFLT_RETRY` retries: Windows' sharing violation (another handle has the
#: file open); nothing elsewhere, where ``PermissionError`` means a real permission problem.
#: Windows reports a sharing violation on ``os.replace`` with the same error as a genuine
#: access denial, so there *every* ``PermissionError`` is retried: a read-only destination
#: still fails, only ~0.6 s later.
SHARING_VIOLATIONS: "tuple[type[BaseException], ...]" = (
    (PermissionError,) if os.name == "nt" else ()
)


@dataclass(frozen=True)
class Retry:
    """Call ``op(*args)``, retrying on ``on`` exceptions with doubling backoff.

    ``attempts`` calls at most, sleeping ``backoff_s``, then twice that, and so on
    between them (defaults: 7 calls, ~0.6 s of sleep in all; the backoff is not capped,
    so keep ``attempts`` small). The last failure is re-raised. Any other exception
    propagates at once. ``Retry(attempts=1)`` (or ``on=()``) calls ``op`` once.

    >>> calls = []
    >>> def flaky():
    ...     calls.append(1)
    ...     if len(calls) < 3:
    ...         raise PermissionError("in use")
    ...     return "done"
    >>> Retry(on=(PermissionError,), backoff_s=0)(flaky), len(calls)
    ('done', 3)
    """

    on: "tuple[type[BaseException], ...]" = SHARING_VIOLATIONS
    attempts: int = 7
    backoff_s: float = 0.01

    def __post_init__(self):
        # checked here, not at the first contended call, where a bad `on` would mask
        # the real error with a TypeError
        on = (self.on,) if isinstance(self.on, type) else tuple(self.on)
        if not all(isinstance(e, type) and issubclass(e, BaseException) for e in on):
            raise TypeError(f"on must be exception classes, got {self.on!r}")
        object.__setattr__(self, "on", on)
        if not isinstance(self.attempts, int) or self.attempts < 1:
            raise ValueError(f"attempts must be an int >= 1, got {self.attempts!r}")
        if not self.backoff_s >= 0:  # also refuses NaN
            raise ValueError(f"backoff_s must be >= 0, got {self.backoff_s!r}")

    def __call__(self, op: Callable, *args):
        for attempt in range(self.attempts):
            try:
                return op(*args)
            except self.on:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(self.backoff_s * 2**attempt)


DFLT_RETRY = Retry()


#: Most bytes of the target's name kept in its temp file's name, leaving room for the
#: random suffix within the usual 255-byte name limit.
_TMP_NAME_PREFIX_BYTES = 100


#: The usual limit on one file name: 255 bytes on ext4 (255 UTF-16 units on APFS and
#: NTFS, never more than the UTF-8 byte count, so checking bytes is safe everywhere).
_NAME_MAX_BYTES = 255


def _clip_to_bytes(name: str, max_bytes: int) -> str:
    """``name`` cut, on a character boundary, to at most ``max_bytes`` encoded bytes
    (filesystems limit names in bytes; a character can take several)."""
    name = name[:max_bytes]  # a character is at least one byte
    while len(os.fsencode(name)) > max_bytes:
        name = name[:-1]
    return name


def temp_name(name: str) -> str:
    """The name :func:`atomic_write` stages a write to ``name`` under: a hidden sibling
    ``.<name, clipped to 100 bytes>.<8 random hex>.tmp``, always matched by
    :data:`TEMP_NAME_PATTERN`. Unique per call. ``name`` is a file name, not a path.

    >>> bool(TEMP_NAME_PATTERN.fullmatch(temp_name("data.json")))
    True
    """
    if not name or os.sep in name or (os.altsep and os.altsep in name):
        raise ValueError(f"temp_name takes a non-empty file name, not {name!r}")
    return f".{_clip_to_bytes(name, _TMP_NAME_PREFIX_BYTES)}.{uuid.uuid4().hex[:8]}.tmp"


#: Matches (``fullmatch``) every name :func:`temp_name` makes, and so the temp file a
#: killed :func:`atomic_write` leaves behind. ``DOTALL``: a file name may hold a newline.
TEMP_NAME_PATTERN = re.compile(r"\..+\.[0-9a-f]{8}\.tmp", re.DOTALL)


def _physical_path(path) -> str:
    """``path`` as a ``str`` with symlinks resolved: the file :func:`atomic_write` really
    replaces, and so the file whose lock is :class:`FileLock`'s."""
    return os.path.realpath(os.fsdecode(path))


def interrupted_writes(
    folder,
    *,
    pattern: "re.Pattern | str" = TEMP_NAME_PATTERN,
    recursive: bool = False,
) -> "list[str]":
    r"""The temp files writes killed mid-way left in ``folder``: sorted absolute paths
    (``str``; ``..`` is not collapsed, so each names the file found) of the regular
    files (never a symlink or folder) whose name fully
    matches ``pattern`` (default: :func:`atomic_write`'s temps; pass another writer's,
    e.g. ``r"\.blob-.+\.part"``).

    Matching is by name only: call it on folders your own stores write, where nothing
    else is named like a temp. A listed file may also be a write still in progress in
    another process: delete only those older than any write could take
    (``os.stat(p).st_mtime``), or while holding the lock every writer takes.

    :param recursive: Also search subfolders (symlinked folders are not followed;
        subfolders that cannot be read, or vanish, are skipped).

    A missing ``folder`` holds none (``[]``); any other failure to list it raises
    ``OSError``.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as d:
    ...     for name in ("k.mp4", ".k.mp4.ab12cd34.tmp", ".DS_Store", "x.tmp"):
    ...         open(os.path.join(d, name), "wb").close()
    ...     [os.path.basename(p) for p in interrupted_writes(d)]
    ['.k.mp4.ab12cd34.tmp']
    """
    pattern = re.compile(pattern, re.DOTALL) if isinstance(pattern, str) else pattern

    def scan(dirpath: str, *, top: bool):
        try:
            entries = os.scandir(dirpath)
        except FileNotFoundError:
            return
        except (PermissionError, NotADirectoryError):
            if top:
                raise
            return  # an unreadable subfolder (other errors, e.g. EMFILE, propagate)
        with entries:
            for e in entries:
                if e.is_file(follow_symlinks=False):
                    if pattern.fullmatch(e.name):
                        yield e.path
                elif recursive and e.is_dir(follow_symlinks=False):
                    yield from scan(e.path, top=False)

    # Absolute but NOT normalised: ``abspath`` would collapse ``..`` textually, which
    # names a different file when a component before it is a symlink.
    if not os.fsdecode(folder):
        raise ValueError("interrupted_writes needs a folder, not an empty path")
    root = str(pathlib.Path(os.fsdecode(folder)).absolute())
    return sorted(scan(root, top=True))


def _mode_to_apply(path: str, perms: "int | None") -> "int | None":
    """``perms`` if given, else the mode of the file being replaced (``None`` if new)."""
    if perms is not None:
        return perms
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return None


def atomic_write(
    path,
    data: "bytes | Iterable[bytes]",
    *,
    fsync: bool = False,
    perms: "int | None" = None,
    retry: Callable = DFLT_RETRY,
) -> None:
    """Write ``data`` to ``path`` atomically (temp file in the same folder, then ``os.replace``).

    :param path: Target file (``str``, ``bytes`` or path-like); its parent folder must
        exist. A symlink is followed: its target is what gets replaced.
    :param data: Bytes-like, or an iterable of bytes-like chunks (written one at a
        time, so a large payload need not be held in memory). If the iterable raises,
        ``path`` is untouched. Text must be encoded first.
    :param fsync: Flush the file (and, on POSIX, the folder) to disk before returning:
        durable across power loss, not just across a process crash. Slower. (On macOS
        ``os.fsync`` is not ``F_FULLFSYNC``: best effort.)
    :param perms: Mode (e.g. ``0o600``) for the file, set at creation so the data is
        never readable more widely, even briefly, and not narrowed by the umask.
        Default: the mode of the file being replaced, else the usual umask mode.
    :param retry: How the final ``os.replace`` is called: ``retry(os.replace, tmp,
        path)``. Default :data:`DFLT_RETRY` retries Windows' sharing violations (a
        reader has ``path`` open); ``Retry(attempts=1)`` calls it once.

    The temp file is a hidden, uniquely named sibling (``.<name>.<random>.tmp``), created
    with ``O_EXCL``, so concurrent writers never share one and key listings skip it.
    On any failure it is removed and the old content is untouched. Atomic on POSIX,
    and on Windows within one volume. Hard links to the old file are detached, and its owner is not preserved.

    >>> import tempfile
    >>> d = tempfile.mkdtemp()
    >>> atomic_write(os.path.join(d, "a"), [b"x", b"y"], perms=0o600, fsync=True)
    >>> open(os.path.join(d, "a"), "rb").read()
    b'xy'
    >>> def boom():
    ...     yield b"partial"
    ...     raise RuntimeError("producer died")
    >>> atomic_write(os.path.join(d, "a"), boom())
    Traceback (most recent call last):
      ...
    RuntimeError: producer died
    >>> open(os.path.join(d, "a"), "rb").read(), os.listdir(d)  # old content, no litter
    (b'xy', ['a'])
    """
    path = _physical_path(path)  # str, so the temp name joins
    dirname, name = os.path.split(path)
    tmp = os.path.join(dirname, temp_name(name))
    chunks = _as_chunks(data, "atomic_write")
    _write_temp(tmp, chunks, mode=_mode_to_apply(path, perms), fsync=fsync)
    try:
        retry(os.replace, tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise
    if fsync:
        _fsync_dir(dirname)


def _as_chunks(data, who: str) -> "Iterable[bytes]":
    if isinstance(data, str):
        raise TypeError(f"{who} takes bytes (or chunks of bytes); encode text first")
    return [data] if isinstance(data, _BYTES_LIKE) else data


def _write_temp(
    tmp: str, chunks: "Iterable[bytes]", *, mode: "int | None", fsync: bool
) -> None:
    """Create ``tmp`` (``O_EXCL``, with ``mode`` if given) and write ``chunks`` to it;
    if that fails after the file exists, remove it again. (A failed ``O_EXCL`` create
    removes nothing: the file there is another writer's.)"""
    fd = os.open(
        tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else mode
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            if mode is not None and hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), mode)  # exact, not narrowed by the umask
            for chunk in chunks:
                fh.write(chunk)
            if fsync:
                fh.flush()
                os.fsync(fh.fileno())
    except BaseException:
        _unlink_quietly(tmp)
        raise


def _is_regular_file_of_size(path: str, size: int) -> bool:
    """Whether ``path`` is itself (not a link to) a regular file of ``size`` bytes."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size == size


KeepExisting = Literal["if_same_size", "if_hash_matches", "never"]
_KEEP_EXISTING = get_args(KeepExisting)
_HASH_CHUNK_BYTES = (
    1 << 20
)  # how much of an existing file is read at a time when re-hashing


class ContentNameMismatch(ValueError):
    """The content written by :func:`write_content_addressed` is not named what its
    ``expect_name`` said (``.name`` is what it hashes to, ``.expected`` what was asked)."""

    def __init__(self, name: str, expected: str) -> None:
        super().__init__(f"content is named {name!r}, expected {expected!r}")
        self.name, self.expected = name, expected


def _existing_matches(
    path: str, size: int, name: "str | None", *, hasher: Callable, name_of: Callable
) -> bool:
    """Whether ``path`` is itself (not a link to) a regular file of ``size`` bytes and, when
    ``name`` is given, its bytes hash to ``name``. One descriptor is opened (not following a
    link where the platform can refuse one), checked with ``fstat`` and hashed, so the file
    that is checked is the file that is read: a link swapped in afterwards is not trusted."""
    if name is None:
        return _is_regular_file_of_size(path, size)
    if not _is_regular_file_of_size(path, size):
        return False
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not (stat.S_ISREG(st.st_mode) and st.st_size == size):
            return False
        digest = hasher()
        with os.fdopen(fd, "rb", closefd=False) as f:
            for chunk in iter(lambda: f.read(_HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
        return name_of(digest) == name
    except OSError:
        return False
    finally:
        os.close(fd)


def _plain_name(name: str) -> str:
    """``name`` when it is a file name, not a path or a temp's name (``ValueError``
    otherwise)."""
    if (
        not isinstance(name, str)
        or TEMP_NAME_PATTERN.fullmatch(name)
        or not name
        or name in (os.curdir, os.pardir)
        or os.path.basename(name) != name
        or (os.altsep and os.altsep in name)
        or "\0" in name
        or (os.name == "nt" and ":" in name)  # an alternate data stream
    ):
        raise ValueError(f"name_of must give a plain file name, got {name!r}")
    return name


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


#: The name part of the temp :func:`write_content_addressed` stages to.
_CONTENT_TEMP_NAME = "content"


def write_content_addressed(
    folder,
    data: "bytes | Iterable[bytes]",
    *,
    hasher: Callable = hashlib.sha256,
    name_of: Callable = lambda h: h.hexdigest(),
    keep_existing: KeepExisting = "if_same_size",
    expect_name: "str | None" = None,
    fsync: bool = False,
    perms: "int | None" = None,
    retry: Callable = DFLT_RETRY,
) -> str:
    """Write ``data`` into ``folder`` under a name computed from its content; return
    that name (the file is ``os.path.join(folder, name)``).

    The :func:`atomic_write` of a file whose name is not known until its last byte is:
    ``data`` (bytes-like, or an iterable of chunks, so a large payload streams) is
    written to a hidden temp in ``folder`` (named like :func:`atomic_write`'s, so
    :func:`interrupted_writes` finds one a kill left) while being hashed, then the temp
    is renamed to ``name_of(hasher)``. A reader that finds the name finds the whole
    content, never a prefix. If that name already exists, identical content is already
    there: the temp is dropped and the existing file left as it is (when it is a
    regular file of the same size; anything else under that name, a truncated file, a
    link, is replaced, a folder raises: see ``keep_existing``). On any failure the temp
    is removed.

    :param folder: Where the file goes; it must exist.
    :param hasher: Factory of a fresh hash object (``update``-able), e.g.
        ``hashlib.blake2b`` or ``functools.partial(hashlib.sha256, usedforsecurity=False)``.
    :param name_of: ``name_of(hash_object)`` -> the file name (a plain name, not a
        path). Default: the hex digest.
    :param keep_existing: What to do when the name is taken by a regular file of the same
        size: ``"if_same_size"`` (default) keeps it, trusting its size; ``"if_hash_matches"``
        keeps it only if re-hashing its bytes gives the same name (a same-size file whose
        bytes went bad is replaced, which is how a corrupt blob is repaired; the whole
        existing file is read on each such write, and one that cannot be read counts as bad
        and is replaced); ``"never"`` always replaces it. A file replaced is replaced by the
        rename, so a symlink under the name is replaced itself, never written through, and
        a hard link is detached (the other names keep the old bytes). The replacement has
        the ``perms`` given, else the umask mode, not the old file's.
    :param expect_name: When given, the name the content must hash to: a different one
        raises :class:`ContentNameMismatch` (a ``ValueError``) after the temp is dropped, so
        nothing is written under an unexpected name. Combine it with
        ``keep_existing="if_hash_matches"`` to repair a file whose right bytes you
        stream in and whose name you already know.
    :param fsync, perms, retry: As in :func:`atomic_write`. ``perms`` defaults to the
        usual umask mode.

    >>> import tempfile
    >>> d = tempfile.mkdtemp()
    >>> name = write_content_addressed(d, [b"he", b"llo"])
    >>> name[:12], open(os.path.join(d, name), "rb").read(), os.listdir(d) == [name]
    ('2cf24dba5fb0', b'hello', True)
    >>> write_content_addressed(d, b"hello") == name  # same content, same file
    True

    See also :mod:`dol.content` (a content-addressed *store*, with a key per content).
    """
    if keep_existing not in _KEEP_EXISTING:
        raise ValueError(
            f"keep_existing must be one of {_KEEP_EXISTING}, got {keep_existing!r}"
        )
    folder = os.fsdecode(folder)  # as given: a same-folder rename needs no resolving
    tmp = os.path.join(folder, temp_name(_CONTENT_TEMP_NAME))
    digest, size = hasher(), 0

    def hashed(chunks):
        nonlocal size
        for chunk in chunks:
            digest.update(chunk)
            size += len(chunk)
            yield chunk

    _write_temp(
        tmp,
        hashed(_as_chunks(data, "write_content_addressed")),
        mode=perms,
        fsync=fsync,
    )
    try:
        name = name_of(digest)
        if expect_name is not None and name != expect_name:
            raise ContentNameMismatch(name, expect_name)
        path = os.path.join(folder, _plain_name(name))
        if keep_existing != "never" and _existing_matches(
            path,
            size,
            name if keep_existing == "if_hash_matches" else None,
            hasher=hasher,
            name_of=name_of,
        ):
            _unlink_quietly(tmp)  # identical content is already there
        else:
            retry(os.replace, tmp, path)
    except BaseException:
        _unlink_quietly(tmp)
        raise
    if fsync:
        _fsync_dir(folder)
    return name


def atomic_delete(path, *, retry: Callable = DFLT_RETRY) -> None:
    """Remove the file ``path``: ``retry(os.unlink, path)``, the delete counterpart
    of :func:`atomic_write`.

    ``os.unlink`` is already atomic; what this adds is the same retry, so a delete is
    not refused on Windows because a reader has the file open. (Windows may then keep
    the name "delete pending" until the last handle closes.) A symlink is removed
    itself, not its target. A missing file raises ``FileNotFoundError`` (not retried).

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "f")
    >>> atomic_write(path, b"x")
    >>> atomic_delete(path)
    >>> os.path.exists(path)
    False
    """
    retry(os.unlink, os.fspath(path))


# ---------------------------------------------------------------------------
# file_lock

DFLT_LOCK_SIDECAR = ".lock"
DFLT_POLL_INTERVAL = 0.001  # seconds between attempts on a contended lock (Windows)

_LOCK_UNSUPPORTED = {  # e.g. Lustre without its flock option, some FUSE/SMB mounts
    getattr(errno, name)
    for name in ("ENOLCK", "ENOTSUP", "EOPNOTSUPP", "ENOSYS")
    if hasattr(errno, name)
}

if os.name == "nt":
    import msvcrt

    def _lock(fh, poll_interval: float) -> None:
        # not LK_LOCK: it sleeps 1s on any contention and raises after ~10s.
        # No timeout: Windows releases a dead process's locks.
        fh.seek(0)
        while True:
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EDEADLOCK):
                    raise
            time.sleep(poll_interval)

    def _unlock(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fh, poll_interval: float) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)  # excludes other descriptors too

    def _unlock(fh) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _open_lock_file(path: str):
    """``path`` opened for locking: read-only if it exists but is not writable (both
    ``flock`` and ``msvcrt.locking`` work on a read-only handle); ``None`` if the
    folder is read-only, so locking is unavailable. Any other failure (missing folder,
    too many open files...) is a real error and propagates."""
    try:
        return open(path, "a+b")
    except PermissionError:
        try:
            return open(path, "rb")
        except OSError:
            return None
    except OSError as e:
        if e.errno == errno.EROFS:
            return None
        raise


_live_locks = weakref.WeakSet()

#: Lock files held in this process, by file identity (any spelling of the path), with
#: the holding thread and lock: a second FileLock on a file its thread already holds
#: would wait on itself forever, so it raises instead.
_holder_of_file: "dict[object, tuple[int, weakref.ref]]" = {}


def _holding_thread(key) -> "int | None":
    """The thread holding the lock file ``key`` in this process, if any (an entry
    whose lock was collected or released without leaving is ignored)."""
    ident, ref = _holder_of_file.get(key, (None, None))
    lock = ref() if ref is not None else None
    return ident if lock is not None and lock.held else None


def _renew_in_child() -> None:
    # after a fork the child must not use, nor release, what the parent holds
    _holder_of_file.clear()
    for lock in list(_live_locks):
        lock._thread_lock = threading.Lock()
        lock._owner = None  # the parent's section; __exit__ in the child is a no-op
        lock.held = False


_LOCK_DIGEST_HEX = 12  # not 8: a hashed lock name must never match TEMP_NAME_PATTERN


def _lock_path(path: str, sidecar: str) -> str:
    """``<path><sidecar>``; or, when that name would exceed 255 bytes, a hidden
    ``.<name, clipped>.<12 hex of its hash><sidecar>`` beside it. The hash is of the
    name casefolded and normalised, and the choice measures the name's NFD and
    casefolded forms too, so spellings a case- or normalisation-insensitive filesystem
    (APFS, NTFS) takes as one file get one lock, and every process derives the same
    name. (Not closed: a spelling longer than its casefold, e.g. ``ſ`` vs ``s``, at
    the exact boundary.)"""
    dirname, name = os.path.split(path)
    room = _NAME_MAX_BYTES - len(os.fsencode(f"..{'0' * _LOCK_DIGEST_HEX}{sidecar}"))
    if room < 1:
        raise ValueError(f"sidecar {sidecar!r} leaves no room for a lock file name")
    nfd = unicodedata.normalize("NFD", name)
    # every spelling a filesystem may take as this file decides alike, and the plain
    # name returned (the caller's spelling) is among those measured
    longest = max(len(os.fsencode(s)) for s in (name, nfd, nfd.casefold()))
    if longest + len(os.fsencode(sidecar)) <= _NAME_MAX_BYTES:
        return path + sidecar
    key = unicodedata.normalize("NFC", nfd.casefold())
    digest = hashlib.sha1(os.fsencode(key)).hexdigest()[:_LOCK_DIGEST_HEX]
    return os.path.join(dirname, f".{_clip_to_bytes(key, room)}.{digest}{sidecar}")


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_in_child)


def _is_same_file(fd: int, path: str) -> bool:
    """Whether the open descriptor ``fd`` is still the file at ``path``."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False
    fst = os.fstat(fd)
    return (st.st_ino, st.st_dev) == (fst.st_ino, fst.st_dev)


def _lock_path_still_valid(target: str, lock_path: str) -> bool:
    """Whether ``lock_path``, the lock file resolved for ``target`` earlier, still
    names the lock file a fresh resolution would (#214): ``target`` is not itself a
    symlink and its folder is the folder ``lock_path`` sits in (same device and inode),
    so both name the same entry of that folder. (The strings may differ across a bind
    mount; the file they name does not.)
    Three ``stat`` calls instead of ``realpath``'s one per component. ``False`` (so
    resolve again) whenever that cannot be told: a link, a folder gone, no inode
    numbers."""
    if os.path.basename(target) in (os.curdir, os.pardir):
        return False
    try:
        if stat.S_ISLNK(os.lstat(target).st_mode):
            return False
    except FileNotFoundError:
        pass  # a missing file is not a link; its folder is checked below
    except OSError:
        return False
    try:
        here = os.stat(os.path.dirname(target) or os.curdir)
        there = os.stat(os.path.dirname(lock_path))
    except OSError:
        return False
    return bool(here.st_ino) and (here.st_dev, here.st_ino) == (
        there.st_dev,
        there.st_ino,
    )


class FileLock:
    """A reusable, exclusive, advisory lock on a sidecar file ``<path><sidecar>``
    (a shortened hidden name instead, for names near the 255-byte limit).

    Use it as ``with lock:``; the body runs either way, and ``lock.held`` says whether
    the lock is actually held (it is not when the lock folder is read-only or the
    filesystem does not support locking: advisory locks are best effort, and the caller
    decides whether that matters).

    The handle is kept open between uses (cheaper for many short sections); ``close()``
    it when done. It is fork-safe: ``flock`` locks belong to the open file description,
    so a forked child that inherited the handle would not exclude its parent; the pid
    is remembered and the handle reopened on a mismatch (and a child never releases
    its parent's lock). Threads of one process exclude each other too. Not reentrant:
    entering again from the holding thread raises ``RuntimeError``, and so does
    entering another ``FileLock`` (or :func:`file_lock`) of the same path from a
    thread that already holds it, which would otherwise wait on itself forever. For
    a one-off section, use
    :func:`file_lock`.

    The lock file is a separate sidecar, not ``path`` itself, so that
    :func:`atomic_write` replacing ``path`` does not swap the file being locked. It sits
    next to the real file (symlinks resolved, as :func:`atomic_write` resolves them), so
    every link to one file shares one lock. The path is resolved again on every entry
    where a cheap check fails (#214): the target is not itself a symlink and its folder
    is still the lock file's folder (``stat`` of both). So a retargeted link, a moved
    folder or a changed working directory are followed, as before; a link retargeted
    *while* the lock is held is not.

    >>> import tempfile
    >>> lock = FileLock(os.path.join(tempfile.mkdtemp(), "data.json"))
    >>> with lock:
    ...     lock.held
    True
    >>> lock.close()
    """

    def __init__(
        self,
        path,
        *,
        sidecar: str = DFLT_LOCK_SIDECAR,
        poll_interval: float = DFLT_POLL_INTERVAL,
    ) -> None:
        """
        :param path: The file being protected (symlinks resolved); the lock lives next
            to it, as ``<path><sidecar>`` (as a shortened hidden name when that would
            exceed 255 bytes).
        :param sidecar: Non-empty suffix of the lock file.
        :param poll_interval: Seconds between attempts on a contended lock (Windows
            only; POSIX blocks in the kernel).
        """
        if not sidecar:
            raise ValueError(
                "sidecar must be non-empty: the lock file cannot be `path`"
            )
        self._target = os.fsdecode(path)
        if not os.path.basename(self._target):
            raise ValueError(f"FileLock takes a file path, not {self._target!r}")
        self._sidecar = os.fsdecode(sidecar)
        self.path = self._resolve_lock_path()
        self._key = None  # the lock file's identity, once opened
        self.poll_interval = poll_interval
        self.held = False
        self._fh = None
        self._closer = None  # weakref.finalize closing the handle on collection
        self._pid = None  # the process the handle belongs to
        self._owner = None  # thread currently inside the lock
        self._thread_lock = threading.Lock()
        _live_locks.add(self)

    def _resolve_lock_path(self) -> str:
        """The lock file of the real file ``_target`` names *now*, as
        :func:`atomic_write` resolves it on every write, so a long-lived lock follows a
        retargeted link or a changed working directory (#188)."""
        return _lock_path(_physical_path(self._target), self._sidecar)

    def _current_lock_path(self) -> str:
        """``self.path`` while it is still right, else resolved again (#214:
        ``realpath`` costs a syscall per path component)."""
        if _lock_path_still_valid(self._target, self.path):
            return self.path
        return self._resolve_lock_path()

    def _drop_handle(self) -> None:
        closer, self._closer, self._fh = self._closer, None, None
        if closer is not None:
            closer()

    def _ensure_handle(self) -> None:
        if self._pid != os.getpid():
            self._fh = self._closer = None  # inherited over a fork: leave it be
            self._pid = os.getpid()
        lock_path = self._current_lock_path()
        if self._fh is not None and lock_path != self.path:
            self._drop_handle()  # the link was retargeted, or the cwd changed
        self.path = lock_path
        if self._fh is None:
            self._fh = _open_lock_file(self.path)
            if self._fh is not None:
                self._closer = weakref.finalize(self, self._fh.close)

    def _file_key(self):
        """The open lock file's identity, the same for every spelling of its path
        (case, symlinked folders...); ``None`` when it could not be opened."""
        if self._fh is None:
            return None
        st = os.fstat(self._fh.fileno())
        if st.st_ino:
            return (st.st_dev, st.st_ino)
        return os.path.normcase(os.path.abspath(self.path))  # no inode numbers

    def _try_lock(self) -> bool:
        if self._fh is None:
            return False
        try:
            _lock(self._fh, self.poll_interval)
            return True
        except OSError as e:
            readonly = "+" not in self._fh.mode
            # NFS emulates flock with fcntl locks, refused on a read-only descriptor
            if e.errno in _LOCK_UNSUPPORTED or (readonly and e.errno == errno.EBADF):
                return False
            raise

    def __enter__(self) -> "FileLock":
        me = threading.get_ident()
        if self._owner == me:
            raise RuntimeError(f"FileLock({self.path!r}) is not reentrant")
        self._thread_lock.acquire()
        try:
            while True:
                self._ensure_handle()
                self._key = self._file_key()
                if self._key is not None and _holding_thread(self._key) == me:
                    raise RuntimeError(
                        f"{self.path!r} is already locked by this thread (another "
                        "FileLock or file_lock of the same file): waiting would "
                        "deadlock"
                    )
                self.held = self._try_lock()
                if self.held and not _is_same_file(self._fh.fileno(), self.path):
                    # The lock file was deleted and recreated (while we idled or
                    # waited): we hold an unlinked file. Lock the one on disk instead
                    # (#192). Deleted while held is not covered: best effort.
                    _unlock(self._fh)
                    self.held = False
                    self._drop_handle()
                    continue
                break
            if self.held:
                _holder_of_file[self._key] = (me, weakref.ref(self))
            self._owner = me
        except BaseException:
            self._thread_lock.release()
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self._owner != threading.get_ident():
            return  # a forked child leaving the section its parent entered
        try:
            if self.held:
                self.held = False
                # forgotten before the unlock: the next holder registers itself
                _, ref = _holder_of_file.get(self._key, (None, None))
                if ref is not None and ref() is self:
                    del _holder_of_file[self._key]
                _unlock(self._fh)
        finally:
            self._owner = None
            self._thread_lock.release()

    def close(self) -> None:
        """Release the kept handle (not from inside the ``with`` block)."""
        if self._owner == threading.get_ident():
            raise RuntimeError("close() called while holding the lock")
        with self._thread_lock:
            if self._closer is not None:
                self._closer()  # closes the handle, once
            self._fh = self._closer = None


@contextmanager
def file_lock(
    path,
    *,
    sidecar: str = DFLT_LOCK_SIDECAR,
    poll_interval: float = DFLT_POLL_INTERVAL,
):
    """Hold an exclusive advisory lock on ``path``'s sidecar (see :class:`FileLock`);
    yields whether it is held.

    Cross-process and cross-platform (``flock`` on POSIX, ``msvcrt.locking`` on
    Windows). Take it around every append, read and :func:`atomic_write` of ``path``
    so they cannot interleave. The body still runs when locking is unavailable
    (read-only folder, filesystem without lock support): the yielded value is then
    ``False``. A lock file that exists but is not writable is opened read-only.
    Nesting it on the same path in one thread raises ``RuntimeError`` (it would
    deadlock); use one section.

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "data.json")
    >>> with file_lock(path) as held:
    ...     atomic_write(path, b"{}")
    >>> held, os.path.exists(path + ".lock")
    (True, True)
    """
    lock = FileLock(path, sidecar=sidecar, poll_interval=poll_interval)
    try:
        with lock:
            yield lock.held
    finally:
        lock.close()


# ---------------------------------------------------------------------------
# LockedAppender

#: Whether a :class:`LockedAppender` keeps its file open between appends. Not on
#: Windows: an open handle there makes the ``os.replace`` of a compaction fail.
DFLT_KEEP_HANDLE = os.name != "nt"

_APPEND_FLAGS = os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)


def _missing_end(fd: int, line_end: bytes) -> bytes:
    """What the file ``fd`` lacks to end with ``line_end``: ``b""`` when it is empty or
    ends with it; the rest of it when it ends with a part of it (a torn ``\\r`` of
    ``\\r\\n`` gets just ``\\n``); else all of it."""
    size = os.fstat(fd).st_size
    if not size:
        return b""
    n = min(len(line_end), size)
    os.lseek(fd, size - n, os.SEEK_SET)  # O_APPEND: writes still go to the end
    tail = os.read(fd, n)
    k = next(k for k in range(n, -1, -1) if tail.endswith(line_end[:k]))
    return line_end[k:]


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data).cast("B")  # os.write counts bytes, not items
    while view:
        view = view[os.write(fd, view) :]


class LockedAppender:
    r"""Appends to ``path`` under a :class:`FileLock`, following the file when an
    :func:`atomic_write` (made under the same lock, e.g. a compaction) replaces it.

    Each append is one unbuffered ``O_APPEND`` write, so nothing is pending between
    appends: a failed append leaves nothing to land later, and an inherited handle
    (after a fork) is safe to share. The handle is kept between appends
    (``keep_handle``) and reopened when the file at ``path`` is no longer the one it
    holds, or after a failed append.

    To replace the file, hold the appender's lock, so no append lands in the old file
    after it was read: ``with appender.lock: atomic_write(path, compacted)``. Whether
    the lock is actually held there is ``appender.lock.held`` (see :class:`FileLock`).
    ``with appender:`` does not lock; it only closes on exit. Atomic appends and tail
    healing assume the lock is held by every writer: when it cannot be (read-only
    folder, filesystem without locks), appends are best effort.

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "log.jsonl")
    >>> log = LockedAppender(path, line_end=b"\n")
    >>> log.append(b'{"a": 1}\n')
    >>> with log.lock:
    ...     atomic_write(path, b'{"compacted": true}\n')
    >>> log.append(b'{"b": 2}\n')
    >>> open(path, "rb").read()
    b'{"compacted": true}\n{"b": 2}\n'
    >>> log.close()
    """

    def __init__(
        self,
        path,
        *,
        lock: "FileLock | None" = None,
        line_end: "bytes | None" = None,
        keep_handle: bool = DFLT_KEEP_HANDLE,
    ) -> None:
        """
        :param path: The file appended to (created if missing; its folder must exist).
        :param lock: The lock to append under. Default ``FileLock(path)``: the same
            sidecar every :func:`file_lock` of ``path`` uses.
        :param line_end: Record terminator. When given, a file whose last record is
            torn (a crash or a failed write, by any writer) is completed with it
            before the next append, so the torn record cannot swallow that append.
            ``None``: bytes are appended as given.
        :param keep_handle: Keep the file open between appends (fewer opens). Leave it
            off on Windows, where the open handle makes replacing the file fail, and
            on NFS, where attribute caching can hide a replacement.
        """
        self.path = os.fsdecode(os.fspath(path))
        self.lock = FileLock(self.path) if lock is None else lock
        self.line_end = line_end
        self.keep_handle = keep_handle
        self._fd = None
        self._closer = None  # weakref.finalize closing the fd if we are never closed

    def append(self, data: bytes) -> None:
        """Append ``data`` under the lock, to the file now at ``path``."""
        with self.lock:
            try:
                if self._fd is not None and not _is_same_file(self._fd, self.path):
                    self._close_fd()  # replaced since the last append
                if self._fd is None:
                    self._open()
                if self.line_end:
                    _write_all(self._fd, _missing_end(self._fd, self.line_end))
                _write_all(self._fd, data)
            except BaseException:
                self._close_fd()  # the next append reopens and heals the tail
                raise
            if not self.keep_handle:
                self._close_fd()

    def _open(self) -> None:
        access = os.O_RDWR if self.line_end else os.O_WRONLY  # healing reads the tail
        self._fd = os.open(self.path, _APPEND_FLAGS | access, 0o666)
        self._closer = weakref.finalize(self, os.close, self._fd)

    def _close_fd(self) -> None:
        # forgotten first: a failed close cannot leave us holding a dead fd
        closer, self._closer, self._fd = self._closer, None, None
        if closer is not None:
            closer()  # closes the fd, once

    def close(self) -> None:
        """Close the file and the lock's handle (both reopen on the next append).
        Not from inside ``with appender.lock:`` (the lock is not reentrant)."""
        with self.lock:
            self._close_fd()
        self.lock.close()

    def __enter__(self) -> "LockedAppender":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Conditional writes: compare-and-set and create-once


def sha256_version(data: bytes) -> str:
    """The default opaque version of stored bytes: their sha256 hex digest (what
    ``dol.content_hash`` gives).

    >>> sha256_version(b"")[:8]
    'e3b0c442'
    """
    return hashlib.sha256(data).hexdigest()


class WriteConflict(ValueError):
    """A conditional write found a stored version other than the expected one.

    ``key`` is the path as the caller gave it, ``expected`` what the writer said it
    read (``None``: nothing stored), ``actual`` the version found (``None``: nothing
    stored).
    """

    def __init__(self, key, expected, actual):
        super().__init__(f"{key}: expected version {expected!r}, found {actual!r}")
        self.key, self.expected, self.actual = key, expected, actual

    def __reduce__(self):
        # ``args`` holds the message, not the constructor's arguments, so the default
        # reduce could not rebuild the exception in another process (a conflict
        # raised in a worker became ``BrokenProcessPool`` in the parent).
        return (type(self), (self.key, self.expected, self.actual), self.__dict__)


class KeyConflict(WriteConflict):
    """A create-once key already holds different content (``expected`` is ``None``)."""

    def __init__(self, key, actual=None):
        ValueError.__init__(self, f"{key}: already written with different content")
        self.key, self.expected, self.actual = key, None, actual

    def __reduce__(self):
        return (type(self), (self.key, self.actual), self.__dict__)


def _read_bytes_or_none(path: str) -> "bytes | None":
    try:
        with open(path, "rb") as fp:
            return fp.read()
    except FileNotFoundError:
        return None


def _as_bytes(data, who: str) -> bytes:
    if not isinstance(data, _BYTES_LIKE):
        raise TypeError(
            f"{who} takes bytes-like data, not {type(data).__name__}: the version of "
            "the new content must be computable before it is written"
        )
    return bytes(data)


@contextmanager
def _conditional_section(path, who: str, lock, warn_unlocked: bool):
    """Hold ``path``'s lock (or the ``lock`` given) for a read-check-write section."""
    own_lock = lock is None
    if own_lock:
        lock = FileLock(os.fsdecode(path) if not isinstance(path, str) else path)
    try:
        with lock as entered:
            if not _is_held(entered) and warn_unlocked:
                warnings.warn(
                    f"{who}: could not lock {path!r}; concurrent writers may "
                    "overwrite each other",
                    stacklevel=4,
                )
            yield
    finally:
        if own_lock:
            lock.close()


def put_if_match(
    path,
    data: bytes,
    *,
    if_match: "str | None" = None,
    if_none_match: bool = False,
    version: Callable = sha256_version,
    lock=None,
    warn_unlocked: bool = True,
    fsync: bool = False,
    perms: "int | None" = None,
    retry: Callable = DFLT_RETRY,
) -> str:
    """Write ``data`` to ``path`` only if the stored version is the expected one.

    :param data: Bytes-like (not an iterable of chunks: its version must be known
        before it is written).
    :param if_match: The version the writer read (``If-Match``): refused with
        :class:`WriteConflict` unless the stored bytes have exactly that version, so a
        missing file always conflicts.
    :param if_none_match: ``True`` (``If-None-Match: *``): refused unless nothing is
        stored. Not together with ``if_match``.
    :param version: ``bytes -> version`` of the stored bytes, opaque to callers
        (compared with ``==``). Default :func:`sha256_version`. It is computed from a
        full read of the stored file, under the lock.
    :param lock, warn_unlocked: As for :func:`update_json`: the context manager to
        hold (pass ``contextlib.nullcontext()`` inside a section that already holds the
        file's lock), and whether to warn when the lock is not held.
    :param fsync, perms, retry: As for :func:`atomic_write`.

    With neither condition the write is unconditional. Returns the new version.
    Checked and written under the file's lock with :func:`atomic_write`: safe between
    processes on one machine, and only against writers that go through this function,
    :func:`update_json` or :func:`file_lock` (a plain write in between is lost). Not
    safe across machines over a synced folder.

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "doc.json")
    >>> v1 = put_if_match(path, b"{}", if_none_match=True)
    >>> v2 = put_if_match(path, b'{"a": 1}', if_match=v1)
    >>> try:
    ...     put_if_match(path, b'{"a": 2}', if_match=v1)  # stale
    ... except WriteConflict as conflict:
    ...     conflict.expected == v1, conflict.actual == v2
    (True, True)
    """
    if if_match is not None and if_none_match:
        raise ValueError("if_match and if_none_match are exclusive")
    data = _as_bytes(data, "put_if_match")
    new_version = version(data)
    physical = _physical_path(path)
    with _conditional_section(physical, "put_if_match", lock, warn_unlocked):
        stored = _read_bytes_or_none(physical)
        actual = None if stored is None else version(stored)
        if if_none_match and stored is not None:
            raise WriteConflict(path, None, actual)
        if if_match is not None and actual != if_match:
            raise WriteConflict(path, if_match, actual)
        atomic_write(physical, data, fsync=fsync, perms=perms, retry=retry)
    return new_version


def create_once(
    path,
    data: bytes,
    *,
    lock=None,
    warn_unlocked: bool = True,
    fsync: bool = False,
    perms: "int | None" = None,
    retry: Callable = DFLT_RETRY,
) -> bool:
    """Write ``data`` to ``path`` only if nothing is there; ``True`` when created.

    An identical second write is a no-op (``False``); different content raises
    :class:`KeyConflict` (a :class:`WriteConflict`). Same arguments, locking and scope
    as :func:`put_if_match`.

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "k")
    >>> create_once(path, b"x"), create_once(path, b"x")
    (True, False)
    >>> create_once(path, b"y")
    Traceback (most recent call last):
      ...
    dol.atomic.KeyConflict: ...: already written with different content
    """
    data = _as_bytes(data, "create_once")
    physical = _physical_path(path)
    with _conditional_section(physical, "create_once", lock, warn_unlocked):
        stored = _read_bytes_or_none(physical)
        if stored is None:
            atomic_write(physical, data, fsync=fsync, perms=perms, retry=retry)
            return True
        if stored == data:
            return False
        raise KeyConflict(path)


# ---------------------------------------------------------------------------
# update_json: a locked read-modify-write of one JSON file


class InvalidJSONError(ValueError):
    """The file :func:`update_json` was asked to update does not hold valid JSON."""


def update_json(
    path,
    change: Callable,
    *,
    default: "Callable | None" = dict,
    loads: Callable = json.loads,
    dumps: Callable = json.dumps,
    lock=None,
    warn_unlocked: bool = True,
    write: Callable = atomic_write,
):
    """Apply ``change`` to the JSON document at ``path`` under its lock; return what
    ``change`` returned.

    Under :func:`file_lock` of ``path``: read the document (a ``dict`` or ``list``),
    call ``change(obj)``, which mutates ``obj`` in place (and may raise, to write
    nothing), then :func:`atomic_write` it back, only if ``dumps`` of it changed. So a
    no-op neither creates the file nor moves its mtime, and a file nobody changed
    keeps its formatting. What ``change`` returns is handed back, never written.

    The read is strict: only a missing file starts from ``default()``. Any other read
    error propagates, and invalid JSON raises :class:`InvalidJSONError` (a
    ``ValueError``): writing "default plus this change" over a file that could not
    be read would destroy what it held.

    :param path: The JSON file; its folder must exist.
    :param default: Factory for the document when ``path`` does not exist. ``None``
        means the record must already exist: a missing file raises
        ``FileNotFoundError`` naming ``path`` (and, as it is raised before the lock is
        taken when it can be, creates nothing).
    :param loads, dumps: The codec. ``loads`` gets bytes; ``dumps`` may return str or
        bytes (e.g. ``functools.partial(json.dumps, indent=2)``, or orjson's). Change
        is detected by comparing ``dumps`` before and after, so it must be
        deterministic.
    :param lock: The context manager to hold. Default: the :class:`FileLock` every
        :func:`file_lock` of ``path`` takes. Any other works; whether it is held is
        the ``held`` of what it yields, else the truth of what it yields (``None``,
        e.g. ``nullcontext()``, counts as held). Called while this thread already
        holds the file's lock, the default lock raises ``RuntimeError``; inside a
        section that already holds it, pass ``lock=contextlib.nullcontext()``.
    :param warn_unlocked: Warn when the lock is not held (read-only folder,
        filesystem without locks), so the loss of the guarantee is not silent.
    :param write: How the new document's bytes reach ``path``: ``write(path, data)``,
        called under the lock. Default :func:`atomic_write` as is; e.g.
        ``functools.partial(atomic_write, fsync=True, perms=0o600)`` for a durable,
        owner-only record. It must replace ``path`` atomically, or a reader can see a
        torn document.

    >>> import tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "manifest.json")
    >>> update_json(path, lambda m: m.setdefault("clips", []).append("a.mp4"))
    >>> update_json(path, lambda m: len(m["clips"]))
    1
    >>> open(path).read()
    '{"clips": ["a.mp4"]}'
    >>> update_json(path, lambda m: {**m, "lost": True})  # returned, not written
    {'clips': ['a.mp4'], 'lost': True}
    >>> open(path).read()
    '{"clips": ["a.mp4"]}'

    ``default=None`` for a record that must already exist:

    >>> update_json(path + ".gone", lambda m: None, default=None)
    Traceback (most recent call last):
    ...
    FileNotFoundError: [Errno 2] update_json: the record must exist (default=None): '...manifest.json.gone'
    """
    path = os.fsdecode(path)
    if not os.path.basename(path):
        raise ValueError(f"update_json takes a file path, not {path!r}")
    folder = (
        os.path.dirname(path) or os.curdir
    )  # no abspath: it collapses '..' textually
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            errno.ENOENT, "update_json: the folder of the record does not exist", path
        )
    if default is None and not os.path.exists(path):
        # cheap early exit (no lock, no sidecar); the read under the lock decides
        raise _record_missing(path)
    own_lock = lock is None
    if own_lock:
        lock = FileLock(path)
    try:
        with lock as entered:
            if not _is_held(entered) and warn_unlocked:
                warnings.warn(
                    f"update_json: could not lock {path!r}; "
                    "concurrent updates may be lost",
                    stacklevel=2,  # the caller of update_json
                )
            obj = _read_json_strictly(path, default, loads)
            before = dumps(obj)
            result = change(obj)
            after = dumps(obj)
            if after != before:
                write(path, after.encode("utf-8") if isinstance(after, str) else after)
            return result
    finally:
        if own_lock:
            lock.close()


def _record_missing(path: str) -> FileNotFoundError:
    return FileNotFoundError(
        errno.ENOENT, "update_json: the record must exist (default=None)", path
    )


def _read_json_strictly(path: str, default: "Callable | None", loads: Callable):
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        if default is None:
            raise _record_missing(path) from None
        obj = default()
    else:
        try:
            obj = loads(data)
        except ValueError as e:
            raise InvalidJSONError(
                f"{path!r} is not valid JSON; nothing was written"
            ) from e
    if not isinstance(obj, (dict, list)):
        raise TypeError(
            f"update_json changes a dict or list in place, so it cannot update a "
            f"{type(obj).__name__} document ({path!r})"
        )
    return obj


def _is_held(entered) -> bool:
    """Whether a lock is held, from what its ``with`` yielded: its ``held`` (a
    :class:`FileLock`), else its truth (:func:`file_lock`'s bool); ``None`` (e.g.
    ``nullcontext()``, a ``threading.Lock``) counts as held."""
    return getattr(entered, "held", entered is None or bool(entered))


# ---------------------------------------------------------------------------
# locked_update: update_json's locked read-modify-write, for any read-write store

#: Values ``change`` cannot mutate in place, so :func:`locked_update` refuses them.
_IMMUTABLE = (str, bytes, int, float, complex, tuple, frozenset, type(None))


def locked_update(
    store,
    key,
    change: Callable,
    *,
    lock,
    default: "Callable | None" = dict,
    snapshot: Callable = pickle.dumps,
    warn_unlocked: bool = True,
):
    """Apply ``change`` to ``store[key]`` while holding ``lock``; return what ``change``
    returned. :func:`update_json` is the same step for one JSON file (#186).

    Holding ``lock``: read ``store[key]``, call ``change(value)``, which mutates the
    value in place (and may raise, to write nothing), then write it back with
    ``store[key] = value``, only if ``snapshot`` of it changed. So a no-op neither
    creates the key nor rewrites it. What ``change`` returns is handed back, never
    written. The value must be mutable (a dict, a list...): an immutable one
    (``str``, ``bytes``, a number, a tuple) raises ``TypeError``, as nothing done to
    it could be written. A store that hands back its own object (a ``dict``, a
    cache) keeps what a failing ``change`` did to it before raising; a store that
    reads a fresh copy (files) keeps nothing.

    The read is strict: a ``KeyError`` starts from ``default()`` only when ``key in
    store`` is false too (a decoder's ``KeyError`` on a stored value propagates); any
    other error propagates. So use a store whose ``KeyError`` means "missing" and
    nothing else: ``Files(rootdir, atomic=True)`` (atomic writes and
    ``strict_key_errors=True``) rather than a plain ``Files``, which reports a
    permission error as a ``KeyError`` too, and "default plus this change" would then
    overwrite what could not be read.

    :param store: A read-write mapping. For readers in other processes never to see a
        half-written value, its writes must be atomic (``Files(..., atomic=True)``).
    :param key: The key updated.
    :param lock: The context manager every writer of ``key`` holds, e.g.
        ``file_lock(path_of_key)`` across processes, or a ``threading.Lock`` within
        one. Required: no lock fits every store, and a lock only this process sees
        would lose updates silently. Whether it is held is the ``held`` of what it
        yields, else its truth (``None`` counts as held).
    :param default: Factory for the value when ``key`` is missing. ``None`` means
        the key must exist: a missing key raises ``KeyError`` (and ``change`` is not
        called).
    :param snapshot: What is compared before and after ``change`` to decide whether
        to write: deterministic, and different whenever the stored value would be.
        Default ``pickle.dumps`` (``1`` and ``True`` differ, unlike ``==``); pass the
        store's own encoder (e.g. ``json.dumps``) to compare what is written, and for
        values pickle refuses (functions, open files). A set or shared references
        may pickle differently with no real change: one needless write, no loss.
    :param warn_unlocked: Warn when the lock is not held (read-only folder,
        filesystem without locks), so the loss of the guarantee is not silent.

    >>> import threading
    >>> store, lock = {}, threading.Lock()
    >>> locked_update(store, "clips", lambda m: m.setdefault("a", []).append(1), lock=lock)
    >>> locked_update(store, "clips", lambda m: len(m["a"]), lock=lock)
    1
    >>> store
    {'clips': {'a': [1]}}
    >>> locked_update(store, "none", lambda m: None, lock=lock)  # a no-op writes nothing
    >>> "none" in store
    False
    >>> locked_update(store, "gone", lambda m: None, lock=lock, default=None)
    Traceback (most recent call last):
    ...
    KeyError: "locked_update: the key must exist (default=None): 'gone'"
    """
    with lock as entered:
        if not _is_held(entered) and warn_unlocked:
            warnings.warn(
                f"locked_update: could not hold the lock of {key!r}; "
                "concurrent updates may be lost",
                stacklevel=2,  # the caller of locked_update
            )
        try:
            value = store[key]
        except KeyError as e:
            if key in store:
                raise  # stored, but could not be read: never overwrite it
            if default is None:
                raise KeyError(
                    f"locked_update: the key must exist (default=None): {key!r}"
                ) from e
            value = default()
        if isinstance(value, _IMMUTABLE):
            raise TypeError(
                f"locked_update changes the value in place, so it cannot update a "
                f"{type(value).__name__} ({key!r})"
            )
        before = snapshot(value)
        result = change(value)
        if snapshot(value) != before:
            store[key] = value
        return result
