"""Opt-in strict key check (``dol.strict_keys``) for file stores whose keys come from outside.

``Files`` already refuses a key that leaves its root. It still accepts hidden names,
names shaped like ``atomic_write``'s temp files, empty and ``.`` segments, trailing
separators and (on Windows) reserved names. For a store that takes keys from users or
requests, wrap it::

    store = strict_keys(mk_dirs_if_missing(Files(rootdir)))
    store['notes/a.txt'] = b'ok'
    store['.git/config'] = b''    # KeyValidationError, before any file or folder is made

``strict_keys`` is a key-validating wrapper: nothing about the wrapped store changes, and
the unwrapped ``Files`` keeps its behaviour. Each rule is a function
``(segment, *, windows) -> reason or None`` run on every segment of the key ; pass your own ``rules`` to add or drop one.

>>> import tempfile
>>> from dol.filesys import Files, mk_dirs_if_missing
>>> s = strict_keys(mk_dirs_if_missing(Files(tempfile.mkdtemp())))
>>> s['a/b.txt'] = b'ok'
>>> s['a/.hidden'] = b'no'
Traceback (most recent call last):
  ...
dol.filesys.KeyValidationError: ...hidden name...
>>> 'a/.hidden' in s
False
"""

import os
import re
from typing import Callable, Iterable, Optional, Sequence

from dol.atomic import TEMP_NAME_PATTERN
from dol.base import Store
from dol.filesys import KeyValidationError

Rule = Callable[..., Optional[str]]

#: Names Windows reserves for devices, with or without an extension.
WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(0, 10)}
    | {f"LPT{i}" for i in range(0, 10)}
    | {f"COM{c}" for c in "¹²³"}
    | {f"LPT{c}" for c in "¹²³"}
)
_WINDOWS_BAD_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')


def empty_or_dot_segment(segment: str, *, windows: bool = False) -> Optional[str]:
    """Refuse an empty segment (``a//b``, a trailing separator) and ``.`` / ``..``."""
    if segment == "":
        return "empty segment (a doubled or trailing separator)"
    if segment in (".", ".."):
        return f"{segment!r} segment"
    return None


def hidden_name(segment: str, *, windows: bool = False) -> Optional[str]:
    """Refuse a hidden name: ``Files`` skips it when iterating (unless ``include_hidden``)."""
    return "hidden name" if segment.startswith(".") else None


#: The longest file name most file systems store, in bytes.
MAX_NAME_BYTES = 255


def unstorable_name(segment: str, *, windows: bool = False) -> Optional[str]:
    """Refuse control characters (including NUL) and names over :data:`MAX_NAME_BYTES`."""
    if any(ord(c) < 32 or ord(c) == 127 for c in segment):
        return "control character"
    if len(segment.encode("utf-8", "surrogatepass")) > MAX_NAME_BYTES:
        return f"name longer than {MAX_NAME_BYTES} bytes"
    return None


def temp_file_shape(segment: str, *, windows: bool = False) -> Optional[str]:
    """Refuse a name shaped like an ``atomic_write`` temp file."""
    return (
        "name shaped like an atomic_write temp file"
        if TEMP_NAME_PATTERN.fullmatch(segment)
        else None
    )


def windows_unsafe(segment: str, *, windows: bool = False) -> Optional[str]:
    """Refuse reserved device names and characters Windows cannot store (when ``windows``)."""
    if not windows:
        return None
    if segment.split(".")[0].rstrip().upper() in WINDOWS_RESERVED:
        return "Windows reserved device name"
    if _WINDOWS_BAD_CHARS.search(segment):
        return "character Windows cannot store"
    if segment != segment.rstrip(" ."):
        return "trailing space or dot (Windows drops it)"
    return None


DFLT_RULES = (
    empty_or_dot_segment,
    hidden_name,
    temp_file_shape,
    unstorable_name,
    windows_unsafe,
)


def key_problem(
    key: str,
    *,
    rules: Iterable[Rule] = DFLT_RULES,
    windows: bool = True,
) -> Optional[str]:
    """Why ``key`` is refused, or ``None``. ``key`` is the store's key, relative to its root.

    >>> key_problem('a/b.txt'), key_problem('a/.git/b'), key_problem('a/')
    (None, "hidden name in 'a/.git/b'", "empty segment (a doubled or trailing separator) in 'a/'")
    >>> key_problem('con.txt', windows=True)
    "Windows reserved device name in 'con.txt'"
    """
    if not isinstance(key, str):
        return f"non-string key {key!r}"
    seps = {os.sep, "/"} | ({"\\"} if windows else set())
    segments = re.split("[" + re.escape("".join(seps)) + "]", key)
    for segment in segments:
        for rule in rules:
            reason = rule(segment, windows=windows)
            if reason:
                return f"{reason} in {key!r}"
    return None


class StrictKeys(Store):
    """A store whose keys are checked first: see :func:`strict_keys`."""

    def __init__(self, store, *, check: Callable[[str], str]):
        super().__init__(store)
        self._check = check

    def _id_of_key(self, k):
        return self._check(k)

    def __contains__(self, k):
        try:
            return super().__contains__(k)
        except KeyValidationError:
            return False


def strict_keys(
    store,
    *,
    rules: Sequence[Rule] = DFLT_RULES,
    windows: bool = True,
) -> StrictKeys:
    """Wrap ``store`` so keys are checked before anything is read, written or deleted.

    A refused key raises :class:`dol.filesys.KeyValidationError` (a ``KeyError``) from
    ``[]``, ``[]=`` and ``del``, before a file or folder is touched; ``key in store`` is
    just ``False``, and ``get`` / ``pop(k, default)`` return the default, as for any
    ``KeyError``. ``windows=True`` (the default) also applies the Windows rules, so a
    store that is later synced to Windows or SMB stays safe; pass ``windows=False`` to
    follow POSIX rules only. Keys are the store's own (relative to its root): one that starts with a
    separator has an empty first segment and is refused.
    """
    rules = tuple(rules)

    def check(key):
        reason = key_problem(key, rules=rules, windows=windows)
        if reason:
            raise KeyValidationError(f"Key not accepted: {reason}")
        return key

    return StrictKeys(store, check=check)
