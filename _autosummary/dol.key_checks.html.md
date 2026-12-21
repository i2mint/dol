# dol.key_checks

Opt-in strict key check (`dol.strict_keys`) for file stores whose keys come from outside.

`Files` already refuses a key that leaves its root. It still accepts hidden names,
names shaped like `atomic_write`’s temp files, empty and `.` segments, trailing
separators and (on Windows) reserved names. For a store that takes keys from users or
requests, wrap it:

```default
store = strict_keys(mk_dirs_if_missing(Files(rootdir)))
store['notes/a.txt'] = b'ok'
store['.git/config'] = b''    # KeyValidationError, before any file or folder is made
```

`strict_keys` is a key-validating wrapper: nothing about the wrapped store changes, and
the unwrapped `Files` keeps its behaviour. Each rule is a function
`(segment, *, windows) -> reason or None` run on every segment of the key ; pass your own `rules` to add or drop one.

```pycon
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
```

### Module Attributes

| [`WINDOWS_RESERVED`](#dol.key_checks.WINDOWS_RESERVED)   | Names Windows reserves for devices, with or without an extension.   |
|---------------------------------------------------------------------|---------------------------------------------------------------------|
| [`MAX_NAME_BYTES`](#dol.key_checks.MAX_NAME_BYTES)     | The longest file name most file systems store, in bytes.            |

### Functions

| [`empty_or_dot_segment`](#dol.key_checks.empty_or_dot_segment)(segment, \*[, windows])   | Refuse an empty segment (`a//b`, a trailing separator) and `.` / `..`.                                                    |
|-------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| [`hidden_name`](#dol.key_checks.hidden_name)(segment, \*[, windows])            | Refuse a hidden name: `Files` skips it when iterating (unless `include_hidden`).                                          |
| [`key_problem`](#dol.key_checks.key_problem)(key, \*[, rules, windows])         | Why `key` is refused, or `None`.                                                                                          |
| [`strict_keys`](#dol.key_checks.strict_keys)(store, \*[, rules, windows])       | Wrap `store` so keys are checked before anything is read, written or deleted.                                             |
| [`temp_file_shape`](#dol.key_checks.temp_file_shape)(segment, \*[, windows])        | Refuse a name shaped like an `atomic_write` temp file.                                                                    |
| [`unstorable_name`](#dol.key_checks.unstorable_name)(segment, \*[, windows])        | Refuse control characters (including NUL) and names over [`MAX_NAME_BYTES`](#dol.key_checks.MAX_NAME_BYTES). |
| [`windows_unsafe`](#dol.key_checks.windows_unsafe)(segment, \*[, windows])         | Refuse reserved device names and characters Windows cannot store (when `windows`).                                        |

### Classes

| [`StrictKeys`](#dol.key_checks.StrictKeys)(store, \*, check)   | A store whose keys are checked first: see [`strict_keys()`](#dol.key_checks.strict_keys).   |
|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|

### dol.key_checks.MAX_NAME_BYTES *= 255*

The longest file name most file systems store, in bytes.

### *class* dol.key_checks.StrictKeys(store, `*`, check)

Bases: [`Store`](dol.base.html.md#dol.base.Store)

A store whose keys are checked first: see [`strict_keys()`](#dol.key_checks.strict_keys).

### dol.key_checks.WINDOWS_RESERVED *= frozenset({'AUX', 'COM0', 'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'COM²', 'COM³', 'COM¹', 'CON', 'CONIN$', 'CONOUT$', 'LPT0', 'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9', 'LPT²', 'LPT³', 'LPT¹', 'NUL', 'PRN'})*

Names Windows reserves for devices, with or without an extension.

### dol.key_checks.empty_or_dot_segment(segment, `*`, windows=False)

Refuse an empty segment (`a//b`, a trailing separator) and `.` / `..`.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### dol.key_checks.hidden_name(segment, `*`, windows=False)

Refuse a hidden name: `Files` skips it when iterating (unless `include_hidden`).

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### dol.key_checks.key_problem(key, \*, rules=(<function empty_or_dot_segment>, <function hidden_name>, <function temp_file_shape>, <function unstorable_name>, <function windows_unsafe>), windows=True)

Why `key` is refused, or `None`. `key` is the store’s key, relative to its root.

```pycon
>>> key_problem('a/b.txt'), key_problem('a/.git/b'), key_problem('a/')
(None, "hidden name in 'a/.git/b'", "empty segment (a doubled or trailing separator) in 'a/'")
>>> key_problem('con.txt', windows=True)
"Windows reserved device name in 'con.txt'"
```

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### dol.key_checks.strict_keys(store, \*, rules=(<function empty_or_dot_segment>, <function hidden_name>, <function temp_file_shape>, <function unstorable_name>, <function windows_unsafe>), windows=True)

Wrap `store` so keys are checked before anything is read, written or deleted.

A refused key raises [`dol.filesys.KeyValidationError`](dol.filesys.html.md#dol.filesys.KeyValidationError) (a `KeyError`) from
`[]`, `[]=` and `del`, before a file or folder is touched; `key in store` is
just `False`, and `get` / `pop(k, default)` return the default, as for any
`KeyError`. `windows=True` (the default) also applies the Windows rules, so a
store that is later synced to Windows or SMB stays safe; pass `windows=False` to
follow POSIX rules only. Keys are the store’s own (relative to its root): one that starts with a
separator has an empty first segment and is refused.

* **Return type:**
  [`StrictKeys`](#dol.key_checks.StrictKeys)

### dol.key_checks.temp_file_shape(segment, `*`, windows=False)

Refuse a name shaped like an `atomic_write` temp file.

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### dol.key_checks.unstorable_name(segment, `*`, windows=False)

Refuse control characters (including NUL) and names over [`MAX_NAME_BYTES`](#dol.key_checks.MAX_NAME_BYTES).

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

### dol.key_checks.windows_unsafe(segment, `*`, windows=False)

Refuse reserved device names and characters Windows cannot store (when `windows`).

* **Return type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]
