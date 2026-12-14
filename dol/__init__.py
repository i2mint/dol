"""Core tools to build simple interfaces to complex data sources and bend the interface to your will (and need).

``dol`` wraps any storage backend (files, S3, databases, dicts) behind a dict-like
interface, and transforms that interface with composable layers. Start with
``wrap_kvs`` (key/value transforms), the file stores (``Files``, ``TextFiles``,
``JsonFiles``, ``PickleFiles``), the ready-made codecs (``ValueCodecs``, ``KeyCodecs``),
``filt_iter`` (key filtering) and ``cache_this`` (caching).

    >>> from dol import wrap_kvs
    >>> import json
    >>> s = wrap_kvs({}, value_decoder=json.loads, value_encoder=json.dumps)
    >>> s['a'] = {'x': 1}
    >>> s['a'], s.store
    ({'x': 1}, {'a': '{"x": 1}'})
"""

import os

# from contextlib import suppress

file_sep = os.path.sep


# from dol.base import (
#     Collection,  # base class for collections (adds to collections.abc.Collection)
#     MappingViewMixin,
#     KvReader,  # base class for kv readers (adds to collections.abc.Mapping)
#     KvPersister,  # base for kv persisters (adds to collections.abc.MutableMapping)
#     Reader,  # TODO: deprecate? (now KvReader)
#     Persister,  # TODO: deprecate? (now KvPersister)
#     kv_walk,  # walk a kv store
#     Store,  # base class for stores (adds hooks for key and value transforms)
#     BaseKeysView,  # base class for keys views
#     BaseValuesView,  # base class for values views
#     BaseItemsView,  # base class for items views
#     KT,  # Key type,
#     VT,  # Value type
# )


from dol.tools import (
    store_aggregate,  # aggregate stores keys and values into an aggregate object (e.g. string concatenation)
)

from dol.kv_codecs import ValueCodecs, KeyCodecs

from dol.base import (
    Collection,  # base class for collections (adds to collections.abc.Collection)
    KvReader,  # base class for kv readers (adds to collections.abc.Mapping)
    KvPersister,  # base for kv persisters (adds to collections.abc.MutableMapping)
    Reader,  # TODO: deprecate? (now KvReader)
    Persister,  # TODO: deprecate? (now KvPersister)
    kv_walk,  # walk a kv store
    Store,  # base class for stores (adds hooks for key and value transforms)
    wrapped_self,  # recover the outer (transform-applying) store inside a wrapped method
)


from dol.base import KT, VT, BaseKeysView, BaseValuesView, BaseItemsView


from dol.zipfiledol import (
    zip_decompress,
    ZipReader,
    ZipInfoReader,
    FilesOfZip,  # read-only access to files in a zip archive
    FileStreamsOfZip,
    FlatZipFilesReader,
    ZipFiles,  # read-write-delete access to files in a zip archive
    ZipStore,  # back-compatible alias of ZipFiles
    ZipFileStreamsReader,
    remove_mac_junk_from_zip,
)

from dol.gitignore import (
    gitignore_matcher,
)  # key filter: .gitignore lines by git's rules

from dol.filesys import (
    Files,  # read-write-delete access to files; relative paths, bytes values
    FilesReader,  # read-only version of LocalFiles,
    TextFiles,  # read-write-delete access to text files; relative paths, str values
    ensure_dir,  # function to create a directory, if missing
    dir_made,  # context manager: make dirs for a write, unmake them if it fails
    mk_dirs_if_missing,  # store deco to create directories on write, when missing
    MakeMissingDirsStoreMixin,  # Mixin to enable auto-dir-making on write
    resolve_path,  # to get a full path (resolve ~ and .),
    resolve_dir,  # to get a full path (resolve ~ and .) and ensure it is a directory
    DirReader,  # recursive read-only access to directories,
    temp_dir,  # make a temporary directory,
    path_of,  # file-system path of a key in a (possibly wrapped) file store
    PickleFiles,  # CRUD access to pickled files
    JsonFiles,  # CRUD access to jsob files,
    Jsons,  # Same as JsonFiles, but with added .json extension handling
    create_directories,
    process_path,
    subfolder_stores,  # a store of stores, each store corresponding to a subfolder
)

from dol.atomic import atomic_write  # crash-safe file write (temp file + os.replace)
from dol.atomic import (
    atomic_delete,
)  # unlink, retried like atomic_write (dol.atomic.Retry)
from dol.atomic import (
    write_content_addressed,
    ContentNameMismatch,
)  # atomic write named by the content's hash
from dol.atomic import file_lock, FileLock  # cross-process advisory lock (sidecar file)
from dol.atomic import LockedAppender  # lock-held appends that follow a replaced file
from dol.atomic import interrupted_writes  # temps left by killed atomic writes
from dol.key_checks import strict_keys  # opt-in check of keys that come from outside
from dol.atomic import update_json  # locked read-modify-write of a JSON file
from dol.atomic import (
    put_if_match,  # compare-and-set write: If-Match / If-None-Match, opaque version
    create_once,  # write once; identical rewrite is a no-op, different is refused
    WriteConflict,
    KeyConflict,
)
from dol.atomic import (
    locked_update,
)  # locked read-modify-write of one key of any read-write store

from dol.util import (
    non_colliding_key,  # make a key that does not collide with existing keys
    get_app_folder,  # get the path to a folder for application data
    get_app_config_folder,  # get the path to a folder for application config
    AttributeMapping,  # a mapping that provides attribute-access to the keys that are valid attribute names
    Pipe,  # chain functions
    lazyprop,  # lazy evaluation of properties
    groupby,  # group items according to group keys
    not_a_mac_junk_path,  # filter function to filter out mac junk paths
    chain_get,  # a function to perform chained get operations (i.e. path keys get)
    written_bytes,  # transform a file-writing function into a bytes-writing function
    written_key,  # writes an object to a key and returns the key.
    read_from_bytes,  # transform a file-reading function into a bytes-reading function
)

from dol.trans import (
    wrap_kvs,  # transform store key and/or value
    FirstArgIsMapping,  # mark a transform whose first arg is the store (self), not data
    confirm_overwrite,  # wrap_kvs preset: confirm before overwriting a differing value
    mk_confirm_overwrite_preset,  # factory for a customizable confirm_overwrite preset
    on_overwrite,  # overwrite policy for a store: warn/raise/overwrite + same-value check
    filt_iter,  # filter store keys (and contains ready to use filters as attributes)
    cached_keys,  # cache store keys
    add_decoder,  # add a decoder (i.e. outcomming value transformer) to a store
    add_ipython_key_completions,  # add ipython key completions
    add_path_get,  # add a path_get method to store
    add_path_access,  # add path_get and path_set methods to store
    autoviv,  # opt-in write-through autovivification (add_path_access + create_missing)
    flatten,  # flatten a nested store
    flatten_store,  # unambiguous name for ``flatten`` (vs ``flatten_dict``)
    kv_wrap,  # different interface to wrap_kvs
    disable_delitem,  # disable ability to delete
    disable_setitem,  # disable ability to write to a store
    mk_read_only,  # disable ability to write to a store or delete its keys
    add_aliases,  # delegation-wrap any object and add aliases for its methods
    add_missing_key_handling,  # add a missing key handler to a store
    cache_iter,  # being deprecated
    store_decorator,  # Helper to make store decorators
)

from dol.caching import (
    cache_this,  # cache the result of "property" methods in a store
    add_extension,  # a helper (for cache_this) to make key functions
    lru_cache_method,  # A decorator to cache the result of a method, ignoring the first argument
    mk_cached_store,  # (old alias of cache_vals) wrap a store so it uses a cache
    cache_vals,  # wrap a store so it uses a cache
    store_cached,  # func memorizer using a specific store as its "memory"
    ensure_clear_to_kv_store,  # add a clear method to a store (removed by default)
)

from dol.appendable import mk_item2kv_for, appendable

from dol.naming import (
    StrTupleDict,  # convert from and to strings, tuples, and dicts.
)

from dol.paths import (
    flatten_dict,  # flatten a nested Mapping, getting a dict
    leaf_paths,  # get the paths to the leaves of a Mapping
    KeyTemplate,  # express strings, tuples, and dict keys from a string template
    mk_relative_path_store,  # transform path store into relative path store
    KeyPath,  # a class to represent a path to a key
    paths_getter,  # to make mapping extractors that use path_get
    path_get,  # get a value from a path
    path_set,  # set a value from a path (creating missing intermediate mappings)
    path_set_writeback,  # store-aware deep set with write-back (autovivification engine)
    path_del_writeback,  # store-aware deep delete with write-back
    PathContext,  # (prev_path, key, depth) handed to a contextual mk_missing factory
    PathCreationError,  # raised when autoviv is blocked/forbidden
    PathWritebackError,  # raised when a boundary write-back cannot be persisted
    path_filter,  # search through paths of a Mapping
    add_prefix_filtering,  # add a prefix filtering method to a store
    # PathMappedData,  # A mapping that extracts data from a mapping according to paths
)

from dol.dig import (
    inner_most_key,  # resolve a key through every layer of a wrapped store
    key_in_scope,  # whether a key passes every filt_iter scope of a wrapped store
    unravel_key,  # ... same, but yielding the key at each layer
)

from dol.explicit import invertible_maps, KeysReader


from dol.sources import (
    FuncReader,
    Attrs,
    ObjReader,
    FanoutReader,
    FanoutPersister,
    CascadedStores,  # multi-store writes to all stores and reads from first store.
    MultiSource,  # read-only Mapping composing multiple sources, tried in order.
)

from .content import (
    ContentRef,  # serializable stand-in for stored content (bytes) held in a record
    is_content_ref,  # predicate for a ContentRef instance or its wire-form dict
    content_hash,  # hex content hash (sha256 default) — the CAS key
    guess_mime_type,  # stdlib mimetypes guess from a filename/key
    content_url,  # fetchable URL via a backend's `url_for` seam, else None
    put_content,  # location-addressed write (caller supplies id) -> ContentRef
    add_content,  # content-addressed write (id = content hash, idempotent) -> ContentRef
    get_content,  # read bytes by ContentRef / wire dict / bare key
    delete_content,  # delete by ContentRef / wire dict / bare key
    ContentAddressedStore,  # CAS facade over an injected bytes backend
    with_content_addressing,  # factory: wrap a backend as a ContentAddressedStore
    SupportsUrlFor,  # Protocol: backend that can hand out a URL for a key
)


from dol import _relocated  # names that left the top level (#145), served below


def __getattr__(name):
    """Handle deprecated imports at module level."""
    import warnings

    if name == "get_app_data_folder":
        warnings.warn(
            "`get_app_data_folder` is deprecated. Use `get_app_config_folder` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return get_app_config_folder
    if name in _relocated.RELOCATED:  # issue #145: moved to xdol or to a submodule
        warnings.warn(
            _relocated.deprecation_message(name), DeprecationWarning, stacklevel=2
        )
        return _relocated.resolve(name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
