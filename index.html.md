# dol

Base builtin tools make and transform data object layers (dols).

The main idea comes in many names such as
[Data Access Object (DAO)](https://en.wikipedia.org/wiki/Data_access_object),
[Repository Pattern](https://www.cosmicpython.com/book/chapter_02_repository.html),
[Hexagonal architecture, or ports and adapters architecture](https://en.wikipedia.org/wiki/Hexagonal_architecture_(software))
for data.
But simply put, what `dol` provides is tools to make your interface with data be domain-oriented, simple, and isolated from the underlying data infrastucture. This makes the business logic code simple and stable, enables you to develop and test it without the need of any data infrastructure, and allows you to change this infrastructure independently.

The package is light-weight: Pure python; no third-party dependencies.

To install:

```default
pip install dol
```

[Documentation here](https://i2mint.github.io/dol/)

## For AI agents

`dol` ships tooling for coding agents. If you are one, start here.

**Skills** ([Agent Skills](https://agentskills.io) format), for any agent host. Install one with `gh skill`:

```bash
gh skill install i2mint/dol dol-dev-portability --agent claude-code   # or copilot, cursor, codex, gemini
```

| Skill                  | Use it to                                                                                                                          |
|------------------------|------------------------------------------------------------------------------------------------------------------------------------|
| `dol-dev-portability`  | keep dol working on Windows as well as Linux/macOS                                                                                 |
| `dol-dev-wrap-kvs`     | understand and safely modify dol’s core wrapping machinery — wrap_kvs, store_decorator, Store.wrap, and how transforms are applied |
| `dol-facade-authoring` | author a dol facade over a new storage system: the backend itself, not codecs on top of one                                        |
| `dol-store-building`   | build a dol store: wrap any storage backend                                                                                        |

**Instruction files**: `CLAUDE.md` (Claude Code).

**The documentation, machine-readable**: [`llms.txt`](https://i2mint.github.io/dol/llms.txt) indexes every page; [`dol.md`](https://i2mint.github.io/dol/dol.md) is the whole documentation in one file; every page has a `.md` twin; [`objects.inv`](https://i2mint.github.io/dol/objects.inv) maps symbols to URLs. The full list, with install lines, is on the site’s [For AI agents](https://i2mint.github.io/dol/ai-agents.html) page.

If you like writing your own code, the rest of this README is written for you, starting at the *Example use* section.

## Example use

Say you have a source backend that has pickles of some lists-of-lists-of-strings,
using the `.pkl` extension, and you want to copy this data to a target backend,
but saving them as gzipped csvs with the `csv.gz` extension.

We’ll first work with dictionaries instead of files here, so we can test more easily,
and safely.

```python
import pickle

src_backend = {
    "file_1.pkl": pickle.dumps([["A", "B", "C"], ["one", "two", "three"]]),
    "file_2.pkl": pickle.dumps([["apple", "pie"], ["one", "two"], ["hot", "cold"]]),
}
targ_backend = dict()
```

Here’s how you can do it with `dol` tools

```python
from dol import ValueCodecs, KeyCodecs, Pipe

# decoder here will unpickle data and remove remove the .pkl extension from the key
src_wrap = Pipe(KeyCodecs.suffixed(".pkl"), ValueCodecs.pickle())

# encoder here will convert the lists to csv string, the string into bytes,
# and the bytes will be gzipped.
# ... also, we'll add .csv.gz on write.
targ_wrap = Pipe(
    KeyCodecs.suffixed(".csv.gz"),
    ValueCodecs.csv() + ValueCodecs.str_to_bytes() + ValueCodecs.gzip(),
)

# Let's wrap our backends:
src = src_wrap(src_backend)
targ = targ_wrap(targ_backend)

# and copy src over to targ
print(f"Before: {list(targ_backend)=}")
targ.update(src)
print(f"After: {list(targ_backend)=}")
```

From the point of view of src and targ, you see the same thing.

```python
assert list(src) == list(targ) == ["file_1", "file_2"]
assert src["file_1"] == targ["file_1"] == [["A", "B", "C"], ["one", "two", "three"]]
```

But the backend of targ is different:

```python
src_backend["file_1.pkl"]
# b'\x80\x04\x95\x19\x00\x00\x00\x00\x00\x00\x00]\x94(]\x94(K\x01K\x02K\x03e]\x94(K\x04K\x05K\x06ee.'
targ_backend["file_1.csv.gz"]
# b'\x1f\x8b\x08\x00*YWe\x02\xff3\xd41\xd21\xe6\xe52\xd11\xd51\xe3\xe5\x02\x00)4\x83\x83\x0e\x00\x00\x00'
```

Now that you’ve tested your setup with dictionaries, you’re ready to move on to real,
persisted storage. If you wanted to do this with local files, you’d:

```python
from dol import Files
src = Files('PATH_TO_LOCAL_SOURCE_FOLDER')
targ = Files('PATH_TO_LOCAL_TARGET_FOLDER)
```

But you could do this with AWS S3 using tools from
[s3dol](https://github.com/i2mint/s3dol), or Azure using tools from
[azuredol](https://github.com/i2mint/azuredol), or mongoDB with
[mongodol](https://github.com/i2mint/mongodol),
github with [hubcap](https://github.com/thorwhalen/hubcap), and so on…

### Any fsspec URL is a dol store

For a backend that has no `*dol` package of its own (GCS, HTTP, SFTP, a zip, …), use [fsspec](https://filesystem-spec.readthedocs.io/) as the transport. `fsspec.get_mapper(url)` already returns a `MutableMapping`, so dol’s codecs wrap it directly, and dol itself still needs no dependency:

```python
import fsspec
from dol import Pipe, ValueCodecs, KeyCodecs

store = Pipe(
    ValueCodecs.str_to_bytes(),  # fsspec stores bytes
    ValueCodecs.json(),
    KeyCodecs.suffixed(".json"),
)(fsspec.get_mapper("gcs://my-bucket/prefix"))

store["config"] = {"a": 1}  # written as config.json
store["config"]  # {'a': 1}
```

Three things to know:

1. Put an explicit bytes codec (`ValueCodecs.str_to_bytes()`, `pickle`, …) under any codec that produces `str`: fsspec mappers store bytes, and backends disagree on `str` values (`memory://` raises `TypeError`, `s3://` silently encodes).
2. Keys are paths under the root, and nested keys (`sub/b`) are listed recursively.
3. A missing key raises `KeyError`, but a missing bucket raises `FileNotFoundError` when you list the store.

For S3, prefer [s3dol](https://github.com/i2mint/s3dol): it adds bucket management, provider presets, an error taxonomy and large-object support that a plain fsspec mapper does not have.

All of these extensions provide adapters from various data sources/targets to the
dict-like interface (called “Mapping” in python typing).
What `dol` provides are base tools to make a path from these to the interface
that makes sense for the domain, or business logic in front of you,
so that you can purify your code from implementation details, and therefore be
create more robust and flexible code as far as data operations are concerned.

## A list various packages that use dol

`dol` provides tools to create the dict-like interface to data you need.
If you want to just use existing interfaces, build on it, or find examples of how to make such
interfaces, check out the ever-growing list of `dol`-using projects:

- [mongodol](https://github.com/i2mint/mongodol): For MongoDB
- [tabled](https://github.com/i2mint/tabled): Data as `pandas.DataFrame` from various sources
- [msword](https://pypi.org/project/msword/): Simple mapping view to docx (Word Doc) elements
- [sshdol](https://github.com/i2mint/sshdol): Remote (ssh) files access
- [haggle](https://github.com/otosense/haggle): Easily search, download, and use kaggle datasets.
- [pyckup](https://github.com/i2mint/pyckup): Grab data simply and define protocols for others to do the same.
- [hubcap](https://pypi.org/project/hubcap/): Dict-like interface to github.
- [graze](https://github.com/thorwhalen/graze): Cache the internet.
- [grub](https://github.com/thorwhalen/grub): A ridiculously simple search engine maker.
- [hear](https://github.com/otosense/hear): Read/write audio data flexibly.

Just for fun projects:

- [cult](https://github.com/thorwhalen/cult): Religious texts search engine. 18mn application of `grub`.
- [laugh](https://github.com/thorwhalen/laugh): A joke finder.

# Use cases

## Interfacing reads

How many times did someone share some data with you in the form of a zip of some nested folders
whose structure and naming choices are fascinatingly obscure? And how much time do you then spend to write code
to interface with that freak of nature? Well, one of the intents of dol is to make that easier to do.
You still need to understand the structure of the data store and how to deserialize these datas into python
objects you can manipulate. But with the proper tool, you shouldn’t have to do much more than that.

## Changing where and how things are stored

Ever have to switch where you persist things (say from file system to S3), or change the way key into your data,
or the way that data is serialized? If you use dol tools to separate the different storage concerns,
it’ll be quite easy to change, since change will be localized. And if you’re dealing with code that was already
written, with concerns all mixed up, dol should still be able to help since you’ll be able to
more easily give the new system a facade that makes it look like the old one.

All of this can also be applied to data bases as well, in-so-far as the CRUD operations you’re using
are covered by the base methods.

## Adapters: When the learning curve is in the way of learning

Shinny new storage mechanisms (DBs etc.) are born constantly, and some folks start using them, and we are eventually lead to use them
as well if we need to work with those folks’ systems. And though we’d love to learn the wonderful new
capabilities the new kid on the block has, sometimes we just don’t have time for that.

Wouldn’t it be nice if someone wrote an adapter to the new system that had an interface we were familiar with?
Talking to SQL as if it were mongo (or visa versa). Talking to S3 as if it were a file system.
Now it’s not a long term solution: If we’re really going to be using the new system intensively, we
should learn it. But when you just got to get stuff done, having a familiar facade to something new
is a life saver.

dol would like to make it easier for you roll out an adapter to be able to talk
to the new system in the way **you** are familiar with.

## Thinking about storage later, if ever

You have a new project or need to write a new app. You’ll need to store stuff and read stuff back.
Stuff: Different kinds of resources that your app will need to function. Some people enjoy thinking
of how to optimize that aspect. I don’t. I’ll leave it to the experts to do so when the time comes.
Often though, the time is later, if ever. Few proof of concepts and MVPs ever make it to prod.

So instead, I’d like to just get on with the business logic and write my program.
So what I need is an easy way to get some minimal storage functionality.
But when the time comes to optimize, I shouldn’t have to change my code, but instead just change the way my
DAO does things. What I need is dol.

## Remove data access entropy

Data comes from many different sources, organization, and formats.

Data is needed in many different contexts, which comes with its own natural data organization and formats.

In between both: A entropic mess of ad-hoc connections and annoying time-consuming and error prone boilerplate.

`dol` (and it’s now many extensions) is there to mitigate this.

The design gods say SOC, DRY, SOLID\* and such. That’s good design, yes. But it can take more work to achieve these principles.
We’d like to make it *easier* to do it right than do it wrong.

 *(\*) Separation (Of) Concerns, Don’t Repeat Yourself, https://en.wikipedia.org/wiki/SOLID))*

We need to determine what are the most common operations we want to do on data, and decide on a common way to express these operations, no matter what the implementation details are.

- get/read some data
- set/write some data
- list/see what data we have
- filter
- cache
  …

Looking at this, we see that the base operations for complex data systems such as data bases and file systems overlap significantly with the base operations on python (or any programming language) objects.

So we’ll reflect this in our choice of a common “language” for these operations. For examples, once projected to a `dol` object, iterating over the contents of a data base, or over files, or over the elements of a python (iterable) object should look the same, in code. Achieving this, we achieve SOC, but also set ourselves up for tooling that can assume this consistency, therefore be DRY, and many of the SOLID principles of design.

Also mentionable: So far, `dol` core tools are all pure python – no dependencies on anything else.

Now, when you want to specialize a store (say talk to data bases, web services, acquire special formats (audio, etc.)), then you’ll need to pull in a few helpful packages. But the core tooling is pure.

# A few words about design

By store we mean key-value store. This could be files in a filesystem, objects in s3, or a database. Where and
how the content is stored should be specified, but StoreInterface offers a dict-like interface to this.

```none
__getitem__ calls: _id_of_key			                    _obj_of_data
__setitem__ calls: _id_of_key		        _data_of_obj
__delitem__ calls: _id_of_key
__iter__    calls:	            _key_of_id
```

```python
>>> from dol import Store
```

A Store can be instantiated with no arguments. By default it will make a dict and wrap that.

```python
>>> # Default store: no key or value conversion ################################################
>>> s = Store()
>>> s['foo'] = 33
>>> s['bar'] = 65
>>> assert list(s.items()) == [('foo', 33), ('bar', 65)]
>>> assert list(s.store.items()) == [('foo', 33), ('bar', 65)]  # see that the store contains the same thing
```

Now let’s make stores that have a key and value conversion layer
input keys will be upper cased, and output keys lower cased
input values (assumed int) will be converted to ascii string, and visa versa

```python
>>>
>>> def test_store(s):
...     s['foo'] = 33  # write 33 to 'foo'
...     assert 'foo' in s  # __contains__ works
...     assert 'no_such_key' not in s  # __nin__ works
...     s['bar'] = 65  # write 65 to 'bar'
...     assert len(s) == 2  # there are indeed two elements
...     assert list(s) == ['foo', 'bar']  # these are the keys
...     assert list(s.keys()) == ['foo', 'bar']  # the keys() method works!
...     assert list(s.values()) == [33, 65]  # the values() method works!
...     assert list(s.items()) == [('foo', 33), ('bar', 65)]  # these are the items
...     assert list(s.store.items()) == [('FOO', '!'), ('BAR', 'A')]  # but note the internal representation
...     assert s.get('foo') == 33  # the get method works
...     assert s.get('no_such_key', 'something') == 'something'  # return a default value
...     del(s['foo'])  # you can delete an item given its key
...     assert len(s) == 1  # see, only one item left!
...     assert list(s.items()) == [('bar', 65)]  # here it is
>>>
```

We can introduce this conversion layer in several ways.

Here are few…

## by subclassing

```python
>>> # by subclassing ###############################################################################
>>> class MyStore(Store):
...     def _id_of_key(self, k):
...         return k.upper()
...     def _key_of_id(self, _id):
...         return _id.lower()
...     def _data_of_obj(self, obj):
...         return chr(obj)
...     def _obj_of_data(self, data):
...         return ord(data)
>>> s = MyStore(store=dict())  # note that you don't need to specify dict(), since it's the default
>>> test_store(s)
>>>
```

## by assigning functions to converters

```python
>>> # by assigning functions to converters ##########################################################
>>> class MyStore(Store):
...     def __init__(self, store, _id_of_key, _key_of_id, _data_of_obj, _obj_of_data):
...         super().__init__(store)
...         self._id_of_key = _id_of_key
...         self._key_of_id = _key_of_id
...         self._data_of_obj = _data_of_obj
...         self._obj_of_data = _obj_of_data
...
>>> s = MyStore(dict(),
...             _id_of_key=lambda k: k.upper(),
...             _key_of_id=lambda _id: _id.lower(),
...             _data_of_obj=lambda obj: chr(obj),
...             _obj_of_data=lambda data: ord(data))
>>> test_store(s)
>>>
```

## using a Mixin class

```python
>>> # using a Mixin class #############################################################################
>>> class Mixin:
...     def _id_of_key(self, k):
...         return k.upper()
...     def _key_of_id(self, _id):
...         return _id.lower()
...     def _data_of_obj(self, obj):
...         return chr(obj)
...     def _obj_of_data(self, data):
...         return ord(data)
...
>>> class MyStore(Mixin, Store):  # note that the Mixin must come before Store in the mro
...     pass
...
>>> s = MyStore()  # no dict()? No, because default anyway
>>> test_store(s)
```

## adding wrapper methods to an already made Store instance

```python
>>> # adding wrapper methods to an already made Store instance #########################################
>>> s = Store(dict())
>>> s._id_of_key=lambda k: k.upper()
>>> s._key_of_id=lambda _id: _id.lower()
>>> s._data_of_obj=lambda obj: chr(obj)
>>> s._obj_of_data=lambda data: ord(data)
>>> test_store(s)
```

# And more…

## Why the name?

- because it’s short
- because it’s cute
- because it reminds one of “russian dolls” (one way to think of wrappers)
- because we can come up with an acronym the contains “Data Object” in it.

## Historical note

Note: This project started as [`py2store`](https://github.com/i2mint/py2store).
`dol` is the core of py2store has now been factored out
and many of the specialized data object layers moved to separate packages.
`py2store` is acting more as an aggregator package – a shoping mall where you can quickly access many (but not all)
functionalities that use `dol`.

It’s advised to use `dol` (and/or its specialized spin-off packages) directly when the core functionality is all you need.
