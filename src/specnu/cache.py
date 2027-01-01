"""Results of slow calculations, kept in memory and in one SQLite file between runs.

    from specnu import cache
    c = cache.default()                         # shared by the whole process
    r = c.call("simulate", inputs, compute, cache.encode_simulation, cache.decode_simulation,
               code=[model])                    # computes only if nothing is stored

What is stored
    A key is a SHA-256 hash, so inputs such as molecular constants are present only as that
    hash. Results (energies, eigenvectors, line lists, warnings) are stored in plain form, not
    encrypted, in the cache folder of the user: %LOCALAPPDATA%\\specnu on Windows,
    ~/Library/Caches/specnu on macOS, $XDG_CACHE_HOME/specnu or ~/.cache/specnu elsewhere.
    SPECNU_CACHE_DIR names another folder and SPECNU_CACHE=0 turns caching off. The file can be
    deleted at any time when specnu is not running.

When a stored result is used
    The key covers the kind, the exact inputs and a fingerprint of the code: the source files
    of the model's class and its base classes, of the compute, encode and decode functions, and
    of everything these import (recursively, also imports inside functions), the attributes of
    the model object, compiled libraries next to these files, and the versions of numpy, scipy
    and other installed packages. So a changed model or solver never finds old results.

    If that cannot be established, the result is computed and not cached, and
    ``stats()["uncached"]`` says why. This is so for a class or function typed into a notebook
    or console (there is no source file to hash), for a model object with attributes that cannot
    be hashed, and for a file changed after this process started: the running code may be the
    old version, and its results must not be filed under the new one. Restarting fixes that.
    Not noticed: a module-level variable changed at run time, modules found by a computed name,
    and data files that a model reads. Put such things in the inputs.

Returned arrays are read-only views of immutable memory and bit-identical to the computed ones.
Trouble with the file (damaged, locked, full, not writable, written by a newer version) is never
an error: it means a miss, and stats() gives the reason.
"""
from __future__ import annotations

import ast
import atexit
import contextlib
import dataclasses
import hashlib
import importlib.machinery
import importlib.metadata
import inspect
import json
import math
import os
import platform
import shutil
import sqlite3
import struct
import sys
import threading
import time
import types
import weakref
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .core.types import Levels, LineList

FILE = "cache.sqlite3"
SCHEMA = 1                      # of the database; an older file is replaced
FORMAT = 1                      # of keys and entries; part of every key
APP_ID = 0x53504E55             # "SPNU", marks the file as ours
LIMIT = 1 << 30                 # bytes on disk
MEMORY = 256 << 20              # bytes in memory; one result at J max 150 has 74 MB
SLOW = 0.02                     # s; faster results stay in memory only
SHARE = 4                       # an entry may take 1/SHARE of the limit
SETTLE = 0.5                    # s; see `group` in Cache.put
ENTRY_MAX = 900 << 20           # SQLite allows 1e9 bytes
HEADER_MAX = 4 << 20
ARRAYS_MAX = 50_000
QUEUE_MAX, QUEUE_BYTES = 64, 256 << 20
RESERVE = 256 << 20             # disk space always left free
READ_WAIT, WRITE_WAIT = 0.1, 3.0    # s to wait for a lock held by another process
FLIGHT_WAIT = 600.0             # s to wait for another thread computing the same key
_ALIGN = 64
_DTYPES = {d.str: d for d in map(np.dtype, (
    "?", "i1", "u1", "<i2", "<u2", "<i4", "<u4", "<i8", "<u8", "<f2", "<f4", "<f8", "<c8",
    "<c16"))}
_STARTED = time.time()
_BUSY = (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class Uncacheable(ValueError):
    """This result cannot be cached. Raised by keys and encoders; Cache.call handles it."""


# ---- keys ----------------------------------------------------------------------------------

def _sized(tag, data):
    return tag + len(data).to_bytes(8, "little") + data


def _feed(h, x):
    """Add a canonical, unambiguous encoding of `x` to the hash `h`."""
    if isinstance(x, np.generic) and x.dtype.kind in "biufcSU" and x.dtype.char not in "gG":
        x = x.item()
    if x is None or isinstance(x, bool):
        h.update({None: b"N", True: b"T", False: b"F"}[x])
    elif isinstance(x, (int, float)):
        try:
            as_float = isinstance(x, float) or float(x) == x
        except OverflowError:
            as_float = False
        h.update(b"D" + struct.pack("<d", x) if as_float else _sized(b"I", hex(x).encode()))
    elif isinstance(x, complex):
        h.update(b"C" + struct.pack("<dd", x.real, x.imag))
    elif isinstance(x, str):
        h.update(_sized(b"S", x.encode("utf-8", "surrogatepass")))
    elif isinstance(x, (bytes, bytearray)):
        h.update(_sized(b"Y", bytes(x)))
    elif isinstance(x, (list, tuple)):
        h.update(_sized(b"L", b"%d" % len(x)))
        for v in x:
            _feed(h, v)
    elif isinstance(x, dict):
        h.update(_sized(b"M", b"%d" % len(x)))
        for k, v in sorted(((_digest(k), v) for k, v in x.items()), key=lambda p: p[0]):
            h.update(k)
            _feed(h, v)
    elif isinstance(x, (set, frozenset)):
        h.update(_sized(b"E", b"".join(sorted(map(_digest, x)))))
    elif type(x) in (np.ndarray, np.memmap):
        if x.dtype.kind not in "biufcSU":
            raise Uncacheable(f"an array of type {x.dtype} cannot be part of a key")
        h.update(_sized(b"A", repr((x.dtype.str, x.shape)).encode()))
        h.update(x if x.flags.c_contiguous and x.size and x.dtype.kind != "U" else x.tobytes())
    elif hasattr(x, "tocsr") and type(x).__module__.startswith("scipy.sparse"):
        c = x.tocsr()
        h.update(_sized(b"P", type(x).__name__.encode()))
        _feed(h, (x.shape, c.data, c.indices, c.indptr))
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        h.update(_sized(b"R", f"{type(x).__module__}.{type(x).__qualname__}".encode()))
        _feed(h, {f.name: getattr(x, f.name) for f in dataclasses.fields(x)})
    else:
        raise Uncacheable(f"a {type(x).__name__} cannot be part of a key")


def _digest(x):
    h = hashlib.sha256()
    _feed(h, x)
    return h.digest()


def digest(x) -> str:
    """SHA-256 of plain values, containers, arrays, sparse matrices and dataclasses.

    Floats count with their exact bits and arrays with type, shape and content. The order of a
    dict does not matter. 1 and 1.0 are the same, as constants may be given either way, but
    True and 1, and 0.0 and -0.0, are not. Anything else raises Uncacheable.
    """
    return _digest(x).hex()


# ---- fingerprint of the code ----------------------------------------------------------------

_code_lock = threading.Lock()
_code_memo: dict = {}           # names of modules -> (digest, {name: (module, spec)})


def _top(name):
    return name.partition(".")[0]


def _standard(name):
    return _top(name) in sys.stdlib_module_names and name != "__main__"


def _loaded(name):
    m = sys.modules.get(name)
    return m, getattr(m, "__spec__", None)


def _same_loaded(name, was):
    """Reloading keeps the module but gives it a new spec, which compares equal."""
    return all(a is b for a, b in zip(_loaded(name), was))


def _locate(name):
    """(path of the file or None, is a package) of a module, without importing it.

    None if there is no such module.
    """
    path, parts = None, name.split(".")
    for i in range(len(parts)):
        sub = ".".join(parts[:i + 1])
        m = sys.modules.get(sub)
        if m is not None:
            found, path = getattr(m, "__file__", None), getattr(m, "__path__", None)
        elif i and path is None:
            return None
        else:
            spec = importlib.machinery.PathFinder.find_spec(sub, path)
            if spec is None:
                # an alias such as os.path has a parent that is not a package
                m = sys.modules.get(name)
                return m and (getattr(m, "__file__", None), hasattr(m, "__path__"))
            found = spec.origin if spec.has_location else None
            path = spec.submodule_search_locations
    return found, path is not None


def _imports(source, name, package):
    """Names of the modules that a source file may import, wherever the statement stands."""
    parent = (name if package else name.rpartition(".")[0]).split(".")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = parent[:len(parent) - node.level + 1] if node.level else []
            base = ".".join(base + ([node.module] if node.module else []))
            if not base or _standard(base):
                continue
            where = _locate(base)
            subs = [f"{base}.{a.name}" for a in node.names
                    if where and where[1] and _locate(f"{base}.{a.name}")]
            yield from subs
            if len(subs) < len(node.names):
                yield base


def _version(top):
    v = getattr(sys.modules.get(top), "__version__", None)
    if isinstance(v, str):
        return v
    try:
        return importlib.metadata.version(top)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None


def _installed(name, path):
    """True for a module of an installed package, for which the version is enough."""
    return bool(path and {"site-packages", "dist-packages"} & set(Path(path).parts)
                and _version(_top(name)))


def _read_code(path):
    """Content of a file that this process has loaded, or will load."""
    try:
        with open(path, "rb") as f:
            if os.fstat(f.fileno()).st_mtime > _STARTED:
                raise Uncacheable(f"{path} changed after this process started")
            return f.read()
    except OSError as e:
        raise Uncacheable(f"the source of {path} cannot be read: {e.strerror}") from None


def _modules_digest(names, own):
    """(hash of the source of these modules and all they import, {name: what was loaded}).

    The packages in `own` are always read, others only if they are not installed ones.
    """
    packages, seen, files, todo = {"numpy", "scipy"}, {}, {}, list(names)
    while todo:
        name = todo.pop()
        if name in seen or _standard(name) or _top(name) in packages:
            continue
        seen[name] = _loaded(name)
        where = _locate(name)
        if where is None:
            if name in names:
                raise Uncacheable(f"there is no source for the module {name}")
            continue                                    # an optional import, not installed
        path, package = where
        if _top(name) not in own and _installed(name, path):
            packages.add(_top(name))
            continue
        if path is None:
            if package:
                continue                                # a namespace package has no code
            raise Uncacheable(f"the module {name} has no source file")
        files[name] = source = _read_code(path)
        if path.endswith((".py", ".pyw")):
            try:
                todo += _imports(source, name, package)
            except (SyntaxError, ValueError):
                raise Uncacheable(f"{path} cannot be parsed") from None
        if package:
            for lib in sorted(Path(path).parent.iterdir()):
                if lib.suffix.lower() in (".dll", ".so", ".dylib", ".pyd"):
                    files[f"{name}/{lib.name}"] = _read_code(lib)
    # Without its DLL, specnu.native falls back to numpy, which rounds differently
    native = os.environ.get("SPECNU_NATIVE") if "specnu.native" in seen else None
    return digest([files, {p: _version(p) for p in packages}, native]), seen


def _functions(cls):
    for v in list(vars(cls).values()):
        for f in (v.fget, v.fset, v.fdel) if isinstance(v, property) else (v,):
            f = getattr(f, "__func__", f)
            if isinstance(f, types.FunctionType):
                yield inspect.unwrap(f)


def _origin(f, what):
    """Module name of a function. Uncacheable if its code is not from the file of that module,
    as in a notebook."""
    name = f.__module__
    if name is None or not _standard(name):
        path = getattr(sys.modules.get(name), "__file__", None)
        if path is None or (path.endswith((".py", ".pyw")) and os.path.normcase(os.path.abspath(
                f.__code__.co_filename)) != os.path.normcase(os.path.abspath(path))):
            raise Uncacheable(f"{what} has no source file")
    return name


def _slots(obj):
    for k in type(obj).__mro__:
        slots = k.__dict__.get("__slots__", ())
        for s in (slots,) if isinstance(slots, str) else slots:
            if s.startswith("__") and not s.endswith("__"):
                s = f"_{k.__name__.lstrip('_')}{s}"
            if s not in ("__dict__", "__weakref__") and hasattr(obj, s):
                yield s, getattr(obj, s)


def fingerprint(*code) -> str:
    """Hash of everything that decides what `code` computes; see the module docstring.

    `code` may contain modules, functions, classes and instances, such as a model. Raises
    Uncacheable if the source cannot be found or may not be what is running.
    """
    names, own, states = set(), {"specnu"}, []
    for c in code:
        if isinstance(c, types.ModuleType):
            names.add(c.__name__)
            own.add(_top(c.__name__))
            continue
        if isinstance(c, (types.FunctionType, types.MethodType)):
            f = getattr(c, "__func__", c)
            for f in f, inspect.unwrap(f):
                names.add(_origin(f, f.__qualname__))
                own.add(_top(f.__module__))
                states.append([f.__qualname__, f.__code__.co_firstlineno])  # for lambdas
            if c is f or not isinstance(c, types.MethodType):
                continue
            c = c.__self__                              # what a bound method works on
        cls = c if isinstance(c, type) else type(c)
        if _standard(cls.__module__):
            raise Uncacheable(f"a {cls.__name__} does not identify any code")
        own.add(_top(cls.__module__))
        states.append(f"{cls.__module__}.{cls.__qualname__}")
        for k in cls.__mro__:
            if _standard(k.__module__):
                continue
            names.add(k.__module__)
            path = getattr(sys.modules.get(k.__module__), "__file__", None)
            if _top(k.__module__) not in own and _installed(k.__module__, path):
                continue
            generated = dataclasses.is_dataclass(k) or issubclass(k, tuple)
            for f in _functions(k):
                if not (generated and f.__code__.co_filename.startswith("<")):
                    names.add(_origin(f, f"the class {k.__qualname__}"))
        if cls is not c:
            states.append(dict(getattr(c, "__dict__", {})) | dict(_slots(c)))
    at = frozenset(names), frozenset(own)
    with _code_lock:
        known = _code_memo.get(at)
        if known is None or not all(
                _same_loaded(n, was) for n, was in known[1].items()):
            known = _code_memo[at] = _modules_digest(names, own)
    return digest([FORMAT, known[0], platform.machine(), sys.version_info[:2], states])


# ---- entries -------------------------------------------------------------------------------

def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    raise Uncacheable(f"a {type(x).__name__} cannot be stored")


class _Entry:
    """Arrays in one immutable block of memory, described by a JSON header."""
    __slots__ = ("header", "data")

    def __init__(self, header, data):
        self.header, self.data = header, data

    @property
    def size(self):
        return len(self.header) + len(self.data)

    @classmethod
    def pack(cls, arrays, meta):
        table, parts, total = [], [], 0
        if len(arrays) > ARRAYS_MAX:
            raise Uncacheable("the result has too many arrays")
        for name, a in arrays.items():
            if type(a) not in (np.ndarray, np.memmap) or a.dtype.str not in _DTYPES:
                what = a.dtype if type(a) is np.ndarray else type(a).__name__
                raise Uncacheable(f"{name} cannot be stored: {what}")
            # The memory order is kept as well: it decides how later sums are rounded
            order = "F" if a.flags.f_contiguous and not a.flags.c_contiguous else "C"
            table.append([name, a.dtype.str, a.shape, order])
            if order == "F":
                a = a.T
            elif not a.flags.c_contiguous:
                a = np.ascontiguousarray(a)
            pad = -a.nbytes % _ALIGN
            total += a.nbytes + pad
            if total > ENTRY_MAX:
                raise Uncacheable("the result is too large")
            parts += [a if a.size else b"", bytes(pad)]
        header = json.dumps([table, meta], separators=(",", ":"), default=_plain).encode()
        if len(header) > HEADER_MAX:
            raise Uncacheable("the description of the result is too large")
        return cls(header, b"".join(parts))

    def unpack(self):
        """(arrays, meta). Raises ValueError if anything does not fit together."""
        try:
            table, meta = json.loads(self.header)
            if not isinstance(table, list) or len(table) > ARRAYS_MAX:
                raise ValueError("bad table")
            arrays, at = {}, 0
            for name, dtype, shape, order in table:
                dtype = _DTYPES[dtype]
                if not (isinstance(name, str) and isinstance(shape, list) and len(shape) <= 32
                        and all(type(n) is int and 0 <= n <= ENTRY_MAX for n in shape)
                        and order in ("C", "F")):
                    raise ValueError("bad array")
                count = math.prod(shape)
                end = at + count * dtype.itemsize
                if end > len(self.data):
                    raise ValueError("an array is longer than the data")
                a = np.frombuffer(self.data, dtype, count, at) if count else np.empty(0, dtype)
                if dtype.kind == "b" and count and a.view(np.uint8).max() > 1:
                    raise ValueError("bad truth value")
                a = a.reshape(shape, order=order)
                a.flags.writeable = False
                arrays[name] = a
                at = end + -end % _ALIGN
            if at != len(self.data):
                raise ValueError("unexpected length")
            return arrays, meta
        except (TypeError, KeyError, RecursionError) as e:
            raise ValueError(f"bad entry: {e!r}") from None

    def checksum(self, key, kind):
        """CRC-32: meant to find damage, not forgery, and several times faster than SHA-256."""
        c = zlib.crc32(kind.encode("utf-8", "replace"), zlib.crc32(key.encode()))
        return zlib.crc32(self.data, zlib.crc32(self.header, c))


# ---- database ------------------------------------------------------------------------------

class _Refused(Exception):
    """The file is not ours to change."""


class _Damaged(Exception):
    pass


class _NoSpace(Exception):
    pass


_TABLES = (
    "CREATE TABLE entry (id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,"
    " size INTEGER NOT NULL, crc INTEGER NOT NULL, seconds REAL, created REAL NOT NULL,"
    " used REAL NOT NULL, header BLOB NOT NULL)",
    "CREATE TABLE data (id INTEGER PRIMARY KEY, data BLOB NOT NULL)",
    "CREATE INDEX entry_used ON entry (used)",
    "CREATE INDEX entry_kind ON entry (kind, size)",
    f"PRAGMA application_id={APP_ID}",
    f"PRAGMA user_version={SCHEMA}")
_CHECK = ("SELECT id, key, kind, size, crc, seconds, created, used, header, data"
          " FROM entry JOIN data USING (id) LIMIT 0")


class _Store:
    """The SQLite file. One connection reads and another writes. No method raises an error of
    the file, except read() for a damaged entry.

    The arrays are in a table of their own, so that updating the time of use stays cheap.
    """
    _errors = (sqlite3.Error, OSError, MemoryError, _Refused, _Damaged, _NoSpace)

    def __init__(self, path, limit, report):
        self.path, self.limit, self._report = path, limit, report
        self._reader = self._writer = None
        self.write_lock, self._read_lock = threading.RLock(), threading.RLock()
        self._retry = {"read": 0.0, "write": 0.0}       # monotonic time of the next attempt
        self.damaged = False

    def ready(self, role):
        return time.monotonic() >= self._retry[role]

    def retry_now(self):
        for role, at in self._retry.items():
            if at != math.inf:
                self._retry[role] = 0.0

    def _failed(self, e, role):
        code = (getattr(e, "sqlite_errorcode", None) or 0) & 0xff
        roles, pause = (role,), 30.0
        if isinstance(e, _Refused):
            roles, pause, text = ("read", "write"), math.inf, str(e)
        elif isinstance(e, _NoSpace) or code == sqlite3.SQLITE_FULL:
            text, pause = "the disk is full, so nothing is written", 60.0
        elif isinstance(e, _Damaged) or code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
                                                 sqlite3.SQLITE_ERROR):
            text, pause, self.damaged = f"the cache file was damaged ({e})", 0.0, True
        elif code in _BUSY:
            text, pause = "the cache file is locked by another program", 2.0
        else:
            text = f"the cache file cannot be used: {e}"
        for r in roles:
            self._retry[r] = time.monotonic() + pause
        self._report(text)
        if code not in _BUSY:
            self._close(role)

    def _close(self, role):
        name = "_reader" if role == "read" else "_writer"
        db = getattr(self, name)
        setattr(self, name, None)
        if db is not None:
            with contextlib.suppress(sqlite3.Error):
                db.close()

    def _connect(self, wait):
        db = sqlite3.connect(self.path, timeout=wait, isolation_level=None,
                             check_same_thread=False)
        try:
            for p in ("trusted_schema=OFF", "cell_size_check=ON", "synchronous=NORMAL",
                      "journal_size_limit=4194304"):
                db.execute("PRAGMA " + p).fetchall()
        except BaseException:
            db.close()
            raise
        return db

    def _is_ready(self, db):
        """True if the file is a cache of this version, False if it is empty."""
        app, version = (db.execute("PRAGMA " + p).fetchone()[0]
                        for p in ("application_id", "user_version"))
        if app == version == 0 and not db.execute("SELECT count(*) FROM sqlite_master"
                                                  ).fetchone()[0]:
            return False
        if app != APP_ID:
            raise _Refused(f"{self.path} is not a specnu cache")
        if version > SCHEMA:
            raise _Refused(f"{self.path} was written by a newer version of specnu")
        if version < SCHEMA:
            raise _Damaged("old version")
        db.execute(_CHECK).fetchall()
        return True

    def _open_reader(self):
        if self._reader is None and self.path.exists():
            db = self._connect(READ_WAIT)
            try:
                if self._is_ready(db):
                    db.execute("PRAGMA query_only=ON")
                    self._reader, db = db, None
            finally:
                if db is not None:
                    db.close()
        return self._reader

    def _open_writer(self):
        if self._writer is not None:
            return self._writer
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        db, end = self._connect(WRITE_WAIT), time.monotonic() + WRITE_WAIT
        try:
            while True:
                try:
                    if self._is_ready(db):
                        break
                    if time.monotonic() > end:
                        raise _Damaged("the tables cannot be created")
                    for p in ("page_size=16384", "auto_vacuum=INCREMENTAL", "journal_mode=WAL"):
                        db.execute("PRAGMA " + p).fetchall()
                    with self._transaction(db):
                        if not db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]:
                            for sql in _TABLES:
                                db.execute(sql)
                except sqlite3.OperationalError as e:
                    # Two processes create the file at once, and SQLite does not always wait
                    if (getattr(e, "sqlite_errorcode", 0) & 0xff) not in _BUSY \
                            or time.monotonic() > end:
                        raise
                    time.sleep(0.02)
            with self._transaction(db):                 # the limit may be lower than last time
                evicted = self._room(db, 0)
            if evicted:
                self._shrink(db)
            self._writer, db = db, None
        finally:
            if db is not None:
                db.close()
        return self._writer

    @staticmethod
    @contextlib.contextmanager
    def _transaction(db):
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    db.execute("ROLLBACK")
            raise

    def writing(self, work, default=None):
        """work(writer connection). A damaged file is replaced first, or after the failure."""
        with self.write_lock:
            for _ in range(2):
                if not self.ready("write"):
                    break
                try:
                    if self.damaged:
                        self._recreate()
                    return work(self._open_writer())
                except self._errors as e:
                    self._failed(e, "write")
                    if not self.damaged:
                        break
            if self.damaged and self.ready("write"):    # replacing it did not help
                self._retry["write"] = time.monotonic() + 30.0
            return default

    def _recreate(self):
        """Delete the damaged file, unless another process has already replaced it."""
        with self._read_lock:
            self._close("read")
            self._close("write")
            guard = Path(f"{self.path}.lock")
            with contextlib.suppress(OSError):
                if time.time() - guard.stat().st_mtime > 60:
                    guard.unlink()                      # left by a process that was killed
            os.close(os.open(guard, os.O_CREAT | os.O_EXCL))    # exists: OSError, try later
            try:
                if not self._healthy():
                    for end in ("-wal", "-shm", ""):    # OSError if another process uses it
                        Path(f"{self.path}{end}").unlink(missing_ok=True)
                self.damaged = False
            finally:
                guard.unlink(missing_ok=True)

    def _healthy(self):
        try:
            db = self._connect(READ_WAIT)
        except sqlite3.Error:
            return False
        try:
            # This reads the whole file, which takes seconds at most and only after damage.
            # Nobody waits for it: while `damaged` is set, reads are misses.
            return self._is_ready(db) and db.execute("PRAGMA quick_check(1)"
                                                     ).fetchone()[0] == "ok"
        except (sqlite3.Error, _Damaged):
            return False
        finally:
            db.close()

    # ---- entries

    def read(self, key):
        """(kind, entry) or None. Raises ValueError if the entry is damaged."""
        if self.damaged or not self.ready("read"):
            return None
        with self._read_lock:
            try:
                db = self._open_reader()
                if db is None:
                    return None
                # fetchall ends the read transaction; an open one would keep the log growing
                rows = db.execute(
                    "SELECT kind, crc, header, data FROM entry JOIN data USING (id) WHERE key=?"
                    " AND length(header)<=? AND length(data)<=?",
                    (key, HEADER_MAX, ENTRY_MAX)).fetchall()
            except self._errors as e:
                self._failed(e, "read")
                return None
        if not rows:
            return None
        kind, crc, header, data = rows[0]
        if not (isinstance(kind, str) and isinstance(header, bytes) and isinstance(data, bytes)):
            raise ValueError("wrong types")
        entry = _Entry(header, data)
        if entry.checksum(key, kind) != crc:
            raise ValueError("wrong checksum")
        return kind, entry

    def write(self, key, kind, entry, seconds, touched):
        """Store `entry`, or delete the key if it is None. True if done."""
        def work(db):
            if entry is not None and shutil.disk_usage(self.path.parent).free \
                    < RESERVE + 2 * entry.size:
                raise _NoSpace
            now = time.time()
            with self._transaction(db):
                self._touch(db, touched)
                self._delete(db, db.execute("SELECT id FROM entry WHERE key=?", (key,)))
                if entry is not None:
                    self._room(db, entry.size)
                    at = db.execute(
                        "INSERT INTO entry (key, kind, size, crc, seconds, created, used, header)"
                        " VALUES (?,?,?,?,?,?,?,?)",
                        (key, kind, entry.size, crc, seconds, now, now, entry.header)).lastrowid
                    db.execute("INSERT OR REPLACE INTO data VALUES (?,?)", (at, entry.data))
            if self._pages(db)[0] > self.limit:
                self._shrink(db)
            return True
        crc = entry.checksum(key, kind) if entry is not None else 0
        return self.writing(work, False)

    def touch(self, touched):
        def work(db):
            with self._transaction(db):
                self._touch(db, touched)
        if touched and self.path.exists():
            self.writing(work)

    @staticmethod
    def _touch(db, touched):
        db.executemany("UPDATE entry SET used=max(used,?) WHERE key=?",
                       [(t, k) for k, t in touched.items()])

    @staticmethod
    def _delete(db, rows):
        ids = [r[:1] for r in rows.fetchall()]
        db.executemany("DELETE FROM data WHERE id=?", ids)
        db.executemany("DELETE FROM entry WHERE id=?", ids)
        return len(ids)

    @staticmethod
    def _pages(db):
        """Bytes of the file and bytes in use."""
        n, free, size = (db.execute("PRAGMA " + p).fetchone()[0]
                         for p in ("page_count", "freelist_count", "page_size"))
        return n * size, (n - free) * size

    def _room(self, db, size, limit=None):
        """Evict the least recently used entries until `size` more bytes fit; return how many.

        It then goes on to 90 % of the limit, so that not every write has to evict.
        """
        limit = self.limit if limit is None else limit
        excess = self._pages(db)[1] + size - limit
        if excess <= 0:
            return 0
        excess += limit // 10
        out = []
        for at, n in db.execute("SELECT id, size FROM entry ORDER BY used, id"):
            if excess <= 0:
                break
            out.append((at,))
            excess -= n
        db.executemany("DELETE FROM data WHERE id=?", out)
        db.executemany("DELETE FROM entry WHERE id=?", out)
        return len(out)

    def _shrink(self, db):
        """Give free pages back to the disk, in steps so that others can write in between."""
        free = db.execute("PRAGMA freelist_count").fetchone()[0]
        while free > 0:
            db.execute("PRAGMA incremental_vacuum(2000)").fetchall()
            left = db.execute("PRAGMA freelist_count").fetchone()[0]
            if left >= free:
                break
            free = left
        self._checkpoint(db)

    @staticmethod
    def _checkpoint(db):
        """Empty the write-ahead log, unless readers are active; then it is done next time."""
        db.execute("PRAGMA busy_timeout=200").fetchall()
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except sqlite3.OperationalError as e:
            if (getattr(e, "sqlite_errorcode", 0) & 0xff) not in _BUSY:
                raise
        finally:
            db.execute(f"PRAGMA busy_timeout={int(WRITE_WAIT * 1000)}").fetchall()

    def tidy(self):
        """Called when there is nothing left to write."""
        with self.write_lock:
            if self._writer is not None:
                self.writing(self._checkpoint)

    def prune(self, limit, before, everything, touched):
        def work(db):
            with self._transaction(db):
                self._touch(db, touched)
                n = self._delete(db, db.execute("SELECT id FROM entry WHERE ? OR used<?",
                                                (everything, before)))
                if everything:
                    db.execute("DELETE FROM data")
                else:
                    n += self._room(db, 0, limit)
            self._shrink(db)
            return n
        self.retry_now()
        return self.writing(work, 0) if self.path.exists() else 0

    def totals(self):
        """{kind: (entries, bytes)}, or None if the file cannot be read now."""
        if self.damaged or not self.ready("read"):
            return None
        with self._read_lock:
            try:
                db = self._open_reader()
                return {} if db is None else {k: (n, b) for k, n, b in db.execute(
                    "SELECT kind, count(*), sum(size) FROM entry GROUP BY kind").fetchall()}
            except self._errors as e:
                self._failed(e, "read")
                return None

    def file_bytes(self):
        n = 0
        for end in ("", "-wal"):
            with contextlib.suppress(OSError):
                n += os.stat(f"{self.path}{end}").st_size
        return n

    def close(self):
        # After a time-out in close() the writer thread may still be busy; leave it to the exit
        if self.write_lock.acquire(timeout=0.5):
            try:
                self._close("write")
            finally:
                self.write_lock.release()
        if self._read_lock.acquire(timeout=0.5):
            try:
                self._close("read")
            finally:
                self._read_lock.release()


# ---- the cache -----------------------------------------------------------------------------

class _Flight:
    """A calculation in progress that other threads may wait for."""
    __slots__ = ("done", "entry", "useless")

    def __init__(self):
        self.done, self.entry, self.useless = threading.Event(), None, False


class _Pending:
    """Something for the writer thread; an `entry` of None means delete."""
    __slots__ = ("kind", "entry", "seconds", "group", "due")

    def __init__(self, kind, entry, seconds, group, due):
        self.kind, self.entry, self.seconds = kind, entry, seconds
        self.group, self.due = group, due


def default_folder() -> Path:
    """SPECNU_CACHE_DIR, or the cache folder of the user."""
    env = os.environ
    if env.get("SPECNU_CACHE_DIR", "").strip():
        return Path(env["SPECNU_CACHE_DIR"].strip()).expanduser().absolute()
    home = Path.home()
    if sys.platform == "win32":
        base = Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = home / "Library" / "Caches"
    else:
        base = Path(env.get("XDG_CACHE_HOME") or home / ".cache")
        if not base.is_absolute():                      # to be ignored, says the XDG standard
            base = home / ".cache"
    return base / "specnu"


class Cache:
    """Named arrays and a small JSON document per key; thread-safe, and shared by processes.

    `folder` holds the file (default: see default_folder), `limit` is its largest size and
    `memory` that of the part kept in memory, in bytes. `slow` is the time in seconds from which
    a result is worth writing. `enabled` overrides SPECNU_CACHE. Use as a context manager or
    call close(); otherwise pending writes are finished when Python exits.
    """

    def __init__(self, folder=None, *, limit: int = LIMIT, memory: int = MEMORY,
                 slow: float = SLOW, enabled: bool | None = None):
        if enabled is None:
            enabled = os.environ.get("SPECNU_CACHE", "").strip().lower() not in (
                "0", "off", "false", "no")
        self.enabled, self.path = bool(enabled), None
        self.limit, self.memory, self.slow = int(limit), int(memory), float(slow)
        self._problem = None if enabled else "turned off"
        self._uncached: dict[str, str] = {}             # kind -> reason
        self._count = dict.fromkeys(("memory_hits", "disk_hits", "misses", "written",
                                     "dropped"), 0)
        self._kinds: dict[str, list] = {}               # kind -> [hits, misses]
        self._held: OrderedDict = OrderedDict()         # key -> (kind, entry), oldest first
        self._held_bytes = 0
        self._pending: OrderedDict = OrderedDict()      # key -> _Pending, until it is written
        self._touched: dict[str, float] = {}            # times of use not yet in the file
        self._flights: dict[str, _Flight] = {}
        self._flushing, self._closed, self._store = 0, False, None
        self._reset_threads()
        if enabled:
            try:
                self.path = (default_folder() if folder is None
                             else Path(folder).expanduser().absolute()) / FILE
                self._store = _Store(self.path, self.limit, self._report)
            except (RuntimeError, OSError) as e:        # there is no home folder
                self._problem = f"there is no cache folder: {e}"
        _all.add(self)

    def _reset_threads(self):
        self._lock = threading.Lock()                   # held for moments only, never for I/O
        self._wake = threading.Condition(self._lock)
        self._thread = self._busy = None
        self._local = threading.local()

    def _report(self, text):
        self._problem = text

    def key(self, kind: str, inputs, code=()) -> str | None:
        """Key of a calculation, or None (which get and put accept) if it cannot be cached."""
        if not self.enabled or self._closed:
            return None
        try:
            return digest([kind, fingerprint(*code), inputs])
        except Exception as e:                          # inputs and attributes can be anything
            self._uncached[kind] = str(e) or repr(e)
            return None

    # ---- reading

    def _find(self, key):
        """(kind, entry) in memory, or None. Call with the lock held."""
        if key in self._held:
            self._held.move_to_end(key)
            return self._held[key]
        p = self._pending.get(key)
        return (p.kind, p.entry) if p is not None and p.entry is not None else None

    def _fetch(self, key):
        """(kind, entry) in the file, or None. Call without the lock."""
        if self._store is None:
            return None
        with self._lock:
            if key in self._pending:
                return None                             # about to be deleted
        try:
            item = self._store.read(key)
        except ValueError as e:
            self._discard(key, e)
            return None
        with self._lock:
            if item is not None:
                self._hold(key, *item)
            elif self._store.damaged and self._store.ready("write"):
                self._start()                           # the writer thread replaces the file
        return item

    def _discard(self, key, why):
        """Forget an unusable entry."""
        self._report(f"a damaged entry was removed ({why})")
        with self._lock:
            self._release(key)
            if self._store is not None and not self._closed:
                self._pending[key] = _Pending("", None, None, None, 0.0)
                self._start()

    def _hold(self, key, kind, entry):
        self._release(key)
        if entry.size <= self.memory and not self._closed:
            self._held[key] = kind, entry
            self._held_bytes += entry.size
            while self._held_bytes > self.memory:
                self._release(next(iter(self._held)))

    def _release(self, key):
        old = self._held.pop(key, None)
        if old is not None:
            self._held_bytes -= old[1].size

    def _score(self, key, kind, what):
        with self._lock:
            self._count[what] += 1
            self._kinds.setdefault(kind, [0, 0])[what == "misses"] += 1
            if what != "misses" and len(self._touched) < 10_000:
                self._touched[key] = time.time()        # written together with something else

    def get(self, key: str | None, kind: str = ""):
        """(arrays, meta) or None. The arrays are read-only. `kind` only serves to count misses.
        """
        if key is None or not self.enabled or self._closed:
            return None
        for what in "memory_hits", "disk_hits":
            if what == "memory_hits":
                with self._lock:
                    item = self._find(key)
            else:
                item = self._fetch(key)
            if item is not None:
                try:
                    out = item[1].unpack()
                except ValueError as e:
                    self._discard(key, e)
                    continue
                self._score(key, item[0], what)
                return out
        self._score(key, kind, "misses")
        return None

    # ---- writing

    def put(self, key: str | None, arrays: dict, meta=None, *, kind: str = "",
            seconds: float | None = None, group=None) -> bool:
        """Store arrays by name, and `meta`, which must be JSON. Returns at once.

        A thread writes the file, and only if `seconds`, the time the calculation took, is at
        least `slow` or not given. `group` is for a value being dragged with a slider: of slow
        results in the same group that follow each other closely (within half a second or twice
        the time of the calculation), only the last is written.
        Returns False if the result cannot be stored at all.
        """
        if key is None or not self.enabled or self._closed:
            return False
        try:
            entry = _Entry.pack(arrays, meta)
        except (ValueError, TypeError, RecursionError, MemoryError) as e:
            self._uncached[kind] = str(e) or repr(e)
            return False
        self._keep(key, kind, entry, seconds, group)
        return True

    def _keep(self, key, kind, entry, seconds, group):
        with self._lock:
            if self._closed:
                return
            self._hold(key, kind, entry)
            if self._store is None or not self._store.ready("write") \
                    or (seconds is not None and seconds < self.slow):
                return
            if entry.size > self.limit // SHARE:
                self._count["dropped"] += 1
                self._uncached[kind] = (f"a result of {entry.size / 1e6:.0f} MB is too large for "
                                        "the size limit of the file")
                return
            now = time.monotonic()
            if group is not None:
                for k in [k for k, p in self._pending.items() if p.group == group
                          and p.due > now and p is not self._busy]:
                    del self._pending[k]
            self._pending.pop(key, None)
            waiting = sum(p.entry.size for p in self._pending.values() if p.entry is not None)
            if len(self._pending) >= QUEUE_MAX or (waiting and waiting + entry.size > QUEUE_BYTES):
                self._count["dropped"] += 1             # the disk cannot keep up
                return
            self._pending[key] = _Pending(kind, entry, seconds, group,
                                          0.0 if group is None else now + self._settle(seconds))
            self._start()

    @staticmethod
    def _settle(seconds):
        # The next result of a drag comes after another calculation, so wait for longer than that
        return min(max(SETTLE, 2 * (seconds or 0)), 10.0)

    def _start(self):
        """Wake the writer thread, or start it. Call with the lock held."""
        if self._thread is None:
            t = threading.Thread(target=self._write_loop, name="specnu-cache", daemon=True)
            try:
                t.start()
            except RuntimeError:                        # Python is exiting; flush() writes
                return
            self._thread = t
        self._wake.notify_all()

    def _write(self, key, item):
        """Write one item. `_busy` is set to it already."""
        with self._lock:
            touched, self._touched = self._touched, {}
        done = False
        try:
            done = self._store.write(key, item.kind, item.entry, item.seconds, touched)
        except Exception as e:                          # must not stop the thread
            self._report(f"writing failed: {e!r}")
        finally:
            with self._lock:
                self._busy = None
                if self._pending.get(key) is item:
                    del self._pending[key]
                if item.entry is not None:
                    self._count["written" if done else "dropped"] += 1
                self._wake.notify_all()

    def _write_loop(self):
        store, tidy = self._store, False
        while True:
            with self._lock:
                now, repair = time.monotonic(), False
                job = next(((k, p) for k, p in self._pending.items()
                            if self._flushing or p.due <= now), None)
                if job is not None:
                    self._busy = job[1]
                elif store.damaged and store.ready("write") and not self._closed:
                    repair = True
                elif self._pending:
                    self._wake.wait(max(min(p.due for p in self._pending.values()) - now, 0.001))
                    continue
                elif not tidy:
                    # An idle thread ends after a while, so that a forgotten Cache can be freed
                    if self._closed or not self._wake.wait_for(
                            lambda: self._pending or self._closed or store.damaged, 5.0):
                        self._thread = None
                        return
                    if store.damaged and not store.ready("write") and not self._pending:
                        self._thread = None             # in use elsewhere; tried again later
                        return
                    continue
            if job is not None:
                self._write(*job)
                tidy = True
            elif repair:
                store.writing(lambda db: None)
            else:
                store.tidy()
                tidy = False

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until the waiting results are in the file. False if it takes over `timeout` s."""
        if self._store is None:
            return True
        end = time.monotonic() + timeout
        with self._lock:
            self._flushing += 1
            try:
                if self._pending:
                    self._start()
                while self._pending:
                    if self._thread is not None and self._thread.is_alive():
                        if not self._wake.wait(max(end - time.monotonic(), 0)):
                            return not self._pending
                        continue
                    key, item = next(iter(self._pending.items()))
                    self._busy = item                   # Python is exiting, so write it here
                    self._lock.release()
                    try:
                        self._write(key, item)
                    finally:
                        self._lock.acquire()
                return True
            finally:
                self._flushing -= 1

    # ---- computing

    def call(self, kind: str, inputs, compute, encode=None, decode=None, *, code=(), group=None):
        """The stored result for `inputs`, or else that of compute(), which is then stored.

        `inputs` must hold everything that compute uses; see digest() for what is allowed.
        `encode(result)` gives (arrays, meta) and `decode(arrays, meta)` the result again;
        without them compute itself returns and call gives (arrays, meta). `code` lists models
        or modules that compute relies on and does not import; the modules of compute, encode
        and decode always count. `group` is explained at put().

        Threads asking for the same key wait for the first one. If its compute raises, the
        exception is raised there and the next thread tries. A result that cannot be encoded is
        returned as it is.
        """
        key = self.key(kind, inputs, [f for f in (compute, encode, decode) if f] + list(code))
        if key is None:
            return compute()

        def opened(item, what):
            """(result,), or None if the entry turns out to be unusable."""
            try:
                out = item[1].unpack()
                if decode:
                    out = decode(*out)
            except Exception as e:
                self._discard(key, e)
                return None
            self._score(key, kind, what)
            return (out,)

        while True:
            with self._lock:
                item = self._find(key)
                flight = self._flights.get(key)
                if item is None and flight is None:
                    mine = self._flights[key] = _Flight()
                    break
            if item is not None:
                out = opened(item, "memory_hits")
                if out:
                    return out[0]
                continue
            # A thread that is itself computing something must not wait: two such threads
            # could wait for each other. The time limit is for dependencies that are not seen.
            if getattr(self._local, "computing", 0) or not flight.done.wait(FLIGHT_WAIT) \
                    or flight.useless:
                return compute()
            if flight.entry is not None:
                out = opened((kind, flight.entry), "memory_hits")
                return out[0] if out else compute()

        self._local.computing = getattr(self._local, "computing", 0) + 1
        try:
            item = self._fetch(key)
            if item is not None:
                out = opened(item, "disk_hits")
                if out:
                    mine.entry = item[1]
                    return out[0]
            self._score(key, kind, "misses")
            start = time.perf_counter()
            result = compute()
            seconds = time.perf_counter() - start
            try:
                entry = _Entry.pack(*(encode(result) if encode else result))
                # Return the decoded one, so that the first call gives the same as later ones
                out = entry.unpack()
                if decode:
                    out = decode(*out)
            except Exception as e:
                mine.useless = True
                self._uncached[kind] = str(e) or repr(e)
                return result
            mine.entry = entry
            self._keep(key, kind, entry, seconds, group)
            return out
        finally:
            self._local.computing -= 1
            with self._lock:
                self._flights.pop(key, None)
            mine.done.set()

    # ---- management

    def stats(self) -> dict:
        """Counts since the start of this process, and what the file holds.

        `problem` is the latest trouble with the file (None: there was none) and `uncached` the
        latest reason per kind why a result could not be cached. `bytes` is the size of the
        entries and `file_bytes` that of the file. `entries` and `bytes` are None while the file
        cannot be read. `dropped` counts slow results that were not written.
        """
        totals = self._store.totals() if self._store and not self._closed else {}
        size = self._store.file_bytes() if self._store else 0
        with self._lock:
            kinds = {k: {"entries": 0, "bytes": 0, "hits": h, "misses": m}
                     for k, (h, m) in self._kinds.items()}
            for k, (n, b) in (totals or {}).items():
                kinds.setdefault(k, {"hits": 0, "misses": 0}).update(entries=n, bytes=b)
            known = totals is not None
            return {"enabled": self.enabled and not self._closed,
                    "path": str(self.path) if self.path else None, "problem": self._problem,
                    "entries": sum(t[0] for t in totals.values()) if known else None,
                    "bytes": sum(t[1] for t in totals.values()) if known else None,
                    "file_bytes": size, "limit": self.limit,
                    "hits": self._count["memory_hits"] + self._count["disk_hits"],
                    **self._count, "pending": len(self._pending),
                    "memory_entries": len(self._held), "memory_bytes": self._held_bytes,
                    "by_kind": kinds, "uncached": dict(self._uncached)}

    def clear(self) -> int:
        """Delete everything, in memory and in the file; return the number of stored entries."""
        with self._lock:
            self._held.clear()
            self._held_bytes = 0
            self._touched.clear()
            for k in [k for k, p in self._pending.items() if p is not self._busy]:
                del self._pending[k]
        if self._store is None or self._closed:
            return 0
        self.flush()                                    # what is being written just now
        return self._store.prune(0, 0.0, True, {})

    def prune(self, limit: int | None = None, *, older_than: float | None = None) -> int:
        """Delete entries not used for `older_than` seconds, and then the least recently used
        until the file has at most `limit` bytes. Returns how many, and shrinks the file."""
        if self._store is None or self._closed:
            return 0
        self.flush()
        with self._lock:
            touched, self._touched = self._touched, {}
        before = -math.inf if older_than is None else time.time() - older_than
        return self._store.prune(self.limit if limit is None else limit, before, False, touched)

    def close(self, timeout: float = 10.0) -> None:
        """Finish pending writes and close the file. A closed cache still computes."""
        if self._closed:
            return
        self.flush(timeout)
        with self._lock:
            self._closed = True
            self._held.clear()
            self._held_bytes = 0
            self._pending.clear()
            touched, self._touched = self._touched, {}
            thread = self._thread
            self._wake.notify_all()
        if thread is not None:
            thread.join(min(timeout, WRITE_WAIT))
        if self._store is not None:
            if thread is None or not thread.is_alive():
                self._store.touch(touched)
            self._store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_all: weakref.WeakSet = weakref.WeakSet()
_default: Cache | None = None
_default_lock = threading.Lock()
_orphans: list = []


def default() -> Cache:
    """The cache shared by this process, set up from the environment at the first call."""
    global _default
    with _default_lock:
        if _default is None or _default._closed:
            _default = Cache()
        return _default


@atexit.register
def _close_all():
    for c in list(_all):
        with contextlib.suppress(Exception):
            c.close()


def _after_fork():
    """SQLite connections, locks and threads must not be used by a forked child."""
    global _default_lock, _code_lock
    _default_lock, _code_lock = threading.Lock(), threading.Lock()
    for c in list(_all):
        c._reset_threads()
        c._flights, c._pending, c._flushing = {}, OrderedDict(), 0
        if c._store is not None:
            _orphans.append(c._store)                   # closing would drop the parent's locks
            c._store = _Store(c.path, c.limit, c._report)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


# ---- results of specnu ----------------------------------------------------------------------

def _fields(obj, cls):
    """Fields of a dataclass. Subclasses are refused, as something would get lost."""
    if type(obj) is not cls:
        raise Uncacheable(f"expected {cls.__name__}, not {type(obj).__name__}")
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def encode_simulation(result):
    """Arrays and JSON of a specnu.session.Result."""
    from .session import Result
    r = _fields(result, Result)
    if set(r) != {"lower", "upper", "lines", "warnings"}:
        raise Uncacheable("Result has fields that the cache does not know")
    arrays = {f"lines.{k}": v for k, v in _fields(r["lines"], LineList).items()}
    shared, blocks = r["upper"] is r["lower"], {}
    for name in ("lower",) if shared else ("lower", "upper"):
        f = _fields(r[name], Levels)
        vectors = f.pop("vectors")
        if f["rotation"] is None:           # optional: only M-resolved levels have it
            del f["rotation"]
        blocks[name] = len(vectors)
        arrays |= {f"{name}.{k}": v for k, v in f.items()}
        arrays |= {f"{name}.vectors.{i}": v for i, v in enumerate(vectors)}
    return arrays, {"blocks": blocks, "warnings": list(r["warnings"])}


def decode_simulation(arrays, meta):
    """The specnu.session.Result; upper is lower if it was so when it was stored."""
    from .session import Result
    states = {}
    for name, n in meta["blocks"].items():
        if type(n) is not int or not 0 <= n <= len(arrays):
            raise ValueError("bad number of blocks")
        s = Levels(vectors=tuple([arrays[f"{name}.vectors.{i}"] for i in range(n)]),
                   **{f.name: arrays[f"{name}.{f.name}"] for f in dataclasses.fields(Levels)
                      if f.name != "vectors" and f"{name}.{f.name}" in arrays})
        o, size = s.offset, len(s.energy)
        if not (o.shape == (n + 1,) and o.dtype.kind == "i" and o[0] == 0 and o[-1] == size
                and len(s.J) == len(s.qn) == size
                and (s.rotation is None or s.rotation.shape == (size,))
                and all(v.ndim == 2 and v.shape[1] == d
                        for v, d in zip(s.vectors, np.diff(o).tolist()))):
            raise ValueError(f"the {name} levels do not fit together")
        states[name] = s
    lower = states["lower"]
    upper = states.get("upper", lower)
    lines = LineList(**{f.name: arrays[f"lines.{f.name}"] for f in dataclasses.fields(LineList)})
    if lines.freq.ndim != 1 or lines.intensity.shape != lines.freq.shape:
        raise ValueError("the columns of the line list do not fit together")
    for at, levels in (lines.lower, lower), (lines.upper, upper):
        if at.shape != lines.freq.shape or at.dtype.kind != "i" or (
                len(at) and not 0 <= at.min() <= at.max() < len(levels)):
            raise ValueError("a line refers to a level that does not exist")
    if not all(isinstance(w, str) for w in meta["warnings"]):
        raise ValueError("bad warnings")
    return Result(lower, upper, lines, list(meta["warnings"]))


def encode_eigenpairs(result):
    """Arrays and JSON of a specnu.sparse.EigResult. Cancelled runs are not cached."""
    from .sparse import EigResult
    f = _fields(result, EigResult)
    if f["cancelled"]:
        raise Uncacheable("the calculation was cancelled")
    arrays = {k: v for k, v in f.items() if isinstance(v, np.ndarray)}
    return arrays, {k: v for k, v in f.items() if k not in arrays}


def decode_eigenpairs(arrays, meta):
    """The specnu.sparse.EigResult."""
    from .sparse import EigResult
    r = EigResult(**arrays, **meta)
    if not (r.values.ndim == 1 and r.vectors.ndim == 2 and r.vectors.shape[1] == len(r.values)
            and r.residuals.shape == r.converged.shape == r.values.shape):
        raise ValueError("the eigenpairs do not fit together")
    return r
