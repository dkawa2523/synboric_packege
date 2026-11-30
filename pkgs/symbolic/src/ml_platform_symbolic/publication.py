"""Private staging and verified file reuse for a single result publication."""
import ctypes
import errno
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

from .data import digest


_active = ContextVar("result_publication", default=None)


def checkpoint(path, checksum=None):
    state = _active.get()
    if state is not None:
        return state.remember(path, checksum)
    return checksum


def cached(path):
    state = _active.get()
    return state.cached(path) if state is not None else None


def require_published(path):
    if (path.name == "result" and path.parent.name.endswith(".publication")
            and (path.parent / "journal.sqlite").is_file() and (path.parent / "lock").is_file()):
        raise ValueError("Result publication is still in its private workspace")


def publish_new(staged, destination, *, on_reserve=None):
    """Retry transient host sharing failures without regenerating any file."""
    for attempt in range(5):
        try:
            return _rename_new(staged, destination, on_reserve)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * 2 ** attempt)


def _rename_new(staged, destination, on_reserve):
    if os.name == "nt":
        os.rename(staged, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux"):
        result = libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(destination), 1)
    elif sys.platform == "darwin":
        result = libc.renamex_np(os.fsencode(staged), os.fsencode(destination), 4)
    else:
        raise OSError("Exclusive publication rename is unavailable on this platform")
    if result:
        error = ctypes.get_errno()
        if error not in {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP}:
            raise OSError(error, os.strerror(error), str(destination))
        # Some Docker host shares support POSIX directory rename but reject
        # renameat2 flags. Reserve the empty entry exclusively before replacing
        # it. Readers see an index only after the complete directory is moved.
        destination.mkdir()
        reserved = destination.stat()
        try:
            if on_reserve is not None:
                on_reserve(reserved.st_dev, reserved.st_ino)
            os.rename(staged, destination)
        except BaseException:
            if destination.exists() and os.path.samestat(reserved, destination.lstat()):
                destination.rmdir()
            raise


def _fingerprint(view, options):
    from importlib.metadata import version
    from ._version import runtime_identity
    from .diagnostic_rows import DiagnosticRows

    checksum = hashlib.sha256()
    # Chunk the largest arrays to bound temporary JSON bytes. Diagnostic rows
    # have explicit table owners that are themselves part of this fingerprint.
    def feed(value):
        if isinstance(value, DiagnosticRows):
            feed([value.binding, value.candidate_id, value.partition])
        elif isinstance(value, dict):
            checksum.update(b"{")
            for key, item in sorted(value.items()):
                feed(key)
                feed(item)
            checksum.update(b"}")
        elif isinstance(value, (list, tuple)) and any(isinstance(item, dict) and
                ("tables" in item or "diagnostic" in item) for item in value):
            checksum.update(b"[")
            for item in value:
                feed(item)
            checksum.update(b"]")
        elif isinstance(value, (list, tuple)) and len(value) > 512:
            checksum.update(b"[")
            for start in range(0, len(value), 512):
                feed(value[start:start + 512])
            checksum.update(b"]")
        else:
            try:
                encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            except TypeError:
                if not isinstance(value, (list, tuple)):
                    raise
                checksum.update(b"[")
                for item in value:
                    feed(item)
                checksum.update(b"]")
                return
            checksum.update(len(encoded).to_bytes(8, "big"))
            checksum.update(encoded)
    renderer = {}
    if options["figures"] or options["html"]:
        from .math_render import _noto_text_font
        if view.get("plots", {}).get("figures"):
            renderer = {"font": _noto_text_font()["identity"], "resvg": version("resvg-py")}
    feed([runtime_identity(), sys.version, renderer, options])
    feed(view)
    return checksum.hexdigest()


@contextmanager
def _locked(path):
    with path.open("r+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another publication owns this destination") from error
        yield


class Publication:
    def __init__(self, stage, db):
        self.stage = stage
        self.db = db
        self.files = {}
        self.created_at, = db.execute("SELECT created_at FROM request").fetchone()

    def restore(self, directory):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Publication staging directory differs from its owner")
        expected = dict(self.db.execute("SELECT name, sha FROM files"))
        self.expected = expected
        for path in directory.rglob("*"):
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Unexpected external path in publication workspace")
            if path.is_dir():
                continue
            if not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("Unexpected file in publication workspace")
            name = path.relative_to(directory).as_posix()
            sha = expected.get(name)
            if sha and digest(path) == sha:
                self.files[name] = sha
            elif directory == self.stage:
                path.unlink()
            else:
                raise ValueError("Completed publication differs from the interrupted request")
        return expected == self.files

    def cached(self, path):
        return self.files.get(path.relative_to(self.stage).as_posix())

    def remember(self, path, checksum=None):
        name = path.relative_to(self.stage).as_posix()
        checksum = checksum or digest(path)
        if name in self.expected and self.expected[name] != checksum:
            raise ValueError("Regenerated publication member differs from its verified dependency: " + name)
        self.db.execute("INSERT OR REPLACE INTO files VALUES (?,?)", (name, checksum))
        self.files[name] = checksum
        return checksum


@contextmanager
def publication(destination, view, options):
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    owner = destination.with_name("." + destination.name + ".publication")
    if destination.is_symlink() or destination.exists() and not owner.exists():
        raise ValueError("Output directory already exists; choose a new directory")
    fingerprint = _fingerprint(view, options)
    if not owner.exists():
        with tempfile.TemporaryDirectory(prefix=".publication-init-", dir=destination.parent) as temporary:
            seed = Path(temporary) / "owner"
            seed.mkdir()
            (seed / "lock").write_bytes(b"1")
            (seed / "result").mkdir()
            db = sqlite3.connect(seed / "journal.sqlite")
            try:
                db.execute("CREATE TABLE request (target, fingerprint, created_at, ready)")
                db.execute("CREATE TABLE files (name TEXT PRIMARY KEY, sha TEXT NOT NULL)")
                db.execute("CREATE TABLE reservation (device, inode)")
                db.execute("INSERT INTO request VALUES (?,?,?,0)", (destination.name, fingerprint, datetime.now(UTC).isoformat()))
                db.commit()
            finally:
                db.close()
            try:
                publish_new(seed, owner)
            except FileExistsError:
                pass
    if (owner.is_symlink() or not owner.is_dir() or any(path.is_symlink() for path in owner.iterdir())
            or not (owner / "lock").is_file() or not (owner / "journal.sqlite").is_file()):
        raise ValueError("Unrecognized publication workspace")
    with _locked(owner / "lock"):
        db = sqlite3.connect(owner / "journal.sqlite", isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            target, saved, ready = db.execute("SELECT target, fingerprint, ready FROM request").fetchone()
            if target != destination.name or saved != fingerprint:
                raise ValueError("Interrupted publication has different inputs or options; choose a new destination")
            state = Publication(owner / "result", db)
            if destination.exists() and state.stage.exists() and not destination.is_symlink():
                reservation = db.execute("SELECT device, inode FROM reservation").fetchone()
                info = destination.stat()
                if reservation == (str(info.st_dev), str(info.st_ino)) and not any(destination.iterdir()):
                    destination.rmdir()
            if destination.exists():
                if state.stage.exists() or not ready or not state.restore(destination):
                    raise ValueError("Output directory already exists; choose a new directory")
                yield None
            else:
                complete = state.restore(state.stage)
                if ready and complete:
                    yield None
                else:
                    db.execute("UPDATE request SET ready=0")
                    token = _active.set(state)
                    try:
                        yield state
                    finally:
                        _active.reset(token)
                    for path in state.stage.rglob("*"):
                        if path.is_file() and not state.cached(path):
                            state.remember(path)
                    if missing := state.expected.keys() - state.files.keys():
                        raise ValueError("Incomplete resumed publication: " + ", ".join(sorted(missing)))
                    db.execute("UPDATE request SET ready=1")
                def reserve(device, inode):
                    db.execute("DELETE FROM reservation")
                    db.execute("INSERT INTO reservation VALUES (?,?)", (str(device), str(inode)))
                publish_new(state.stage, destination, on_reserve=reserve)
        finally:
            db.close()
    # Once the result is committed, a contender can only acknowledge its bytes.
    # Remove only this publication's known private bookkeeping.
    for name in ("journal.sqlite", "lock"):
        (owner / name).unlink(missing_ok=True)
    try:
        owner.rmdir()
    except FileNotFoundError:
        pass
