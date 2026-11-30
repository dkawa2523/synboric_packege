"""Authenticated, seekable metadata for a frozen report. Scientific arrays live in evidence packs."""
import hashlib
import json
import re
import zlib
from bisect import bisect_right
from collections import OrderedDict
from contextlib import contextmanager

from .data import atomic_open, decode_json

PAGE_FILE = "metadata/report_index.bin"
PAGE_BYTES = 8192
FANOUT = 64


def key(group, *path):
    return json.dumps([group, *path], ensure_ascii=False, separators=(",", ":"))


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def write_pages(directory, entries, limit):
    """Write sorted leaf pages and their separators, children before parents."""
    total = hashlib.sha256()
    decoded_bytes = 0
    with atomic_open(directory / PAGE_FILE, mode="wb") as stream:
        def append(raw):
            nonlocal decoded_bytes
            decoded_bytes += len(raw)
            if decoded_bytes > limit:
                raise ValueError("Report index record exceeds its byte limit")
            data = zlib.compress(raw, 3)
            start = stream.tell()
            if start + len(data) > limit:
                raise ValueError("Report index exceeds its byte limit")
            stream.write(data)
            total.update(data)
            return [start, len(data), len(raw), hashlib.sha256(data).hexdigest()]

        level, items, size = [], [], 0
        for name in sorted(entries):
            pair = _bytes([name, entries[name]])
            if items and size + len(pair) > PAGE_BYTES:
                level.append([first, append(b"[" + b",".join(items) + b"]")])
                items, size = [], 0
            if not items:
                first = name
            items.append(pair)
            size += len(pair) + 1
        level.append([first, append(b"[" + b",".join(items) + b"]")])
        depth = 0
        while len(level) > 1:
            parents = []
            for i in range(0, len(level), FANOUT):
                group = level[i:i + FANOUT]
                parents.append([group[0][0], append(_bytes(group))])
            level = parents
            depth += 1
        return {"root": level[0][1], "depth": depth, "bytes": stream.tell(), "sha256": total.hexdigest()}


class ReportPages:
    def __init__(self, directory, header, limit, *, complete):
        self.path = directory / PAGE_FILE
        self.limit = limit
        if (self.path.is_symlink() or not self.path.resolve().is_relative_to(directory)
                or not self.path.is_file()):
            raise ValueError("Saved report index missing or outside publication")
        if (not isinstance(header, dict) or set(header) != {"root", "depth", "bytes", "sha256"}
                or type(header["depth"]) is not int or not 0 <= header["depth"] <= 16
                or type(header["bytes"]) is not int or not 0 < header["bytes"] <= limit
                or self.path.stat().st_size != header["bytes"]
                or not isinstance(header["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", header["sha256"])):
            raise ValueError("Invalid saved report index header")
        self.root = self._reference(header["root"], header["bytes"])
        if sum(self.root[:2]) != header["bytes"]:
            raise ValueError("Invalid saved report index root")
        self.depth = header["depth"]
        self.data = self.path.read_bytes() if complete else None
        if complete and hashlib.sha256(self.data).hexdigest() != header["sha256"]:
            raise ValueError("Saved report index artifact changed")
        self.cache = OrderedDict()
        self.stream = None

    @contextmanager
    def reading(self):
        with self.path.open("rb") as stream:
            self.stream = stream
            try:
                yield
            finally:
                self.stream = None

    def _reference(self, ref, end):
        if (not isinstance(ref, list) or len(ref) != 4 or any(type(v) is not int for v in ref[:3])
                or ref[0] < 0 or not 0 < ref[1] <= end - ref[0] or not 0 < ref[2] <= self.limit
                or not isinstance(ref[3], str) or not re.fullmatch("[0-9a-f]{64}", ref[3])):
            raise ValueError("Invalid saved report index range")
        return tuple(ref)

    def page(self, ref):
        if ref in self.cache:
            self.cache.move_to_end(ref)
            return self.cache[ref]
        result = self._read(ref)
        if len(self.cache) == 32:
            self.cache.popitem(last=False)
        self.cache[ref] = result
        return result

    def _read(self, ref):
        start, length, size, checksum = ref
        if self.stream is not None:
            self.stream.seek(start)
            data = self.stream.read(length)
        elif self.data is None:
            with self.path.open("rb") as stream:
                stream.seek(start)
                data = stream.read(length)
        else:
            data = self.data[start:start + length]
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Saved report index page artifact changed")
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(data, size + 1)
        except zlib.error as error:
            raise ValueError("Invalid saved report index page") from error
        if len(raw) != size or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid saved report index page length")
        rows = decode_json(raw)
        if not isinstance(rows, list) or not rows or any(
                not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str) for row in rows):
            raise ValueError("Invalid saved report index entries")
        keys, values = zip(*rows, strict=True)
        if any(a >= b for a, b in zip(keys, keys[1:])):
            raise ValueError("Invalid saved report index order")
        return keys, values

    def lookup(self, name):
        ref = self.root
        separator = None
        for depth in range(self.depth, -1, -1):
            names, values = self.page(ref)
            if separator is not None and names[0] != separator:
                raise ValueError("Saved report index separator differs")
            index = bisect_right(names, name) - 1
            if index < 0:
                break
            if depth == 0:
                if names[index] == name:
                    return values[index]
                break
            separator = names[index]
            ref = self._reference(values[index], ref[0])
        raise KeyError(name)

    def entries(self):
        ranges = {}
        decoded_bytes = 0
        def visit(ref, depth):
            nonlocal decoded_bytes
            decoded_bytes += ref[2]
            if decoded_bytes > self.limit:
                raise ValueError("Report index exceeds its decoded byte limit")
            names, values = self.page(ref)
            if ref[0] in ranges:
                raise ValueError("Repeated saved report index page")
            ranges[ref[0]] = ref[1]
            if depth == 0:
                yield from zip(names, values, strict=True)
            else:
                for name, value in zip(names, values, strict=True):
                    child = self._reference(value, ref[0])
                    if self.page(child)[0][0] != name:
                        raise ValueError("Saved report index separator differs")
                    yield from visit(child, depth - 1)
        previous = None
        for name, value in visit(self.root, self.depth):
            if previous is not None and previous >= name:
                raise ValueError("Overlapping saved report index pages")
            previous = name
            yield name, value
        end = 0
        for offset, length in sorted(ranges.items()):
            if offset != end:
                raise ValueError("Invalid saved report index coverage")
            end += length
