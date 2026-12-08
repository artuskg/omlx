"""Bounded page caching for Qwen4 PLE reads that consume pread bytes."""

import fcntl
import os
import sys
from collections import OrderedDict
from concurrent.futures import wait
from threading import Lock

import numpy as np


def enable_nocache(fd: int) -> None:
    if sys.platform != "darwin":
        raise OSError("Qwen4 PLE F_NOCACHE requires Darwin")
    fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)


class PLEPageCache:
    """One byte-budgeted LRU across all checkpoint files for a PLE table."""

    def __init__(self, max_bytes: int = 64 << 20):
        if max_bytes < 0:
            raise ValueError("Qwen4 PLE cache byte limit must be nonnegative")
        self._max_bytes = max_bytes
        self._bytes = 0
        self._pages = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            data = self._pages.get(key)
            if data is not None:
                self._pages.move_to_end(key)
            return data

    def put(self, key, data):
        with self._lock:
            if len(data) > self._max_bytes:
                return
            if key in self._pages:
                self._bytes -= len(self._pages.pop(key))
            while self._bytes + len(data) > self._max_bytes:
                _, evicted = self._pages.popitem(last=False)
                self._bytes -= len(evicted)
            self._pages[key] = data
            self._bytes += len(data)


def _read_page(fd: int, offset: int, count: int) -> bytes:
    first = os.pread(fd, count, offset)
    if len(first) == count:
        return first
    data = bytearray(first)
    while len(data) < count:
        if not first:
            raise EOFError(f"Short Qwen4 PLE read at offset {offset + len(data)}")
        first = os.pread(fd, count - len(data), offset + len(data))
        data.extend(first)
    return bytes(data)


def pread_rows(reader, rows, base, width, dtype, *, cache, page_size, pool):
    """Gather raw rows in caller order, including duplicates and page splits."""
    result = np.empty((len(rows), width), dtype=dtype)
    output = memoryview(result).cast("B")
    row_bytes = width * dtype.itemsize
    fd = reader._file.fileno()
    # Bound the temporary page set even for long prefill chunks.
    for start in range(0, len(rows), 128):
        offsets = [base + int(row) * row_bytes for row in rows[start:start + 128]]
        spans = [
            range(offset // page_size * page_size, offset + row_bytes, page_size)
            for offset in offsets
        ]
        pages = {}
        pending = {}
        try:
            for page in dict.fromkeys(page for span in spans for page in span):
                key = reader.path, page
                data = cache.get(key)
                if data is None:
                    count = min(page_size, reader._file_size - page)
                    pending[page] = pool.submit(_read_page, fd, page, count)
                else:
                    pages[page] = data
            for page, future in pending.items():
                data = future.result()
                cache.put((reader.path, page), data)
                pages[page] = data
        finally:
            # The caller holds the reader lock. Drain before close can recycle its FD.
            wait(pending.values())
        for index, (offset, span) in enumerate(zip(offsets, spans), start):
            target = index * row_bytes
            for page in span:
                begin = max(offset, page)
                end = min(offset + row_bytes, page + page_size)
                dest = target + begin - offset
                output[dest:dest + end - begin] = pages[page][begin - page:end - page]
    return result


def deinterleave_affine(rows, dims, bits, group_size):
    """U8 row layout: little-endian uint32 codes, BF16 scales, BF16 biases."""
    code_bytes = dims * bits // 8
    scale_bytes = 2 * (dims // group_size)
    return (
        np.ascontiguousarray(rows[:, :code_bytes]).view("<u4"),
        np.ascontiguousarray(rows[:, code_bytes:code_bytes + scale_bytes]).view("<u2"),
        np.ascontiguousarray(rows[:, code_bytes + scale_bytes:]).view("<u2"),
    )
