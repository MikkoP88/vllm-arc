# PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
# vllm_gaudi/models/qwen4_exp/offload/ple_nvme.py (LF-native bytes kept; donor read-only
# per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
# Rewrites: r369 (P7.5, 2026-12-06) adds the construction-time tier record in
# PleNvmePager.__init__ — one logger.info naming the resolved cache tier (cache_pages;
# the 15 GiB whole-table posture prints 3932160, the 8 GB donor default 2097152), the
# r368 finding's remedy: /proc/<pid>/environ is unfaithful for titled engine processes,
# so the layer's own voice is the only engine-side proof. logger is vllm's own logger
# object (the ple_layer.py precedent) — an INFO through a __name__-scoped logger drops
# in worker processes (the lastResort WARNING-only path), while vllm-namespace INFO
# lands formatted from workers (the banked model_runner.py:396 proof). Everything else
# verbatim from the port.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged NVMe reader for the PLE n-gram int6 table.

The int6 table stays resident on NVMe (``VLLM_PLE_NVME_DIR``); lookups
page table blocks through a bounded host cache (``VLLM_PLE_CACHE_GB``,
default 8) with LRU eviction keyed by page number. Retention across
requests is governed by ``VLLM_PLE_CACHE_REUSE`` (default true).

This pager is the single cache authority for table pages. Row decode and
dequantization live in :mod:`.int6_table`; the embedding-side glue lives
in the XPU PLE layer.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

from vllm.logger import logger

PAGE_SIZE = 4096  # 4 KiB NVMe-friendly; int6 groups may straddle pages —
# lookups stitch whole pages and slice exact byte ranges, so the 3-byte
# group never constrains the page size.


@dataclass(frozen=True)
class PleCacheConfig:
    """Pager knobs, resolved from ``VLLM_PLE_*`` environment variables."""

    nvme_dir: str = ""
    cache_gb: float = 8.0
    cache_reuse: bool = True
    page_size: int = PAGE_SIZE
    table_name: str = "ple_ngram.int6"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "PleCacheConfig":
        e = os.environ if env is None else env

        def _flag(name: str, default: str) -> bool:
            return e.get(name, default).strip().lower() in ("1", "true", "yes", "on")

        return cls(
            nvme_dir=e.get("VLLM_PLE_NVME_DIR", ""),
            cache_gb=float(e.get("VLLM_PLE_CACHE_GB", "8")),
            cache_reuse=_flag("VLLM_PLE_CACHE_REUSE", "true"),
            page_size=int(e.get("VLLM_PLE_PAGE_SIZE", str(PAGE_SIZE))),
            table_name=e.get("VLLM_PLE_TABLE_NAME", "ple_ngram.int6"),
        )

    @property
    def cache_bytes(self) -> int:
        return int(self.cache_gb * (1024**3))

    @property
    def cache_pages(self) -> int:
        return max(1, self.cache_bytes // self.page_size)


class PageLRU:
    """Byte-accounted LRU over opaque page bytes.

    Admission is bounded by ``capacity`` pages; ``on_evict(page_no)`` lets
    the owner release device-side mirrors when a host page leaves the
    tier.
    """

    def __init__(self, capacity_pages: int, on_evict=None) -> None:
        self.capacity = capacity_pages
        self._pages: OrderedDict[int, bytes] = OrderedDict()
        self.on_evict = on_evict

    def get(self, page_no: int) -> bytes | None:
        page = self._pages.get(page_no)
        if page is not None:
            self._pages.move_to_end(page_no)
        return page

    def put(self, page_no: int, data: bytes) -> None:
        self._pages[page_no] = data
        self._pages.move_to_end(page_no)
        while len(self._pages) > self.capacity:
            evicted, _ = self._pages.popitem(last=False)
            if self.on_evict is not None:
                self.on_evict(evicted)

    def __len__(self) -> int:
        return len(self._pages)

    def clear(self) -> None:
        self._pages.clear()


class PleNvmePager:
    """Paged n-gram lookup over the NVMe-resident int6 table.

    ``lookup(gram_id, row_values)`` returns the raw packed bytes of one
    table row (row size derived from the row width; the int6 reader owns
    the layout). Device-side dequant is the caller's step
    (:func:`.int6_table.dequant_rows`) so the pager never needs torch.
    """

    def __init__(self, config: PleCacheConfig) -> None:
        if not config.nvme_dir:
            raise ValueError("PleNvmePager requires VLLM_PLE_NVME_DIR")
        self.config = config
        self._table_path = os.path.join(config.nvme_dir, config.table_name)
        if not os.path.isfile(self._table_path):
            raise FileNotFoundError(
                f"PLE int6 table missing: {self._table_path}"
            )
        self._fh = None
        self._lock = threading.Lock()
        self._lru = PageLRU(config.cache_pages, on_evict=self._note_evict)
        # r369: the tier's own construction-time record — the r368 leg's
        # finding remedy. /proc/<pid>/environ proved unfaithful for titled
        # engine processes, so this line is the engine-side truth for the
        # tier this pager actually resolved (whole-table 15 GiB prints
        # cache_pages=3932160; the 8 GB donor default prints 2097152).
        # INFO rides vllm's logger object so worker constructions land
        # formatted (a __name__-scoped logger drops INFO in workers).
        logger.info(
            "PLE paged tier: %s cache_pages=%d cache_gb=%s page_size=%d",
            config.table_name,
            config.cache_pages,
            config.cache_gb,
            config.page_size,
        )
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self._requests = 0

    def page_fetch(self, page_no: int) -> bytes:
        """Fetch one page through the cache tier (the cache authority)."""
        with self._lock:
            self._requests += 1
            page = self._lru.get(page_no)
            if page is not None:
                self.hits += 1
                return page
            self.misses += 1
            page = self._read_page(page_no)
            self._lru.put(page_no, page)
            return page

    def _read_page(self, page_no: int) -> bytes:
        if self._fh is None:
            self._fh = open(self._table_path, "rb")  # noqa: SIM115 — close()
        self._fh.seek(page_no * self.config.page_size)
        data = self._fh.read(self.config.page_size)
        if len(data) != self.config.page_size:
            raise ValueError(
                f"short page {page_no}: {len(data)} bytes "
                f"(want {self.config.page_size}) — truncated table?"
            )
        return data

    def _note_evict(self, page_no: int) -> None:
        self.evictions += 1

    def lookup(self, gram_id: int, row_values: int, rows_per_gram: int = 1) -> bytes:
        """Packed int6 rows for one gram id (row size = layout.row_bytes)."""
        from .int6_table import DEFAULT_LAYOUT

        rb = DEFAULT_LAYOUT.row_bytes(row_values)
        start = gram_id * rb * rows_per_gram
        end = start + rb * rows_per_gram
        first_page = start // self.config.page_size
        buf = bytearray()
        for pno in range(first_page, (end - 1) // self.config.page_size + 1):
            buf += self.page_fetch(pno)
        off = start - first_page * self.config.page_size
        return bytes(buf[off : off + (end - start)])

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def end_request(self) -> None:
        """Request boundary: drop retention when cache reuse is disabled."""
        if not self.config.cache_reuse:
            with self._lock:
                self._lru.clear()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class PleScalesFile:
    """Row-aligned reader for the fp16 group-scales file.

    The scales file runs parallel to the packed table: one row of
    ``row_values`` values with group size 32 carries ``row_values // 32``
    consecutive little-endian fp16 scales, in the same gram-id row order.
    """

    def __init__(self, nvme_dir: str, table_name: str = "ple_ngram.int6") -> None:
        stem = table_name.rsplit(".", 1)[0]
        self._path = os.path.join(nvme_dir, f"{stem}.scales.f16")
        if not os.path.isfile(self._path):
            raise FileNotFoundError(f"PLE scales file missing: {self._path}")
        self._fh = None
        self._lock = threading.Lock()

    def read_rows(
        self,
        gram_ids: Sequence[int],
        row_values: int,
        group_size: int = 32,
    ) -> "torch.Tensor":
        """Scales for the given gram ids as a ``(rows, groups)`` float32 tensor."""
        import torch  # lazy: the pager tier itself stays torch-free

        groups_per_row = row_values // group_size
        if row_values % group_size:
            raise ValueError(
                f"row_values must be a multiple of group_size {group_size}, "
                f"got {row_values}"
            )
        row_bytes = groups_per_row * 2
        with self._lock:
            if self._fh is None:
                self._fh = open(self._path, "rb")  # noqa: SIM115 — close()
            buf = bytearray()
            for gid in gram_ids:
                self._fh.seek(gid * row_bytes)
                buf += self._fh.read(row_bytes)
        if len(buf) != len(gram_ids) * row_bytes:
            raise ValueError("scales file ended mid-row — truncated store?")
        return torch.frombuffer(bytes(buf), dtype=torch.float16).reshape(
            len(gram_ids), groups_per_row
        ).clone().to(torch.float32)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


__all__ = ["PAGE_SIZE", "PageLRU", "PleCacheConfig", "PleNvmePager", "PleScalesFile"]
