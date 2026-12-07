# Copyright 2026 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS", WITHOUT WARRANTIES
# OR CONDITIONS OF ANY KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations under the License.

"""WorldTrace dataset configuration (UniTraj authors' global trajectory corpus).

WorldTrace (UniTraj, NeurIPS 2025) is the authors' large-scale corpus: 2.45 M
trajectories / ~877 M processed points / 70 countries, released on both hubs
as ``OpenTrace/WorldTrace`` — ``Trajectory.zip`` (per-trajectory point CSVs)
and ``Meta.zip`` (per-trajectory GPS-Trace metadata JSONs).  This class
brings that corpus onto the sanctioned open_source ingestion face: hub-only
download, per-file size + SHA-256 pins, and a faithful Parquet cache.

Corpus layout (verified through the hub APIs and the archives' zip central
directories 2026-12-02; both hubs publish byte-identical files, the digests
below are the cross-hub-verified values):

- ``Trajectory.zip``  → entries ``data/yuanshao/OpenTrace/Trajectory/<id>.csv``
  (deflate), header ``time,latitude,longitude,altitude,osm_way_id,
  matched_latitude,matched_longitude,matched_distance,matched_type``;
- ``Meta.zip``        → entries ``data/yuanshao/OpenTrace/Meta/<id>.json``
  (deflate), one GPS-Trace metadata document per trajectory (the numeric
  ``<id>`` stems share one namespace across the two archives, coverage is
  partial in both directions).

Cache-layer principle (unchanged from the family): **as raw as possible** —
the CSV/JSON payloads are parsed from the archives without filtering or
feature engineering; rows land in Parquet in corpus order (files in
archive-entry order, rows in file order).  Per the storage law (one row per
*semantic unit* as the corpus author defines it), the trajectory table
stores **one row per corpus CSV** — one GPS trajectory,
the authors' release unit — with its points in list columns (house Porto
form): ``seq`` / ``matched_seq`` are ``large_list<double[2]>`` longitude-
first coordinate pairs, ``time`` / ``altitude`` / ``osm_way_id`` /
``matched_distance`` / ``matched_type`` are ``large_list``, joined to the
meta table by the ``file`` column (the corpus file stem; member == row, no
aggregation).  Exploding points is the cheap load-time step; the 877 M-row
point-grained materialization is not.  The meta table stores each JSON
verbatim as text (``file`` / ``json``) because its field schema is the
upstream GPS-Trace export's and varies across files — reading fields is the
consumer's ``json.loads``, not this cache's.

Two deliberate deviations from the single-file base-class envelope
(``_UniteEmbeddingDataset`` provides the in-repo precedent):

1. the raw artifact is a **directory with two files**, so ``check_original_
   dataset`` / ``download`` validate file by file (size + SHA-256 each);
2. the tables are **tens of GB materialized**, far past the whole-table
   in-memory write/read the base class assumes, so :meth:`cache` builds each
   archive through a segmented parallel pipeline whose engine and every
   constant below were measured by a full-corpus perf spike:
   the zip central directory is planned into contiguous ~32 MB member-range
   tasks, stdlib-process-pool workers DEFLATE their range and parse it with
   ``pyarrow.csv`` over concatenated same-header-shape buffers, assembling
   frozen-schema Arrow batches; the parent consumes futures in STRICT task
   order (a sliding window — completion-order semantics would move rows) and
   feeds ONE background ParquetWriter per table, with row groups sized on
   points and the zstd + BYTE_STREAM_SPLIT compression policy (the
   compression ruling; the mmh3 content digest is codec- and layout-invariant
   per the spike, so compression policy never moves the pins).  Row order is
   zip member order by construction, and two builds of a digest-pinned
   archive are byte-identical.  The whole-corpus mmh3 content pins were
   harvested from the real Parquet cache on 2026-12-03; the trajectory pin
   was re-harvested the same day against the list-form artifact, its content
   identity against the golden point-grained file machine-proven row-by-row
   (full-corpus explode equality, 877 431 221 points).
   The :data:`PENDING_HARVEST` machinery stays as the family contract for any
   corpus-sized table whose pins are not yet harvested: while a table
   carries the marker, every serving face (:meth:`load`, cache-table
   validation) refuses with the exact harvest procedure instead of accepting
   an unpinned corpus — no silent path exists — while ``download`` and
   ``cache`` stay available on purpose: the raw archives are fully SHA-256
   pinned, and building the cache is the harvest path.  A test subclass or a
   harvest run that supplies real hex pins restores the base-class behavior
   with no other change.
"""

import json
import logging
import multiprocessing
import os
import queue
import struct
import threading
import time
import warnings
import zipfile
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, ClassVar

import numpy as np
import orjson
import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .conf_base import OpenSourceDataset, fsync_dir, fsync_file
from .hasher import Hasher
from .hub import (
    HUGGINGFACE,
    HubFile,
    build_download_error_message,
    download_hub_file,
    resolve_source,
)
from .names import WORLDTRACE
from .utils import remove_path

logger = logging.getLogger(__name__)

#: Marker pinned in ``mmh3_tables`` for tables whose whole-table content hash
#: cannot be harvested from a developer machine (the table is corpus-sized).
#: While a table carries this marker the cache is validated structurally only
#: (files present + sidecar counts) and every check logs a warning.
PENDING_HARVEST = "PENDING-HARVEST"

# Zip-internal entry prefixes of the two archives (verified 2026-12-02 from
# the archives' central directories via HTTP range requests).
ENTRY_PREFIX_TRAJECTORY = "data/yuanshao/OpenTrace/Trajectory/"
ENTRY_PREFIX_META = "data/yuanshao/OpenTrace/Meta/"

# ---------------------------------------------------------------------------
# frozen cache schema: one row per trajectory
# ---------------------------------------------------------------------------

# House form (Porto cache / trajdl.datasets.arrow.traj): the geometry columns
# are large_list<fixed_size_list<double>[2]> in [lon, lat] order.  Nullability
# encodes the corpus's measured null census (harvest report, 877 431 221
# point rows: altitude 14 265 663 nulls — 1.626 % — matched_distance 238 832
# — a README-undocumented sparsity, recorded honestly — every other column
# zero nulls): the zero-null columns and their list and element levels are
# NON-nullable build-time guards (a corpus mutation that violates the census
# must break the build, never leak nulls into the cache), while altitude and
# matched_distance stay nullable at the element level.  altitude is
# additionally optional as a whole CSV header column (see
# OPTIONAL_CORPUS_COLUMNS); an absent column lands as a list of nulls.
_COORD = pa.large_list(
    pa.field("element", pa.list_(pa.field("element", pa.float64()), 2))
)

TRAJECTORY_SCHEMA = pa.schema(
    [
        pa.field("file", pa.string(), nullable=False),
        pa.field("seq", _COORD, nullable=False),
        pa.field(
            "time",
            pa.large_list(pa.field("element", pa.timestamp("ns"), nullable=False)),
            nullable=False,
        ),
        pa.field("matched_seq", _COORD, nullable=False),
        pa.field(
            "altitude",
            pa.large_list(pa.field("element", pa.float64(), nullable=True)),
            nullable=False,
        ),
        pa.field(
            "osm_way_id",
            pa.large_list(pa.field("element", pa.int64(), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "matched_distance",
            pa.large_list(pa.field("element", pa.float64(), nullable=True)),
            nullable=False,
        ),
        pa.field(
            "matched_type",
            pa.large_list(pa.field("element", pa.string(), nullable=False)),
            nullable=False,
        ),
    ]
)

META_SCHEMA = pa.schema([("file", pa.string()), ("json", pa.string())])

# ---------------------------------------------------------------------------
# build pipeline knobs (all values measured in worldtrace-perf-spike-report.md)
# ---------------------------------------------------------------------------

#: Per-task target in DECOMPRESSED corpus bytes (the parse-work proxy); the
#: engine bakeoff and memory-envelope sweet spot (build-spike measured).
TASK_RAW_BYTES = 32 * 2**20

#: Trajectory row-group target in POINTS, not rows — one row is a whole
#: trajectory, so a row-count target produces pathologically large groups
#: (build-spike sweep).  ~720 k points ≈ 50 MB Arrow keeps the cold row-group
#: first read at ~250 ms.
ROW_GROUP_POINTS = 720_000

#: Row-group cap for the meta table in PAYLOAD BYTES (not rows: a meta row is
#: a whole GPS-Trace JSON document, ~13.5 KB on average, so a row-count cap
#: silently budgets tens of GB of accumulated Arrow — the first full build
#: was reaped by the machine's memory guard at 16.6 GB because of exactly
#: that).  512 MiB of corpus payload merges to ~0.7 GB Arrow per row group,
#: keeping the writer queue + concat transients inside the group budget.
META_ROW_GROUP_BYTES = 512 * 2**20

#: Default build worker count: the measured optimum of the scale curve
#: (build spike) — past 4 workers the parent-side pipe + Parquet encode is
#: serial wall, so more workers trade memory for negative throughput.  The
#: container-aware core count (``trajdl.utils.get_num_cpus``: minimum of
#: sched_getaffinity / cgroup CFS quota / shm cap) clamps it down further.
DEFAULT_BUILD_WORKERS = 4

#: Override knob for the build worker count (measured sweeps, memory-capped
#: machines): a positive integer; otherwise the default formula runs.
BUILD_WORKERS_ENV = "TRAJDL_WORLDTRACE_BUILD_WORKERS"

#: In-flight task cap beyond the worker count (sliding-window backpressure:
#: strict-order consumption never holds more than a few results in RAM).
_WINDOW_EXTRA = 2

#: Row groups allowed to queue up in front of the background writer thread.
_WRITE_QUEUE = 2

# Memory-envelope constants for the budget formula (build-spike scaling
# table): peak group RSS ≈ RSS_BASE_BYTES + workers × RSS_PER_WORKER_BYTES at
# 32 MB tasks.  The budget clamp only binds on tiny budgets; it exists so an
# explicit env override can never plan past the machine's memory guard.
RSS_BASE_BYTES = 1 * 2**30
RSS_PER_WORKER_BYTES = 600 * 2**20

#: Whole-process-group RSS this pipeline is budgeted for.  Not a knob: the
#: machine's memory guard reaps process groups around 16 GB (measured), every
#: measured configuration stayed under 2.5 GB, and 12 GB keeps the ledger's
#: survival envelope with margin.
RSS_GROUP_BUDGET_BYTES = 12 * 2**30

# The corpus ships exactly two trajectory CSV header shapes (full-zip header
# census, harvest report: 2 404 877 nine-column members and 46 421 eight-
# column members without the documented-optional altitude, no third shape).
# The hot path classifies members by byte-exact header match and treats any
# other header as corpus corruption — column-name drift inside a same-width
# header must not silently position-shift into the cache.
HEADER_TRAJECTORY_9 = (
    b"time,latitude,longitude,altitude,osm_way_id,"
    b"matched_latitude,matched_longitude,matched_distance,matched_type"
)
HEADER_TRAJECTORY_8 = (
    b"time,latitude,longitude,osm_way_id,matched_latitude,"
    b"matched_longitude,matched_distance,matched_type"
)

#: Corpus columns the authors' README documents as optional ("altitude:
#: ... (可选)", ModelScope corpus README, checked 2026-12-03): a corpus CSV
#: may omit the column entirely (46 421 of the 2 451 298 trajectory CSVs do),
#: and the raw-faithful cache stores nulls for it.  Every other column of
#: every member must be present — a header outside the two known shapes is
#: fatal for the cache build.
OPTIONAL_CORPUS_COLUMNS = frozenset({"altitude"})

# pyarrow CSV configuration for the headerless concatenated member buffers:
# column names/types are pinned per shape (no runtime type inference — the
# type authority is the corpus README plus the harvest null census, ledger
# #8).  The parser maps empty cells to nulls; the assembler guards police
# which of those nulls the frozen schema allows.
_CORPUS_DTYPES = {
    "time": pa.timestamp("ns"),
    "latitude": pa.float64(),
    "longitude": pa.float64(),
    "altitude": pa.float64(),
    "osm_way_id": pa.int64(),
    "matched_latitude": pa.float64(),
    "matched_longitude": pa.float64(),
    "matched_distance": pa.float64(),
    "matched_type": pa.string(),
}
_COLS_9 = list(_CORPUS_DTYPES)
_COLS_8 = [c for c in _COLS_9 if c not in OPTIONAL_CORPUS_COLUMNS]


def _csv_options(columns: list[str]) -> tuple:
    return (
        pacsv.ReadOptions(column_names=columns, autogenerate_column_names=False),
        pacsv.ParseOptions(delimiter=","),
        pacsv.ConvertOptions(
            column_types={c: _CORPUS_DTYPES[c] for c in columns},
            include_columns=columns,
        ),
    )


#: nine-col / eight-col option triples, selected by the header classifier.
_CSV_OPTIONS = {True: _csv_options(_COLS_9), False: _csv_options(_COLS_8)}

# Parquet writer policy (compression ruling, build-spike measured): zstd +
# BYTE_STREAM_SPLIT on every double leaf, dictionary encoding only on the
# string columns — BSS only takes effect with dictionary off on the leaf,
# and the leaf paths sit one nesting level deeper than the column names
# (seq.list.element.list.element).  zstd+BSS measured −29 % size, faster
# writes and a faster cold prefix than the golden snappy+dictionary layout;
# the mmh3 digest is codec-invariant (spike-verified), so this policy
# never moves the content pins.
#
# Deliberate deviation from the hub shape dispatch, owner ruling
# 2026-12-04: the shape rule's list-nesting arm is a proxy for
# bitwise-repeating coordinates, and this corpus is the measured counter-
# example — its doubles are raw-precision GPS that do NOT repeat, so routing
# the frozen trajectory schema through the shared dispatch (full-corpus
# rebuild, machine-measured) costs +26.4 % (32.64 -> 41.27 GB; per-leaf census
# seq +50.3 %, matched_seq +42.6 %).  This module keeps the hand-pinned BSS
# policy on measured grounds; the shape law stays uniform for every table
# whose floats dispatch through conf_base.parquet_write_options.
_BSS_LEAF_PATHS = [
    "seq.list.element.list.element",
    "matched_seq.list.element.list.element",
    "altitude.list.element",
    "matched_distance.list.element",
]
_DICTIONARY_LEAF_PATHS = ["file", "matched_type.list.element"]


def _writer_kwargs(table: str) -> dict:
    if table == "trajectory":
        return dict(
            compression="zstd",
            use_byte_stream_split=_BSS_LEAF_PATHS,
            use_dictionary=_DICTIONARY_LEAF_PATHS,
        )
    return dict(compression="zstd")


# ---------------------------------------------------------------------------
# zip member index + contiguous task planning (parent side)
# ---------------------------------------------------------------------------

_LOCAL_FILE_HEADER = struct.Struct("<IHHHHHIIIHH")


def _read_member(fh, offset: int, csize: int, usize: int) -> bytes:
    """Random-access DEFLATE of one zip member from a raw file handle.

    Sizes and offsets come from the central directory of the SHA-256-pinned
    archive, so only the local header is trusted (for the data start);
    DEFLATE (method 8) and STORED (method 0) are the forms the pinned
    archives ship.  A raw handle + offsets avoids materializing a second
    heavyweight ``ZipFile`` index per worker process.
    """
    fh.seek(offset)
    header = _LOCAL_FILE_HEADER.unpack_from(fh.read(30), 0)
    if header[0] != 0x04034B50:
        raise ValueError(f"bad zip local header signature at offset {offset}")
    method, name_len, extra_len = header[3], header[9], header[10]
    fh.seek(offset + 30 + name_len + extra_len)
    if method == 0:
        return fh.read(usize)
    if method == 8:
        return zlib.decompressobj(-15).decompress(fh.read(csize))
    raise ValueError(f"unsupported zip compression method {method} at {offset}")


class _MemberIndex:
    """Compact central-directory view: (N,3) uint64 sizes/offsets + name tails.

    ``zipfile.ZipFile`` materializes one heavyweight ``ZipInfo`` per entry
    (2 451 298 for Trajectory.zip); this index keeps only what the workers
    need — compress size, uncompressed size, header offset, and the member
    name tail after the table's entry prefix (corpus stem + suffix) as one
    concatenated UTF-8 buffer plus int64 offsets.  Order is central-
    directory order == corpus row order.
    """

    __slots__ = ("meta", "blob", "offs")

    def __init__(self, meta: np.ndarray, blob: bytes, offs: np.ndarray):
        self.meta = meta
        self.blob = blob
        self.offs = offs

    @classmethod
    def from_zip(cls, zip_path: str, prefix: str, suffix: str) -> "_MemberIndex":
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
        kept = [
            info
            for info in infos
            if not info.is_dir()
            and info.filename.startswith(prefix)
            and info.filename.endswith(suffix)
        ]
        del infos
        n = len(kept)
        meta = np.empty((n, 3), dtype=np.uint64)
        encoded = []
        for k, info in enumerate(kept):
            meta[k] = (info.compress_size, info.file_size, info.header_offset)
            tail = info.filename[len(prefix) :]
            if "/" in tail:
                raise ValueError(
                    f"{zip_path}: member {info.filename!r} deviates from the "
                    f"flat {prefix!r} corpus layout (nested directory)"
                )
            encoded.append(tail.encode("utf-8"))
        offs = np.zeros(n + 1, dtype=np.int64)
        pos = 0
        for k, raw in enumerate(encoded):
            pos += len(raw)
            offs[k + 1] = pos
        blob = b"".join(encoded)
        del kept, encoded
        return cls(meta, blob, offs)

    def __len__(self) -> int:
        return int(self.meta.shape[0])

    def task(self, lo: int, hi: int) -> tuple:
        """Self-contained picklable task payload for member range [lo, hi).

        Carrying the meta rows and the covering name bytes with the range
        keeps the pool free of any shared-memory contract: workers need
        nothing but a file handle (initializer) and this payload.
        """
        base = int(self.offs[lo])
        return (
            lo,
            hi,
            self.meta[lo:hi],
            self.blob[base : int(self.offs[hi])],
            self.offs[lo : hi + 1] - base,
        )


def _plan_tasks(
    index: _MemberIndex, member_limit: int | None, target: int
) -> list[tuple[int, int]]:
    """Contiguous member-range tasks of ~equal DECOMPRESSED bytes.

    Deterministic by construction: the walk is over central-directory order
    with a running byte counter, so a digest-pinned archive always plans the
    same task boundaries, and task boundaries never change row content.
    """
    total = len(index) if member_limit is None else min(member_limit, len(index))
    tasks = []
    start, acc = 0, 0
    for k in range(total):
        acc += int(index.meta[k, 1])
        if acc >= target:
            tasks.append((start, k + 1))
            start, acc = k + 1, 0
    if start < total:
        tasks.append((start, total))
    return tasks


#: Worker-side state, populated by :func:`_worker_init` in each process (or
#: directly by the in-process serial face below).
_WORKER: dict = {}


def _worker_init(zip_path: str) -> None:
    """Process-pool initializer: per-worker zip handle + import warm-up.

    The ``pa.array`` string warm-up is load-bearing on NFS-installed venvs:
    converting Python lists to Arrow arrays makes pyarrow lazily import its
    optional pandas companion on the FIRST such call (once per process), and
    workers paying that cold import concurrently flatten the scale curve
    (post-mortem in the build spike; the product face itself never imports
    pandas — the pandas-free runtime rule).  Arrow threading is pinned to one
    from processes only.
    """
    pa.array(["warmup"], pa.string())
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    _WORKER["fh"] = open(zip_path, "rb")


def _stem(tail: bytes) -> str:
    """Corpus file stem from a member-name tail (strip the final extension)."""
    return tail[: tail.rfind(b".")].decode("ascii")


# ---------------------------------------------------------------------------
# trajectory worker: DEFLATE -> pyarrow CSV runs -> frozen-schema list rows
# ---------------------------------------------------------------------------


class _TrajAssembler:
    """Task-level accumulator: parsed runs -> Porto-form list columns.

    Members enter in zip order via :meth:`add_run`; per-member point counts
    become the outer list offsets in :meth:`finish`, so no per-member
    slicing ever happens and a run's parsed rows stay inside numpy/pyarrow
    buffers end to end.
    """

    def __init__(self):
        self.files: list[str] = []
        self.rows: list[int] = []
        self.parts = {
            "seq": [pa.array([], pa.float64())],
            "time": [pa.array([], pa.timestamp("ns"))],
            "matched_seq": [pa.array([], pa.float64())],
            "altitude": [pa.array([], pa.float64())],
            "osm_way_id": [pa.array([], pa.int64())],
            "matched_distance": [pa.array([], pa.float64())],
            "matched_type": [pa.array([], pa.string())],
        }

    def add_run(self, names, rows, frame: pa.Table, has_altitude: bool) -> None:
        self.files.extend(names)
        self.rows.extend(rows)
        for src in ("latitude", "longitude", "matched_latitude", "matched_longitude"):
            # to_numpy() below maps nulls to NaN, so the guard has to read
            # the parsed Arrow column BEFORE the numeric conversion: an
            # empty cell in a zero-null coordinate column must break here
            self._require_nonnull(frame[src], f"{src} coordinate source")
        for dst, x_col, y_col in (
            ("seq", "longitude", "latitude"),
            ("matched_seq", "matched_longitude", "matched_latitude"),
        ):
            x = np.concatenate(
                [
                    frame[x_col].chunk(j).to_numpy(zero_copy_only=False)
                    for j in range(frame[x_col].num_chunks)
                ]
            )
            y = np.concatenate(
                [
                    frame[y_col].chunk(j).to_numpy(zero_copy_only=False)
                    for j in range(frame[y_col].num_chunks)
                ]
            )
            if y.size != x.size:  # pragma: no cover - parser invariant
                raise ValueError("chunk alignment broken between coordinate columns")
            flat = np.empty(2 * x.size, np.float64)
            flat[0::2] = x  # house convention: longitude-first [lon, lat] pairs
            flat[1::2] = y
            self.parts[dst].append(pa.array(flat))
        for src in ("time", "osm_way_id", "matched_distance", "matched_type"):
            self.parts[src].extend(
                frame[src].chunk(j) for j in range(frame[src].num_chunks)
            )
        if has_altitude:
            self.parts["altitude"].extend(
                frame["altitude"].chunk(j) for j in range(frame["altitude"].num_chunks)
            )
        else:
            self.parts["altitude"].append(pa.nulls(frame.num_rows, pa.float64()))

    def add_empty_run(self, names, rows) -> None:
        """Record a run whose members all carried zero data rows.

        Nothing reaches the point columns; the members still occupy rows (with
        empty lists) because the frozen schema is member == row.
        """
        self.files.extend(names)
        self.rows.extend(rows)

    @staticmethod
    def _require_nonnull(array, label: str) -> None:
        if array.null_count:
            raise ValueError(
                f"non-nullable corpus guard violated: {label} carries "
                f"{array.null_count} nulls (the harvest null census says zero)"
            )

    def finish(self) -> pa.Table:
        rows = np.asarray(self.rows, dtype=np.int64)
        offsets = np.zeros(rows.size + 1, dtype=np.int64)
        np.cumsum(rows, out=offsets[1:])
        offsets_arr = pa.array(offsets)
        arrays = [pa.array(self.files, pa.string())]
        for name in (
            "seq",
            "time",
            "matched_seq",
            "altitude",
            "osm_way_id",
            "matched_distance",
            "matched_type",
        ):
            values = pa.concat_arrays(self.parts[name])
            if name in ("seq", "matched_seq"):
                if len(values) % 2 or len(values) // 2 != int(rows.sum()):
                    raise ValueError(
                        f"{name}: {len(values)} coordinate values do not "
                        f"account for {int(rows.sum())} trajectory points"
                    )
                self._require_nonnull(values, f"{name} element")
                values = pa.FixedSizeListArray.from_arrays(values, 2)
            elif name not in ("altitude", "matched_distance"):
                # the frozen schema's nullable pair (README-optional altitude,
                # census-documented sparse matched_distance) is exactly the
                # set exempt from the element guard
                self._require_nonnull(values, f"{name} element")
            arrays.append(pa.LargeListArray.from_arrays(offsets_arr, values))
            if arrays[-1].null_count:  # pragma: no cover - from_arrays invariant
                raise ValueError(f"non-nullable corpus guard violated: {name} list")
        table = pa.Table.from_arrays(arrays, schema=TRAJECTORY_SCHEMA)
        table.validate(full=True)
        return table


def _parse_csv_run(blob: bytes, nine_col: bool, counted_rows: int) -> pa.Table:
    """One concatenated headerless member run -> one pyarrow CSV frame.

    ``+00:00`` zone suffixes (0.004 % of corpus rows carry an explicit zone)
    are stripped because the cache stores naive UTC wall clock — verified
    equal against the golden artifact point-by-point in the build spike.
    """
    if b"+00:00" in blob:
        blob = blob.replace(b"+00:00", b"")
    read_options, parse_options, convert_options = _CSV_OPTIONS[nine_col]
    try:
        frame = pacsv.read_csv(
            pa.BufferReader(blob),
            read_options=read_options,
            parse_options=parse_options,
            convert_options=convert_options,
        )
    except pa.ArrowException as exc:
        raise ValueError(f"trajectory corpus CSV parse failed: {exc}") from exc
    if frame.num_rows != counted_rows:
        raise ValueError(
            f"trajectory CSV row drift: parsed {frame.num_rows} rows, "
            f"counted {counted_rows} lines in the member run"
        )
    return frame


def _classify_header(head: bytes, member: int) -> bool:
    """Byte-exact header classification: True = 9-col, False = 8-col.

    Anything else names the member and dies — a header that is same-width
    but renamed would otherwise position-shift into the cache in silence
    (the pre-rewrite DictReader face refused missing columns; this face
    refuses the whole unknown shape).
    """
    if head == HEADER_TRAJECTORY_9:
        return True
    if head == HEADER_TRAJECTORY_8:
        return False
    raise ValueError(
        f"trajectory CSV member {member} carries an unrecognized header "
        f"outside the two documented corpus shapes: {head[:200]!r}"
    )


def _parse_trajectory_task(task) -> tuple[pa.Table, dict]:
    """One member range -> (frozen-schema table, payload stats).

    Maximal same-header-shape runs are concatenated into one headerless
    buffer per run (the per-member read_csv call overhead measured 3.2× the
    run cost, build spike); member boundaries come from counted newlines, and
    the parse-vs-count row-drift check inside :func:`_parse_csv_run` turns
    any malformed line into a loud build failure.
    """
    lo, hi, meta, blob, offs = task
    fh = _WORKER["fh"]
    asm = _TrajAssembler()
    names: list[str] = []
    run_rows: list[int] = []
    buf: list[bytes] = []
    buf_rows = 0
    shape: bool | None = None

    def flush() -> None:
        nonlocal buf_rows
        if not names:
            return
        if buf:
            frame = _parse_csv_run(b"".join(buf), shape is True, buf_rows)
            asm.add_run(names, run_rows, frame, shape is True)
        else:
            asm.add_empty_run(names, run_rows)  # every member was header-only
        names.clear()
        run_rows.clear()
        buf.clear()
        buf_rows = 0

    points = 0
    raw_bytes = 0
    for k in range(hi - lo):
        entry = meta[k]
        head, _sep, body = _read_member(
            fh, int(entry[2]), int(entry[0]), int(entry[1])
        ).partition(b"\n")
        nine = _classify_header(head.rstrip(b"\r"), lo + k)
        if shape is None:
            shape = nine
        elif nine is not shape:
            flush()
            shape = nine
        if body and not body.endswith(b"\n"):
            body += b"\n"  # concatenation between members stays line-safe
        n_rows = body.count(b"\n")
        points += n_rows
        raw_bytes += int(entry[1])
        if body:
            buf.append(body)
        buf_rows += n_rows
        names.append(_stem(blob[int(offs[k]) : int(offs[k + 1])]))
        run_rows.append(n_rows)
    flush()
    table = asm.finish()
    if table.num_rows != hi - lo:
        raise ValueError(f"member/row mismatch: {table.num_rows} != {hi - lo}")
    return table, {"members": hi - lo, "points": points, "raw": raw_bytes}


# ---------------------------------------------------------------------------
# meta worker: DEFLATE -> verbatim JSON text (validity-gated)
# ---------------------------------------------------------------------------


def check_meta_json(name: str, text: str) -> None:
    """Validity gate for one meta payload; the raw text is what gets cached.

    The payload must be valid JSON, but its fields are stored unparsed: the
    cache layer stays raw and the schema-variable GPS-Trace export fields
    stay the consumer's problem.  A failure raises (``json.JSONDecodeError``
    through a ``ValueError``) and breaks the build — corruption never leaks
    a row into the cache.
    """
    try:
        json.loads(text)
    except ValueError as exc:
        raise ValueError(f"meta JSON {name} is not valid JSON: {exc}") from exc


def _parse_meta_task(task) -> tuple[pa.Table, dict]:
    lo, hi, meta, blob, offs = task
    fh = _WORKER["fh"]
    names: list[str] = []
    texts: list[str] = []
    raw_bytes = 0
    for k in range(hi - lo):
        entry = meta[k]
        tail = blob[int(offs[k]) : int(offs[k + 1])]
        name = _stem(tail)
        raw = _read_member(fh, int(entry[2]), int(entry[0]), int(entry[1]))
        text = raw.decode("utf-8")
        if "\r" in text:
            # reproduce the universal-newline translation of the reference
            # text face (io.TextIOWrapper): meta content pins are byte-exact
            # against the golden artifact, so stray CRs must normalize
            # identically instead of shifting the digest.
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        check_meta_json(name, text)
        names.append(name)
        texts.append(text)
        raw_bytes += int(entry[1])
    table = pa.table(
        {"file": pa.array(names, pa.string()), "json": pa.array(texts, pa.string())},
        schema=META_SCHEMA,
    )
    table.validate(full=True)
    return table, {"members": hi - lo, "points": hi - lo, "raw": raw_bytes}


# ---------------------------------------------------------------------------
# public single-member parse face (teeth + debugging, same hot-path machinery)
# ---------------------------------------------------------------------------


def parse_trajectory_member_csv(name: str, text: str) -> pa.Table:
    """Parse one corpus trajectory CSV into a one-row frozen-schema table.

    This is the degenerate one-member run of the build pipeline — the same
    header classifier, the same ``pyarrow.csv`` conversion, the same
    assembler and non-nullable guards — the hermetic face of the hot path,
    not a parallel implementation.  ``time`` values must parse as ISO-8601
    (second resolution in the corpus); anything malformed raises: a corrupt
    corpus file must break the cache build, not leak nulls into the cache.
    The only documented-optional column is ``altitude`` (see
    :data:`OPTIONAL_CORPUS_COLUMNS`): its absence is exactly the 8-column
    header shape and lands as a list of nulls; any other header is corpus
    corruption and raises.
    """
    blob = text.encode("utf-8")
    head, _sep, body = blob.partition(b"\n")
    nine = _classify_header(head.rstrip(b"\r"), name)
    if body and not body.endswith(b"\n"):
        body += b"\n"
    frame = _parse_csv_run(body, nine, body.count(b"\n"))
    asm = _TrajAssembler()
    asm.add_run([name], [frame.num_rows], frame, nine)
    return asm.finish()


# ---------------------------------------------------------------------------
# table build specs
# ---------------------------------------------------------------------------

#: table -> (schema, zip entry prefix, member suffix, worker task function,
#: row-group cap counted over the task payload column named 6th — trajectory
#: caps on corpus "points", meta caps on payload "raw" bytes).
TABLE_BUILDERS: dict[str, tuple[pa.Schema, str, str, Callable, int, str]] = {
    "trajectory": (
        TRAJECTORY_SCHEMA,
        ENTRY_PREFIX_TRAJECTORY,
        ".csv",
        _parse_trajectory_task,
        ROW_GROUP_POINTS,
        "points",
    ),
    "meta": (
        META_SCHEMA,
        ENTRY_PREFIX_META,
        ".json",
        _parse_meta_task,
        META_ROW_GROUP_BYTES,
        "raw",
    ),
}


# ---------------------------------------------------------------------------
# ordered parallel build engine (parent side)
# ---------------------------------------------------------------------------


def resolve_build_workers() -> int:
    """Build worker count: ``TRAJDL_WORLDTRACE_BUILD_WORKERS`` override, else
    min(:data:`DEFAULT_BUILD_WORKERS`, container cores), clamped so the
    measured RSS budget formula (spike-fitted) stays inside
    :data:`RSS_GROUP_BUDGET_BYTES` — the machine guard that reaps process
    groups is a first-class constraint, not a suggestion.
    """
    override = os.environ.get(BUILD_WORKERS_ENV)
    if override is not None:
        try:
            workers = int(override)
        except ValueError as exc:
            raise ValueError(
                f"{BUILD_WORKERS_ENV} must be a positive integer, got {override!r}"
            ) from exc
        if workers < 1:
            raise ValueError(
                f"{BUILD_WORKERS_ENV} must be a positive integer, got {override!r}"
            )
    else:
        try:
            from ...utils import get_num_cpus

            cores = int(get_num_cpus())
        except Exception:  # pragma: no cover - exotic platforms
            cores = os.cpu_count() or 1
        workers = max(1, min(DEFAULT_BUILD_WORKERS, cores))
    budget = max(1, (RSS_GROUP_BUDGET_BYTES - RSS_BASE_BYTES) // RSS_PER_WORKER_BYTES)
    return min(workers, budget)


def _pool_context():
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("fork" if "fork" in methods else methods[0])


class _ParquetSink(threading.Thread):
    """Background single writer per output file: row-group tables off a
    bounded queue into one ``ParquetWriter`` (parallelism never shards a
    file, and the encode latency hides behind the next task's parse).

    A writer-side death is stashed on the sink and re-raised by the drain
    loop; every queue handoff checks it, so a dead writer can never deadlock
    the builder against a full queue.
    """

    def __init__(self, path: str, schema: pa.Schema, kwargs: dict, maxsize: int):
        super().__init__(daemon=True)
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._path = path
        self._schema = schema
        self._kwargs = kwargs
        self.error: BaseException | None = None
        self.row_groups = 0

    def emit(self, merged: pa.Table) -> None:
        if self.error is not None:
            raise self.error
        self._queue.put(merged)

    def run(self) -> None:
        writer = None
        try:
            writer = pq.ParquetWriter(self._path, self._schema, **self._kwargs)
            while True:
                merged = self._queue.get()
                if merged is None:
                    break
                if self.error is None:  # first failure wins the record
                    try:
                        writer.write_table(merged, row_group_size=merged.num_rows)
                        self.row_groups += 1
                    except BaseException as exc:
                        self.error = exc
                del merged
        except BaseException as exc:  # pragma: no cover - re-raised by drain
            self.error = exc
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:  # pragma: no cover - best-effort close
                    pass

    def finish(self) -> None:
        """Sentinel-close the queue and surface any writer-side failure."""
        self._queue.put(None)
        self.join()
        if self.error is not None:
            raise self.error


class _RowGroupAccumulator:
    """Ordered result sink: accumulate whole task tables until the row-group
    cap (counted in the table's unit: corpus points for trajectory, payload
    bytes for the JSON-heavy meta table), then hand one merged
    row-group table to the writer.  RG boundaries only ever fall on task
    boundaries, and the digest is RG-invariant (spike-verified), so planning
    never moves content.
    """

    def __init__(self, sink: _ParquetSink, unit: str, rg_cap: int):
        self._sink = sink
        self._unit = unit
        self._cap = rg_cap
        self._parts: list[pa.Table] = []
        self._acc = 0

    def add(self, table: pa.Table, cap_units: int) -> None:
        self._parts.append(table)
        self._acc += cap_units
        if self._acc >= self._cap:
            self.flush()

    def flush(self) -> None:
        if not self._parts:
            return
        merged = (
            self._parts[0] if len(self._parts) == 1 else pa.concat_tables(self._parts)
        )
        self._sink.emit(merged)
        self._parts = []
        self._acc = 0


def stream_table(
    table: str,
    raw_path: str,
    out_path: str,
    workers: int,
    member_limit: int | None = None,
) -> dict:
    """One archive -> one Parquet file; returns build stats.

    Pipeline (validated end-to-end byte-exact against the golden
    artifact at 71.6 M points before this rewrite):

    1. the central directory becomes a compact :class:`_MemberIndex`, which
       :func:`_plan_tasks` cuts into contiguous ~32 MB member ranges;
    2. pool workers DEFLATE + parse their range into a frozen-schema Arrow
       batch (strict task order is the row-order contract, so results are
       consumed through a sliding-window FIFO of futures, never in
       completion order — hence stdlib primitives, not joblib);
    3. the parent merges consumed tables at row-group boundaries and feeds
       the single background :class:`_ParquetSink`.

    ``out_path`` always lives inside the staging directory of a :meth:`cache`
    build (the live cache never sees a half-written footer).
    ``member_limit`` is the dev-zone verification cap for bounded real-corpus
    faces, never used by ``cache()``.  workers <= 1 runs the very same task
    functions in-process (hermetic fixture builds, zero pools; byte-identical
    artifacts either way).
    """
    schema, prefix, suffix, task_fn, rg_cap, rg_unit = TABLE_BUILDERS[table]
    stats = {"members": 0, "points": 0, "raw": 0, "tasks": 0, "row_groups": 0}
    t0 = time.perf_counter()
    index = _MemberIndex.from_zip(raw_path, prefix, suffix)
    tasks = _plan_tasks(index, member_limit, TASK_RAW_BYTES)
    stats["tasks"] = len(tasks)
    sink = _ParquetSink(out_path, schema, _writer_kwargs(table), _WRITE_QUEUE)
    sink.start()
    acc = _RowGroupAccumulator(sink, rg_unit, rg_cap)
    try:
        if not tasks:
            pass  # fully filtered archive -> empty table file (footer only)
        elif workers <= 1 or len(tasks) == 1:
            _WORKER["fh"] = open(raw_path, "rb")
            try:
                for lo, hi in tasks:
                    result, payload = task_fn(index.task(lo, hi))
                    acc.add(result, payload[rg_unit])
                    stats["members"] += payload["members"]
                    stats["points"] += payload["points"]
                    stats["raw"] += payload["raw"]
            finally:
                _WORKER["fh"].close()
        else:
            window = workers + _WINDOW_EXTRA
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=_pool_context(),
                initializer=_worker_init,
                initargs=(raw_path,),
            ) as pool:
                pending: deque = deque()
                nxt = 0
                while nxt < min(window, len(tasks)):
                    lo, hi = tasks[nxt]
                    pending.append(pool.submit(task_fn, index.task(lo, hi)))
                    nxt += 1
                while pending:
                    future = pending.popleft()
                    result, payload = future.result()  # strict task order
                    acc.add(result, payload[rg_unit])
                    stats["members"] += payload["members"]
                    stats["points"] += payload["points"]
                    stats["raw"] += payload["raw"]
                    del result
                    if nxt < len(tasks):
                        lo, hi = tasks[nxt]
                        pending.append(pool.submit(task_fn, index.task(lo, hi)))
                        nxt += 1
        acc.flush()
    finally:
        # sentinel-close + join: a failure above still closes the footer
        # (the staging artifact is discarded by the caller, but the writer
        # thread must never outlive the build) and re-raises writer deaths
        sink.finish()
    stats["row_groups"] = sink.row_groups
    stats["wall_s"] = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------------------
# dataset class
# ---------------------------------------------------------------------------


@dataclass
class WorldTraceDataset(OpenSourceDataset):
    """WorldTrace corpus (UniTraj authors, HF/MS ``OpenTrace/WorldTrace``).

    Raw artifact: the two release archives (``Trajectory.zip`` ~27.2 GB and
    ``Meta.zip`` ~7.8 GB), so ``path`` is a **directory** and validation runs
    per file.  Tables: ``trajectory`` (primary; one row per corpus CSV — the
    frozen list-form schema above, points in list columns, join key ``file``)
    and ``meta`` (``file`` / verbatim ``json`` text).
    """

    TABLES: ClassVar[tuple[str, ...]] = ("trajectory", "meta")
    #: Whole-corpus mmh3 content pins.  ``meta`` is the unchanged golden pin:
    #: the zstd/BSS-rebuilt list-identical meta table reproduces it byte-
    #: exactly (codec/row-group invariance witness — codec-invariance gate).
    #: ``trajectory`` was re-harvested 2026-12-03 from the frozen list-form
    #: artifact of the fast build (the re-pin path): the digest
    #: function hashes ``str(schema)`` too, so the storage-law change (point-
    #: grained -> one row per corpus CSV) necessarily moves this value.  The
    #: re-pin is licensed by a FULL-CORPUS content-identity gate — the new
    #: artifact exploded point-by-point equals the golden point-grained table
    #: row-for-row on every column (877,431,221 points, null-aware exact
    #: float compare; full-corpus explode-equality gate, evidence in the
    #: fast-cache slice report).
    mmh3_tables: ClassVar[dict[str, str]] = {
        # Whole-corpus content pins harvested 2026-12-03 from the real
        # Parquet cache (the shipped WorldTrace harvest tool, mmh3 face;
        # digests cross-checked by the streaming pin guard).  Trajectory
        # re-pinned the same day against the frozen list-form artifact of
        # the #8 fast build (the point-grained form was the pre-#8 storage
        # law; content identity across the change is machine-proven
        # row-by-row against the golden point-grained file by the shipped
        # WorldTrace full-corpus explode-equality gate; the meta pin is
        # untouched: the codec/rechunk-invariance of the digest is proven by
        # reproducing it on the zstd-rebuilt meta table).
        # The PENDING_HARVEST machinery (see _require_content_pinned) stays
        # for any future harvest: while a marker is present, only the
        # digest-pinned download + cache build stay available and every
        # serving face refuses.
        "trajectory": "6bd3767deb6030d79b0b3e2b2430b49d",
        "meta": "c244c5f7d31bcdd705cc4cf138fbf0e5",
    }
    raw_files: ClassVar[dict[str, str]] = {
        "trajectory": "Trajectory.zip",
        "meta": "Meta.zip",
    }
    raw_sizes: ClassVar[dict[str, int]] = {
        "trajectory": 27166178373,
        "meta": 7800430228,
    }
    raw_sha256: ClassVar[dict[str, str]] = {
        # Cross-hub verified 2026-12-02: the HuggingFace file API (LFS oid)
        # and the ModelScope file-tree API publish identical SHA-256 values.
        "trajectory": "3233f26eb87f6ba88f622224cb93b64bbe48bcbfcf8b57a2035ea016f2fe7693",
        "meta": "220ead3b4eabe233163ffed9270c56db29972d5eeac0e01c64421a6ab8b3cf14",
    }
    dataset_name: str = WORLDTRACE
    # Base-class fields are display-only on the multi-file face (the per-file
    # raw_sizes / raw_sha256 above are what validation uses): size = the two
    # archives' byte counts summed; sha256_original = the primary archive's.
    size: int = 34966608601
    sha256_original: str = (
        "3233f26eb87f6ba88f622224cb93b64bbe48bcbfcf8b57a2035ea016f2fe7693"
    )
    hf: HubFile = HubFile(
        repo_id="OpenTrace/WorldTrace",
        filename="Trajectory.zip",
        # repo head observed through the hf-mirror API 2026-12-02
        revision="8fb49c023b8a2571d4cbec07681e069477743eb5",
    )
    ms: HubFile = HubFile(
        repo_id="OpenTrace/WorldTrace",
        filename="Trajectory.zip",
        # per-file Revision of Trajectory.zip / Meta.zip from the ModelScope
        # tree API, 2026-12-02
        revision="608bccc3ecf1219fe7bccb040cfc90c030054d17",
    )

    # ------------------------------------------------------------------
    # raw-face validation / download (per file, directory-style raw path)
    # ------------------------------------------------------------------

    def _raw_file_path(self, table: str) -> str:
        return os.path.join(self.path, self.raw_files[table])

    def _check_raw_file(self, table: str, path: str) -> bool:
        hasher = Hasher(hasher_type="sha256")
        if not os.path.isfile(path):
            return False
        if os.path.getsize(path) != self.raw_sizes[table]:
            warnings.warn(
                f"[Validating datasets] Size of {self.raw_files[table]} is invalid."
            )
            return False
        if hasher.digest_file(path) != self.raw_sha256[table]:
            warnings.warn(
                f"[Validating datasets] SHA-256 check failed on "
                f"{self.raw_files[table]}."
            )
            return False
        return True

    def check_original_dataset(self, path: str) -> bool:
        return all(
            self._check_raw_file(name, os.path.join(path, self.raw_files[name]))
            for name in self.TABLES
        )

    def download(self, source: str | None = None) -> str:
        if self.check_original_dataset(self.path):
            return self.path

        resolved = resolve_source(source)
        hub_file = self.hf if resolved == HUGGINGFACE else self.ms
        os.makedirs(self.path, exist_ok=True)
        for name in self.TABLES:
            target = os.path.join(self.path, self.raw_files[name])
            file_hub = replace(hub_file, filename=self.raw_files[name])
            try:
                download_hub_file(file_hub, resolved, target)
            except Exception as e:
                remove_path(self.path)
                raise RuntimeError(
                    build_download_error_message(
                        resolved, file_hub, self.raw_sha256[name], error=e
                    )
                ) from e
            if not self._check_raw_file(name, target):
                remove_path(self.path)
                raise RuntimeError(
                    build_download_error_message(
                        resolved, file_hub, self.raw_sha256[name]
                    )
                )
        logger.info(f"Dataset has been downloaded as {self.path}")
        return self.path

    # ------------------------------------------------------------------
    # cache: segmented parallel archives -> Parquet (entry order = row order)
    # ------------------------------------------------------------------

    def _unpinned_tables(self) -> list[str]:
        """Tables whose whole-table mmh3 pin is still the harvest marker."""
        return [
            name for name, pin in self.mmh3_tables.items() if pin == PENDING_HARVEST
        ]

    def _require_content_pinned(self, action: str) -> None:
        """Refuse to serve cached content while any mmh3 pin is unpinned.

        A :data:`PENDING_HARVEST` pin means the Parquet cache carries no
        content digest (structural sidecar checks alone), so no serving
        face may accept it: the raise names the shipped harvest tool and
        the exact attribute to pin.  ``download`` and ``cache`` are NOT
        gated — the raw archives are fully SHA-256 pinned and the cache
        build is the harvest path that produces the digests.
        """
        pending = self._unpinned_tables()
        if not pending:
            return
        raise RuntimeError(
            f"{self.dataset_name}: refusing to {action} — the whole-table "
            f"mmh3 pins of {tuple(pending)} are {PENDING_HARVEST}, so the "
            "cached tables carry no content digest. Build the cache (it is "
            "not gated) and harvest the digests on a corpus-sized machine "
            "with the WorldTrace verification tool: "
            f"`python worldtrace_harvest.py mmh3 --cache-dir {self._cache_dir}` "
            "prints the replacement lines for WorldTraceDataset.mmh3_tables; "
            f"real hex digests retire the {PENDING_HARVEST} sentinels."
        )

    def load(
        self,
        return_as: str = "pl",
        table: str | None = None,
        original_dataset_path: str | None = None,
        unsafe: bool = False,
        source: str | None = None,
        n_rows: int | None = None,
    ) -> pl.DataFrame | pa.Table:
        """Serve one cached table — only once every mmh3 pin is a real digest.

        Raises :class:`RuntimeError` while any pin is :data:`PENDING_HARVEST`
        (see :meth:`_require_content_pinned`).  The refusal is raised at the
        entry, before any download or cache read, and the base-class
        ``unsafe`` bypass does not lift it: for this corpus a missing pin is
        a contract state, not a content mismatch worth bypassing.
        """
        self._require_content_pinned("serve dataset content")
        return super().load(
            return_as=return_as,
            table=table,
            original_dataset_path=original_dataset_path,
            unsafe=unsafe,
            source=source,
            n_rows=n_rows,
        )

    def _validate_table(self, name: str, table: pa.Table) -> bool:
        if self.mmh3_tables[name] == PENDING_HARVEST:
            # Deliberately not a bool here: returning True would serve
            # unpinned content and returning False would make the base
            # load() silently delete a corpus-scale cache and rebuild it,
            # still unpinned.  The gate raises with the harvest procedure.
            self._require_content_pinned(f"validate cached table {name!r}")
        return super()._validate_table(name, table)

    def _validate_cache(self) -> bool:
        if not all(os.path.isfile(self.table_path(n)) for n in self.TABLES):
            return False
        sidecar = self._read_sidecar()
        if sidecar is None:
            return False
        if self.mmh3_tables[self.primary_table] == PENDING_HARVEST:
            for name in self.TABLES:
                num_rows = pq.ParquetFile(self.table_path(name)).metadata.num_rows
                num_columns = pq.ParquetFile(self.table_path(name)).metadata.num_columns
                info = sidecar["tables"].get(name)
                if (
                    info is None
                    or info["num_rows"] != num_rows
                    or info["num_columns"] != num_columns
                ):
                    return False
            return True
        return super()._validate_cache()

    def cache(self) -> None:
        """Build both archives into the Parquet cache (entry order = row order).

        Builds even while pins are :data:`PENDING_HARVEST` — this is the
        harvest path itself — but says out loud that the product carries no
        content digest yet and :meth:`load` will refuse it until the harvest
        replaces the sentinels.
        """
        pending = self._unpinned_tables()
        if pending:
            logger.warning(
                f"[Building cache] {self.dataset_name}: whole-table mmh3 "
                f"pins of {tuple(pending)} are {PENDING_HARVEST} — the cache "
                "is built from the SHA-256-pinned archives but carries no "
                "content digest yet; load() will refuse it until "
                "worldtrace_harvest.py mmh3 prints the real pins."
            )
        workers = resolve_build_workers()
        parent = os.path.dirname(self._cache_dir) or "."
        os.makedirs(parent, exist_ok=True)
        row_counts: dict[str, int] = {}
        with self._build_lock():
            staging = self._staging_dir()
            remove_path(staging)  # leftovers from an earlier crash of this build
            try:
                os.makedirs(staging)
                for name in self.TABLES:
                    out_path = os.path.join(
                        staging, os.path.basename(self.table_path(name))
                    )
                    stats = stream_table(
                        name, self._raw_file_path(name), out_path, workers
                    )
                    fsync_file(out_path)
                    row_counts[name] = stats["members"]
                    wall = max(stats["wall_s"], 1e-9)
                    logger.info(
                        f"[Building cache] {self.dataset_name}/{name}: "
                        f"{stats['members']} rows / {stats['points']} units "
                        f"from {stats['raw'] / 2**20:.1f} MiB corpus in "
                        f"{stats['wall_s']:.1f} s "
                        f"({stats['raw'] / 2**20 / wall:.1f} MiB/s, "
                        f"{stats['tasks']} tasks, {workers} worker(s), "
                        f"{stats['row_groups']} row group(s))"
                    )
                meta = {
                    "dataset_name": self.dataset_name,
                    "format_version": 1,
                    "tables": {
                        name: {
                            "num_rows": rows,
                            "num_columns": len(TABLE_BUILDERS[name][0].names),
                        }
                        for name, rows in row_counts.items()
                    },
                }
                sidecar = os.path.join(staging, os.path.basename(self.meta_path))
                with open(sidecar, "wb") as f:
                    f.write(orjson.dumps(meta, option=orjson.OPT_SORT_KEYS))
                fsync_file(sidecar)
                fsync_dir(staging)
                self._publish_cache_dir(staging)
            except Exception:
                remove_path(staging)
                raise
        logger.info(
            f"cached tables -> {self._cache_dir} "
            f"({', '.join(f'{n}: {r} rows' for n, r in row_counts.items())})"
        )
