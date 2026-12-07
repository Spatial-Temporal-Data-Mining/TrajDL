# Copyright 2024 All authors of TrajDL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared core of the open-source dataset configurations.

Holds the :class:`OpenSourceDataset` ABC — the hub-only download / size +
SHA-256 original validation / mmh3-pinned Parquet cache contract — plus its
private cached-read helper. Per-dataset-family configs live in the sibling
``conf_*.py`` modules (Gowalla / Porto / Foursquare / UniTE), and
``conf.py`` is the thin re-export shim that keeps
``from trajdl.datasets.open_source.conf import X`` call sites unchanged.

Cache publication is atomic: a build writes its complete table set plus the
sidecar into a staging directory on the same filesystem, fsyncs it, and only
then swaps it into place, while a per-dataset build lock (``fcntl.flock`` on
a lockfile beside the cache dir) serializes concurrent rebuilds. A crash
between the temp write and the swap therefore leaves the live cache exactly
as it was — no half-written Parquet file is ever visible under the cache
root. Where ``fcntl`` is unavailable (non-POSIX runtimes) the lock is a
documented no-op.
"""

import logging
import os
import threading
import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import ClassVar, Final, Iterator, Sequence

try:  # POSIX advisory locking; absent on Windows/Pyodide (see _build_lock)
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import orjson
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from ...config import CACHE_DATASET_DIR
from .hasher import Hasher
from .hub import (
    HUGGINGFACE,
    HubFile,
    build_download_error_message,
    download_hub_file,
    resolve_source,
)
from .utils import remove_path

logger = logging.getLogger(__name__)

#: Lock paths held by the current thread (re-entrance guard: ``load()`` takes
#: the build lock and the subclass ``cache()`` it calls re-enters through
#: :meth:`OpenSourceDataset._write_cache`; a second ``flock`` on a new fd for
#: the same file in the same process would deadlock, so the inner frame of a
#: thread that already holds the lock is a no-op).
_held_build_locks = threading.local()


def fsync_file(path: str) -> None:
    """fsync a file's contents so a crash cannot leave it truncated."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: str) -> None:
    """fsync a directory so renames/creations inside it are durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


#: Target size of one Parquet row group in ARROW (in-memory) bytes.  The
#: WorldTrace perf spike (P1 parquet bench, 71.6 M points) measured row-group
#: size as size-neutral (±0.03%) but a direct driver of cold-prefix latency
#: (77 ms first row group at 50 MB vs 342 ms at 256 MB) — 50 MB-class row
#: groups are the house configuration for every hub cache.
ROW_GROUP_TARGET_BYTES: Final[int] = 50 << 20


def _leaf_field_paths(
    field: pa.Field, prefix: str | None = None, under_list: bool = False
) -> Iterator[tuple[str, pa.DataType, bool]]:
    """Yield ``(parquet leaf path, leaf type, under_list)`` for every leaf.

    Leaf paths are the dot-joined column paths ``pq.write_table`` expects for
    per-column write options (measured trap in the perf spike: nested leaves
    sit one level deeper than intuition suggests — a list of fixed-size lists
    of doubles ends in ``col.list.element.list.element``, with the path using
    each child field's actual name).

    ``under_list`` records the leaf's codec-relevant shape: ``True`` when any
    LIST-annotated ancestor (list / large_list / fixed_size_list, at any
    depth, list-of-list included) sits between the column and the leaf — a
    struct between the list and the leaf keeps it under the list.  This is a
    pure function of the Arrow type structure: no dataset, no measurement,
    no human in the loop.
    """
    path = field.name if prefix is None else f"{prefix}.{field.name}"
    typ = field.type
    # LIST-annotated groups get FIXED segment names in the flattened Parquet
    # schema — "list" then "element" — regardless of the Arrow child field's
    # own name (measured: an Arrow field named "item" still lands on
    # "col.list.element", and a per-column option keyed by the Arrow name
    # silently no-ops).  Struct children keep their real names.
    if (
        pa.types.is_list(typ)
        or pa.types.is_large_list(typ)
        or pa.types.is_fixed_size_list(typ)
    ):
        yield from _leaf_field_paths(
            pa.field("element", typ.value_field.type), f"{path}.list", True
        )
    elif pa.types.is_struct(typ):
        for i in range(typ.num_fields):
            yield from _leaf_field_paths(typ.field(i), path, under_list)
    else:
        yield path, typ, under_list


def leaf_codec_paths(schema: pa.Schema) -> tuple[list[str], list[str]]:
    """Shape dispatch as a pure function of an Arrow schema.

    Returns ``(dictionary_paths, bss_paths)`` — the per-leaf Parquet option
    lists the ruling assigns to ``schema``: a floating-point leaf under a
    LIST gets dictionary pages, a SCALAR floating-point leaf gets
    BYTE_STREAM_SPLIT, string/binary leaves get dictionary pages, and every
    leaf lands in at most one of the two lists (the arms are exclusive by
    construction — a dictionary on a leaf silently disables
    BYTE_STREAM_SPLIT, spike trap).  The full law text lives on
    :func:`parquet_write_options`.

    This is the single dispatch door shared by the whole-table writer face
    (:func:`parquet_write_options`) and the streamed corpus-sized build of
    the module that owns its own row-group caps, so the hub-cache codec law
    has exactly one implementation; row-group sizing and compression stay
    per-face decisions of the callers.
    """
    dictionary_paths: list[str] = []
    bss_paths: list[str] = []
    for field in schema:
        for path, leaf_type, under_list in _leaf_field_paths(field):
            if pa.types.is_floating(leaf_type):
                # shape dispatch: under a list → dictionary, scalar → BSS;
                # the two arms are exclusive (spike trap: a dictionary on a
                # leaf silently disables BYTE_STREAM_SPLIT).
                (dictionary_paths if under_list else bss_paths).append(path)
            elif (
                pa.types.is_string(leaf_type)
                or pa.types.is_large_string(leaf_type)
                or pa.types.is_binary(leaf_type)
                or pa.types.is_large_binary(leaf_type)
            ):
                dictionary_paths.append(path)
    return dictionary_paths, bss_paths


def parquet_write_options(table: pa.Table) -> dict:
    """House Parquet write options for one cached table.

    The owner's shape-dispatch ruling (2026-12-04) replaces the
    flat "BYTE_STREAM_SPLIT on every float" rule with one
    uniform SHAPE rule — still zero dataset names, and the mapping
    shape → codec is a pure function of the Arrow type structure, so any
    future dataset gets its codecs deterministically from its schema (the
    dispatch itself lives in :func:`leaf_codec_paths`, the one door shared
    with the streamed corpus-sized build faces):

    - ``zstd`` compression everywhere (unchanged);
    - a floating-point leaf that sits under a LIST (any list / large_list /
      fixed_size_list ancestor, list-of-list included) gets DICTIONARY
      encoding and NOT BYTE_STREAM_SPLIT — the #12 rebuild wave measured
      that on list-nested coordinate doubles the dictionary pages beat
      BYTE_STREAM_SPLIT (road-network-matched coordinates repeat
      bitwise);
    - a SCALAR floating-point leaf (direct column, no list ancestor) keeps
      BYTE_STREAM_SPLIT — the face every scalar-float hub table shipped with
      under the flat law (the dispatch re-measured those rebuilds as
      byte-identical);
    - string/binary leaves keep dictionary pages (unchanged);
    - dictionary and BYTE_STREAM_SPLIT are mutually exclusive per leaf by
      construction — a dictionary on a leaf silently disables
      BYTE_STREAM_SPLIT (spike trap), and every leaf lands in exactly one
      of the two lists here;
    - row groups sized to :data:`ROW_GROUP_TARGET_BYTES` of Arrow bytes,
      computed from the table's own ``nbytes`` so the 50 MB-class target
      holds for narrow check-in tables and list-column trajectory tables
      alike.

    For a schema with no list-nested float leaf the dispatched option sets
    are literally identical to the flat law's, so such tables are untouched
    by the dispatch (machine-pinned, same as the dispatch truth table, in
    the write-options teeth).

    The mmh3 content digest hashes logical content (schema/rows/nulls), not
    Parquet bytes, so this configuration is codec-immune: switching it never
    moves a pin (spike P2, re-proved per table in the #12 rebuild wave).
    """
    dictionary_paths, bss_paths = leaf_codec_paths(table.schema)
    n = table.num_rows
    if n > 0:
        bytes_per_row = table.nbytes / n
        row_group_size = max(1, round(ROW_GROUP_TARGET_BYTES / bytes_per_row))
        row_group_size = min(row_group_size, n)
    else:
        row_group_size = 1
    return {
        "compression": "zstd",
        "use_dictionary": dictionary_paths or False,
        "use_byte_stream_split": bss_paths or False,
        "row_group_size": row_group_size,
    }


def _descendant_null_counts(arr: pa.Array | pa.ChunkedArray) -> dict[int, int]:
    """Null counts per nesting level of ``arr`` (level 0 = this column).

    Walking a list column with :meth:`ListArray.flatten` sees the values
    regardless of parent validity, so a null nested anywhere — list slot,
    fixed-size element, leaf — is counted at its own level.
    """
    out: dict[int, int] = {}
    if isinstance(arr, pa.ChunkedArray):
        for chunk in arr.chunks:
            for level, count in _descendant_null_counts(chunk).items():
                out[level] = out.get(level, 0) + count
        return out
    out[0] = out.get(0, 0) + arr.null_count
    if (
        pa.types.is_list(arr.type)
        or pa.types.is_large_list(arr.type)
        or pa.types.is_fixed_size_list(arr.type)
    ):
        flat = arr.flatten()
        if len(flat):
            for level, count in _descendant_null_counts(flat).items():
                out[level + 1] = out.get(level + 1, 0) + count
    elif pa.types.is_struct(arr.type):
        for i in range(arr.type.num_fields):
            for level, count in _descendant_null_counts(arr.field(i)).items():
                out[level + 1] = out.get(level + 1, 0) + count
    return out


def _with_non_nullable(field: pa.Field) -> pa.Field:
    """Return ``field`` non-nullable with every descendant field non-nullable.

    The non-nullable invariant is enforced for the whole column subtree (the
    Porto-ised WorldTrace precedent: flags hang on the inner list elements
    too), so a stray null at ANY nesting level dies at the writer.
    """

    def _pin(t: pa.DataType) -> pa.DataType:
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            inner = _with_non_nullable(t.value_field)
            new = pa.list_(inner) if pa.types.is_list(t) else pa.large_list(inner)
            return new
        if pa.types.is_fixed_size_list(t):
            return pa.list_(_with_non_nullable(t.value_field), t.list_size)
        if pa.types.is_struct(t):
            return pa.struct(
                [_with_non_nullable(t.field(i)) for i in range(t.num_fields)]
            )
        return t

    return pa.field(
        field.name, _pin(field.type), nullable=False, metadata=field.metadata
    )


def pin_zero_null_flags(
    table: pa.Table, columns: Sequence[str], *, where: str
) -> pa.Table:
    """Machine-check the measured zero-null invariant and flip the Parquet flags.

    User ruling D2 (2026-12-03): every hub-cache column measured null-free at
    *every* nesting level is declared ``nullable=False``, turning the
    measurement into a writer-enforced invariant — a future corpus that grows
    a null in such a column dies here instead of silently drifting the cache.
    ``columns`` names the columns whose zero-null invariant this cache
    contract declares; any of them carrying a null at any level raises with
    the measured counts (genuinely nullable columns are simply not listed and
    keep ``nullable=True`` with their measured null counts documented in the
    dataset module).

    Flipping a flag changes ``str(schema)``, and the mmh3 stable digest hashes
    the schema string — so every table processed by this helper re-pins by
    construction (that is the D2 ruling's accepted cost, not an accident).
    """
    missing = [c for c in columns if c not in table.column_names]
    if missing:
        raise ValueError(
            f"{where}: pin_zero_null_flags asked for unknown columns {missing}; "
            f"table columns are {table.column_names}"
        )
    fields = []
    for field in table.schema:
        if field.name in columns:
            counts = _descendant_null_counts(table.column(field.name))
            if any(counts.values()):
                raise ValueError(
                    f"{where}: column {field.name!r} carries nulls {counts} "
                    f"(level 0 = top level, deeper levels via list/struct "
                    f"flattening), but this cache declares it a zero-null "
                    f"non-nullable column; refusing to write a cache that "
                    f"violates its own schema contract"
                )
            fields.append(_with_non_nullable(field))
        else:
            fields.append(field)
    return table.cast(pa.schema(fields, metadata=table.schema.metadata))


def _read_parquet_table(tpath: str, n_rows: int | None) -> tuple[pa.Table, bool]:
    """Read one cached Parquet table, optionally truncated to its first rows.

    A full read (``n_rows is None`` or ``n_rows`` >= the footer row count)
    delegates to :func:`pyarrow.parquet.read_table`, identical to the historic
    behavior. A truncated read accumulates ``iter_batches()`` batches sliced
    to exactly ``n_rows`` rows, so peak memory stays proportional to the
    prefix instead of the whole table.

    Parameters
    ----------
    tpath : str
        Path of the cached Parquet file.
    n_rows : Optional[int]
        Maximum number of leading rows to read (row-group order = artifact
        write order, so the prefix is deterministic); ``None`` reads all rows.

    Returns
    -------
    tuple[pa.Table, bool]
        The table, plus whether it was truncated (``True`` means fewer rows
        than the file holds).

    Raises
    ------
    ValueError
        If ``n_rows`` is not a positive integer.
    """
    if n_rows is not None and n_rows <= 0:
        raise ValueError(f"n_rows must be a positive integer or None, got {n_rows}")
    pf = pq.ParquetFile(tpath)
    total = pf.metadata.num_rows
    if n_rows is None or n_rows >= total:
        return pq.read_table(tpath), False
    batches = []
    remaining = n_rows
    for batch in pf.iter_batches():
        if batch.num_rows > remaining:
            batch = batch.slice(0, remaining)
        batches.append(batch)
        remaining -= batch.num_rows
        if remaining == 0:
            break
    logger.warning(
        f"load(n_rows={n_rows}) returned a truncated view of {tpath} "
        f"({total} rows on disk): the whole-table stable-hash check is "
        f"skipped for truncated reads."
    )
    return pa.Table.from_batches(batches, schema=pf.schema_arrow), True


@dataclass
class OpenSourceDataset(ABC):
    """Base class for open-source datasets.

    Provides functionality for downloading from dataset hubs, validating, and
    loading datasets. The download source is HuggingFace or ModelScope-CN
    (hub-only distribution, no fallback to original URLs).

    Attributes
    ----------
    dataset_name : str
        The name of the dataset.
    size : int
        The expected size of the dataset.
    sha256_original : str
        The expected SHA-256 hash of the original dataset.
    TABLES : Tuple[str, ...]
        Ordered names of the tables this dataset provides; the first entry is
        the primary table (returned by ``load()`` when ``table=None``).
        Multi-table datasets (e.g. UniTE) declare every table here.
    mmh3_tables : Dict[str, str]
        Expected MMH3 stable hash of every cached table, keyed by table name.
        Pins live in code (never in the sidecar) so that a tampered cache
        cannot re-validate itself by rewriting its metadata.
    hf : HubFile
        File position on HuggingFace (repo_id / filename / revision).
    ms : HubFile
        File position on ModelScope-CN (repo_id / filename / revision).

    Methods
    -------
    check_original_dataset(path: str) -> bool
        Validates the downloaded dataset.
    download(source: Optional[str] = None) -> str
        Downloads the dataset from the hub if it does not exist or is invalid.
    load_cache(table: pa.Table, return_as: str = "pl") -> Union[pl.DataFrame, pa.Table]
        Loads the cached dataset in the specified format.
    load(return_as: str = "pl", table: Optional[str] = None, original_dataset_path: Optional[str] = None, unsafe: bool = False, source: Optional[str] = None, n_rows: Optional[int] = None) -> Union[pl.DataFrame, pa.Table]
        Loads one table of the dataset, attempting to use the cache first.
    cache()
        Abstract method to be implemented by subclasses for caching behavior.
    set_path(path: str) -> None
        Set the original dataset path.
    """

    TABLES: ClassVar[tuple[str, ...]] = ()

    dataset_name: str
    size: int
    sha256_original: str
    mmh3_tables: ClassVar[dict[str, str]] = {}
    hf: HubFile
    ms: HubFile

    def __post_init__(self):
        if not self.TABLES:
            raise ValueError(
                f"{type(self).__name__} must declare TABLES (ordered table names, primary first)"
            )
        if set(self.mmh3_tables) != set(self.TABLES):
            raise ValueError(
                f"{type(self).__name__}: mmh3_tables keys {sorted(self.mmh3_tables)} "
                f"must match TABLES {list(self.TABLES)}"
            )
        self._path = os.path.join(CACHE_DATASET_DIR, self.dataset_name)
        self._cache_dir = os.path.join(CACHE_DATASET_DIR, f"cache_{self.dataset_name}")

    @property
    def path(self) -> str:
        """Return the path to the downloaded dataset file."""
        return self._path

    @property
    def primary_table(self) -> str:
        """Return the name of the primary table (the default ``load()`` target)."""
        return self.TABLES[0]

    @property
    def cache_dir(self) -> str:
        """Return the directory holding this dataset's cached tables."""
        return self._cache_dir

    def table_path(self, name: str) -> str:
        """Return the path of one cached table's Parquet file."""
        if name not in self.TABLES:
            raise ValueError(
                f"unknown table {name!r} for {self.dataset_name}; available: {list(self.TABLES)}"
            )
        return os.path.join(self._cache_dir, f"{name}.parquet")

    @property
    def meta_path(self) -> str:
        """Return the path to the sidecar metadata file."""
        return os.path.join(self._cache_dir, "meta.json")

    def _write_sidecar(
        self, tables: dict[str, pa.Table], path: str | None = None
    ) -> None:
        """Write informational sidecar metadata alongside the cached tables.

        The sidecar is for humans and debugging only (row/column counts per
        table). It deliberately contains no hashes: integrity comes from the
        code-pinned ``mmh3_tables``, which a tampered cache cannot rewrite.

        ``path`` defaults to :attr:`meta_path`; staging builds pass a path
        inside their staging directory so the sidecar publishes atomically
        with the tables it describes.
        """
        meta = {
            "dataset_name": self.dataset_name,
            "format_version": 1,
            "tables": {
                name: {"num_rows": t.num_rows, "num_columns": t.num_columns}
                for name, t in tables.items()
            },
        }
        target = self.meta_path if path is None else path
        with open(target, "wb") as f:
            f.write(orjson.dumps(meta, option=orjson.OPT_SORT_KEYS))

    def _read_sidecar(self) -> dict | None:
        """Read the sidecar metadata file if it exists.

        Returns
        -------
        Optional[dict]
            The parsed metadata dict, or None if the file does not exist
            or is malformed.
        """
        if not os.path.isfile(self.meta_path):
            return None
        try:
            with open(self.meta_path, "rb") as f:
                return orjson.loads(f.read())
        except (orjson.JSONDecodeError, OSError):
            return None

    def _validate_table(self, name: str, table: pa.Table) -> bool:
        """Validate one cached table against its code-pinned stable hash."""
        hasher = Hasher(hasher_type="mmh3")
        return hasher.digest_arrow_stable(table) == self.mmh3_tables[name]

    def _validate_cache(self) -> bool:
        """Validate every table of the cache against the code-pinned hashes.

        The sidecar is never consulted for validation: it is informational
        only, so tampering with the cache plus rewriting the sidecar cannot
        produce a valid state (the pins live in code).
        """
        for name in self.TABLES:
            tpath = self.table_path(name)
            if not os.path.isfile(tpath):
                return False
            table = pq.read_table(tpath)
            if not self._validate_table(name, table):
                return False
        return True

    # -- build lock + atomic publication ---------------------------------

    def _lock_path(self) -> str:
        """Return the path of this dataset's build-lock file.

        The lockfile lives beside (not inside) the cache directory, so it
        survives cache removal and never appears in a cache directory
        listing.  Its parent is the same directory that holds ``cache_dir``,
        which keeps the lock on the same filesystem as the cache.
        """
        parent = os.path.dirname(self._cache_dir) or "."
        return os.path.join(parent, f".{os.path.basename(self._cache_dir)}.build.lock")

    def _staging_dir(self) -> str:
        """Return a fresh staging directory on the cache filesystem.

        The staging directory is a sibling of ``cache_dir`` (same filesystem,
        so the publish renames are atomic), hidden (dot-prefixed) and unique
        per process and thread, and is created by the caller.
        """
        parent = os.path.dirname(self._cache_dir) or "."
        return os.path.join(
            parent,
            f".staging-{os.path.basename(self._cache_dir)}-{os.getpid()}-{threading.get_ident()}",
        )

    @contextmanager
    def _build_lock(self):
        """Serialize cache builds of this dataset across processes.

        ``fcntl.flock`` (stdlib, advisory, per-dataset) is taken on
        :meth:`_lock_path` for the duration of the block.  Re-entrant for the
        current thread (``load()`` -> ``cache()`` nests), a no-op where
        ``fcntl`` is unavailable (non-POSIX runtimes), and never blocks the
        read-only serving path — only rebuilds take this lock.
        """
        path = self._lock_path()
        held = getattr(_held_build_locks, "paths", None)
        if held is None:
            held = _held_build_locks.paths = set()
        if path in held:
            yield
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        handle = None
        try:
            if fcntl is not None:
                handle = open(path, "a")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            held.add(path)
            yield
        finally:
            held.discard(path)
            if handle is not None:
                handle.close()

    def _publish_cache_dir(self, staging_dir: str) -> None:
        """Swap a fully written staging directory into the live cache position.

        Two same-filesystem renames make the live directory flip from the old
        complete set to the new complete set in one step (with a microsecond
        gap where the directory is momentarily absent — a concurrent reader
        then treats the cache as missing and joins the build lock instead of
        opening half-written files).  On a failed swap the previous directory
        is restored, so the live cache is either the old or the new complete
        set, never a mixture or a half-written state.

        Called with :meth:`_build_lock` held: every other builder is blocked
        or dead, so any surviving ``<cache>.previous-*`` sibling can only be
        wreckage of an aborted swap and is swept before the new swap starts.
        """
        live = self._cache_dir
        parent = os.path.dirname(live) or "."
        stale_prefix = f"{os.path.basename(live)}.previous-"
        try:
            siblings = os.listdir(parent)
        except OSError:  # pragma: no cover - parent vanished mid-build
            siblings = []
        for name in siblings:
            if name.startswith(stale_prefix):
                remove_path(os.path.join(parent, name))
        previous = f"{live}.previous-{os.getpid()}-{threading.get_ident()}"
        renamed_old = False
        if os.path.isdir(live):
            os.rename(live, previous)
            renamed_old = True
        try:
            os.rename(staging_dir, live)
        except OSError:
            if renamed_old:
                os.rename(previous, live)
            raise
        if renamed_old:
            remove_path(previous)
        fsync_dir(os.path.dirname(live) or ".")

    def set_path(self, path: str) -> None:
        """Set the path of the original dataset

        If user specifies the path of the original dataset, this path will be saved into this dataset object.

        Parameters
        ----------
        path: str
            The path of the original dataset, like `~/Downloads/loc-gowalla_totalCheckins.txt.gz`
        """
        self._path = path

    def check_original_dataset(self, path: str) -> bool:
        """Check if the original dataset is valid.

        Parameters
        ----------
        path : str
            The path to the dataset to validate.

        Returns
        -------
        bool
            True if the dataset is valid, False otherwise.
        """
        hasher = Hasher(hasher_type="sha256")
        if os.path.exists(path):
            if os.path.getsize(path) != self.size:
                warnings.warn("[Validating datasets] Size of the dataset is invalid.")
                return False
            elif hasher.digest_file(path) != self.sha256_original:
                warnings.warn("[Validating datasets] SHA-256 check failed.")
                return False
            else:
                return True
        else:
            return False

    def download(self, source: str | None = None) -> str:
        """Download the dataset from the configured hub.

        The dataset is downloaded to ``CACHE_DATASET_DIR`` and validated by
        size and SHA-256. A failed download or validation raises an error with
        recovery hints; no fallback to another source is attempted.

        Parameters
        ----------
        source : str, optional
            ``"huggingface"`` or ``"modelscope"``. Defaults to the
            ``TRAJDL_DATASET_SOURCE`` env var, then ``"huggingface"``.

        Returns
        -------
        str
            The path to the downloaded dataset.

        Raises
        ------
        ValueError
            If ``source`` is not a valid source name.
        RuntimeError
            If the download or the SHA-256 validation fails.
        """
        if self.check_original_dataset(self.path):
            return self.path

        resolved = resolve_source(source)
        hub_file = self.hf if resolved == HUGGINGFACE else self.ms

        try:
            download_hub_file(hub_file, resolved, self.path)
        except ImportError:
            remove_path(self.path)
            raise
        except Exception as e:
            remove_path(self.path)
            raise RuntimeError(
                build_download_error_message(
                    resolved, hub_file, self.sha256_original, error=e
                )
            ) from e

        if not self.check_original_dataset(self.path):
            hasher = Hasher(hasher_type="sha256")
            actual = (
                hasher.digest_file(self.path) if os.path.exists(self.path) else None
            )
            remove_path(self.path)
            raise RuntimeError(
                build_download_error_message(
                    resolved, hub_file, self.sha256_original, actual_sha256=actual
                )
            )

        logger.info(f"Dataset has been downloaded as {self.path}")
        return self.path

    def load_cache(
        self, table: pa.Table, return_as: str = "pl"
    ) -> pl.DataFrame | pa.Table:
        """Load the cache in the specified format.

        Parameters
        ----------
        table : pa.Table
            The Arrow table to load.
        return_as : str, optional
            The format to return the table in ('pl' for Polars, or 'pa' for PyArrow).

        Returns
        -------
        Union[pl.DataFrame, pa.Table]
            The loaded table in the specified format.

        Raises
        ------
        ValueError
            If the specified return format is unsupported.
        """
        if return_as == "pl":
            return pl.from_arrow(table)
        elif return_as == "pa":
            return table
        else:
            raise ValueError("return_as only supports {'pl', 'pa'}")

    def load(
        self,
        return_as: str = "pl",
        table: str | None = None,
        original_dataset_path: str | None = None,
        unsafe: bool = False,
        source: str | None = None,
        n_rows: int | None = None,
    ) -> pl.DataFrame | pa.Table:
        """Load one table of the dataset, checking the cache first.

        If no valid cached data exists, it attempts to load the original dataset from `original_dataset_path`
        or download the original dataset from the hub, cache it, and then load the data.

        Parameters
        ----------
        return_as : str, optional
            The format to return (default is 'pl').
        table : Optional[str], optional
            The name of the table to load (default is None, meaning the
            primary table). Multi-table datasets (e.g. UniTE) expose their
            auxiliary tables through this parameter.
        original_dataset_path: Optional[str], optional
            The path of the original dataset downloaded by user (default is None).
        unsafe: bool, optional
            Do not check mmh3 of cache dataset (default is False).
        source: Optional[str], optional
            ``"huggingface"`` or ``"modelscope"``; only effective when a
            download is needed. Defaults to the ``TRAJDL_DATASET_SOURCE`` env
            var, then ``"huggingface"``.
        n_rows: Optional[int], optional
            Return only the first ``n_rows`` rows of the cached table
            (default is None, meaning all rows). The prefix follows the
            Parquet row-group order = artifact write order, so it is
            deterministic. Truncated reads skip the whole-table mmh3
            stable-hash check (the pin is meaningless for a prefix) and log
            one warning; ``n_rows`` >= the table's row count is equivalent
            to a full read and validates normally. Useful on memory-capped
            machines: only the needed row groups are decoded.

        Returns
        -------
        Union[pl.DataFrame, pa.Table]
            The loaded table in the specified format.

        Raises
        ------
        ValueError
            If ``n_rows`` is not a positive integer.
        """
        if n_rows is not None and n_rows <= 0:
            raise ValueError(f"n_rows must be a positive integer or None, got {n_rows}")
        name = self.primary_table if table is None else table
        tpath = self.table_path(name)
        logger.info(f"load dataset: {self.dataset_name} ({name})")
        if os.path.isfile(tpath):
            table, truncated = _read_parquet_table(tpath, n_rows)
            if unsafe or truncated or self._validate_table(name, table):
                return self.load_cache(table, return_as=return_as)

        with self._build_lock():
            # Another process that won the lock may have finished the very
            # rebuild this call was about to start: re-serve from the freshly
            # published cache instead of downloading / rebuilding twice.
            if os.path.isfile(tpath):
                table, truncated = _read_parquet_table(tpath, n_rows)
                if unsafe or truncated or self._validate_table(name, table):
                    return self.load_cache(table, return_as=return_as)
            return self._rebuild_and_load(
                name,
                tpath,
                n_rows,
                return_as=return_as,
                original_dataset_path=original_dataset_path,
                source=source,
            )

    def _rebuild_and_load(
        self,
        name: str,
        tpath: str,
        n_rows: int | None,
        return_as: str = "pl",
        original_dataset_path: str | None = None,
        source: str | None = None,
    ) -> pl.DataFrame | pa.Table:
        """Rebuild the whole cache under the build lock, then serve one table.

        Caches are published as a whole set, so any invalid table rebuilds
        everything; the invalid live directory is NOT deleted beforehand —
        ``cache()`` swaps the rebuilt set in atomically (see
        :meth:`_publish_cache_dir`), which preserves the documented
        self-heal semantics (invalid cache -> full rebuild, never served)
        without ever exposing a missing or half-written cache directory to
        concurrent readers.  Only legacy flat-layout leftovers, which belong
        to no current cache state, are removed up front.
        """
        remove_path(
            os.path.join(CACHE_DATASET_DIR, f"cache_{self.dataset_name}.parquet")
        )
        remove_path(
            os.path.join(CACHE_DATASET_DIR, f"cache_{self.dataset_name}.meta.json")
        )

        # if original_dataset_path is specified, validate this dataset, otherwise download the dataset
        need_download = True
        # validate dataset, set the new path; fall back to hub download if invalid
        if original_dataset_path and self.check_original_dataset(original_dataset_path):
            self.set_path(original_dataset_path)
            logger.info(
                f"dataset loaded from the original_dataset_path: {original_dataset_path}"
            )
            need_download = False

        if need_download:
            self.download(source=source)

        self.cache()
        table, _ = _read_parquet_table(tpath, n_rows)
        return self.load_cache(table, return_as=return_as)

    def _write_cache(self, tables: dict[str, pa.Table]) -> None:
        """Write all tables of this dataset to the cache directory atomically.

        Called by subclass ``cache()`` implementations after they have
        converted the raw download. Writes one Parquet file per table plus
        the informational sidecar.

        The set is built under this dataset's :meth:`_build_lock` inside a
        staging directory (same filesystem, hidden, sibling of the cache
        dir): every Parquet file and the sidecar are written there and
        fsynced first, then the whole directory is swapped into place by
        :meth:`_publish_cache_dir`. A crash or an exception anywhere in the
        build therefore leaves the live cache exactly as it was — a reader
        can only ever observe a complete, previously published set (or none),
        never a half-written table file.
        """
        unknown = set(tables) - set(self.TABLES)
        if unknown:
            raise ValueError(
                f"{type(self).__name__}.cache() produced unknown tables {sorted(unknown)}; "
                f"expected {list(self.TABLES)}"
            )
        missing = set(self.TABLES) - set(tables)
        if missing:
            raise ValueError(
                f"{type(self).__name__}.cache() is missing tables {sorted(missing)}; "
                f"expected {list(self.TABLES)}"
            )
        parent = os.path.dirname(self._cache_dir) or "."
        os.makedirs(parent, exist_ok=True)
        with self._build_lock():
            staging = self._staging_dir()
            remove_path(staging)  # leftovers from an earlier crash of this build
            try:
                os.makedirs(staging)
                for name, arrow_table in tables.items():
                    spath = os.path.join(
                        staging, os.path.basename(self.table_path(name))
                    )
                    pq.write_table(
                        arrow_table, spath, **parquet_write_options(arrow_table)
                    )
                    fsync_file(spath)
                self._write_sidecar(
                    tables, path=os.path.join(staging, os.path.basename(self.meta_path))
                )
                fsync_file(os.path.join(staging, os.path.basename(self.meta_path)))
                fsync_dir(staging)
                self._publish_cache_dir(staging)
            except Exception:
                remove_path(staging)
                raise
        logger.info(
            f"cached tables -> {self._cache_dir} "
            f"({', '.join(f'{n}: {t.num_rows} rows' for n, t in tables.items())})"
        )

    @abstractmethod
    def cache(self) -> None:
        """Cache the dataset.

        Implement this method to define how the dataset is cached,
        typically by extracting the downloaded file, converting every table
        faithfully, and passing the ``{table_name: pa.Table}`` mapping to
        ``_write_cache``.
        """
        raise NotImplementedError("Subclasses should implement this method.")
