# Copyright 2026 All authors of TrajDL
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

"""Atomic cache publication and the per-dataset build lock.

Tripwires for the shared-cache accident class: a harvest or a self-heal
rebuild that writes Parquet straight into the live cache directory lets
another process read a half-written file (Arrow errors from completely
innocent trees), and a crash mid-write leaves the wreckage behind.
The production face now builds the whole set in a staging directory, fsyncs,
and swaps it in under a per-dataset ``flock``; these teeth prove the
mechanisms on synthetic fixtures in redirected cache roots — the shared live
cache is never touched.
"""

import hashlib
import os
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import trajdl.datasets.open_source.conf_base as conf_base
import trajdl.datasets.open_source.conf_worldtrace as cw
from trajdl.datasets.open_source.conf_base import OpenSourceDataset
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.hub import HubFile

from .test_worldtrace import mk_corpus_zips, tiny_dataset

CONTENT = b"trajdl-atomic-publish-test-content"
CONTENT_SHA256 = hashlib.sha256(CONTENT).hexdigest()


def _tiny_tables(version: int = 1) -> dict[str, pa.Table]:
    return {
        "first": pa.table({"v": [version, version + 1, version + 2]}),
        "second": pa.table({"w": [f"s{version}"]}),
    }


def _pins_for(tables: dict[str, pa.Table]) -> dict[str, str]:
    hasher = Hasher(hasher_type="mmh3")
    return {name: hasher.digest_arrow_stable(t) for name, t in tables.items()}


#: Code pins of the v1 artifact: the stub declares real pins from the start
#: because __post_init__ refuses a class whose pin keys differ from TABLES.
TINY_PINS: dict[str, str] = _pins_for(_tiny_tables())


@dataclass
class _TinyTwo(OpenSourceDataset):
    """Two-table stub: enough shape to prove whole-set replacement."""

    TABLES: ClassVar[tuple[str, ...]] = ("first", "second")
    mmh3_tables: ClassVar[dict[str, str]] = dict(TINY_PINS)
    dataset_name: str = "tinytwo"
    size: int = len(CONTENT)
    sha256_original: str = CONTENT_SHA256
    hf: HubFile = HubFile(repo_id="owner/tiny", filename="t.bin", revision="a" * 40)
    ms: HubFile = HubFile(repo_id="owner/tiny", filename="t.bin", revision="b" * 40)

    def cache(self) -> None:
        self._write_cache(_tiny_tables())


def _make_ds(tmp_path, name: str = "tinytwo") -> _TinyTwo:
    ds = _TinyTwo()
    ds.dataset_name = name
    ds._path = str(tmp_path / f"{name}.bin")
    ds._cache_dir = str(tmp_path / f"cache_{name}")
    return ds


def _dir_state(root: str) -> dict[str, bytes]:
    """Map every file under ``root`` to its bytes (identity of the live set)."""
    state = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            with open(p, "rb") as f:
                state[os.path.relpath(p, root)] = f.read()
    return state


def _no_temporaries(root: str) -> None:
    leftovers = [
        n for n in os.listdir(root) if n.startswith(".staging-") or ".previous-" in n
    ]
    assert leftovers == [], f"publish left temporary directories behind: {leftovers}"


class TestAtomicPublish:
    def test_crash_between_temp_write_and_rename_leaves_live_untouched(
        self, tmp_path, monkeypatch
    ):
        """A build that dies after the temp write and before the swap cannot
        alter the live cache: same files, same bytes, no wreckage.
        """
        ds = _make_ds(tmp_path)
        ds.cache()
        live_before = _dir_state(ds.cache_dir)

        real_fsync_dir = conf_base.fsync_dir
        armed = {"once": True}

        def crashing_fsync_dir(path):
            # crash exactly between "temp write complete" and "rename into place"
            if armed["once"] and os.path.basename(path).startswith(".staging-"):
                armed["once"] = False
                raise OSError(28, "simulated disk full mid-publish")
            return real_fsync_dir(path)

        monkeypatch.setattr(conf_base, "fsync_dir", crashing_fsync_dir)
        with pytest.raises(OSError, match="simulated disk full"):
            ds._write_cache(_tiny_tables(version=100))

        assert (
            _dir_state(ds.cache_dir) == live_before
        ), "a crashed rebuild must leave the live cache exactly as it was"
        _no_temporaries(str(tmp_path))
        # the cache is still servable at its old pins (the crashed build moved nothing)
        assert ds._validate_cache()

    def test_republish_replaces_whole_set_atomically(self, tmp_path):
        """The swap is all-or-nothing: after a rebuild every table is the new
        version at once and no staging/previous directories remain.
        """
        ds = _make_ds(tmp_path)
        ds.cache()
        assert pq.read_table(ds.table_path("first")).column("v").to_pylist() == [
            1,
            2,
            3,
        ]
        ds._write_cache(_tiny_tables(version=100))
        assert pq.read_table(ds.table_path("first")).column("v").to_pylist() == [
            100,
            101,
            102,
        ]
        assert pq.read_table(ds.table_path("second")).column("w").to_pylist() == [
            "s100"
        ]
        _no_temporaries(str(tmp_path))
        # the live directory holds exactly the published set (the lockfile
        # lives beside it, never inside it)
        assert sorted(os.listdir(ds.cache_dir)) == [
            "first.parquet",
            "meta.json",
            "second.parquet",
        ]

    def test_self_heal_rebuild_does_not_delete_the_live_cache_first(
        self, tmp_path, monkeypatch
    ):
        """Tampered artifact -> the rebuild path keeps the stale directory in
        place until the swap (a reader arriving mid-rebuild finds a complete
        set, never a deleted or half-written one).
        """
        ds = _make_ds(tmp_path)
        ds.cache()
        pq.write_table(pa.table({"v": [6, 6, 6]}), ds.table_path("first"))  # tamper

        offline = tmp_path / "offline.bin"
        offline.write_bytes(CONTENT)

        seen_live_during_build = []

        def spy_cache():
            # at rebuild time the OLD (tampered) set is still in place — the
            # rebuild never tears it down up front
            seen_live_during_build.append(os.path.isfile(ds.table_path("first")))
            ds._write_cache(_tiny_tables())

        monkeypatch.setattr(ds, "cache", spy_cache)
        out = ds.load(original_dataset_path=str(offline))
        assert seen_live_during_build == [True]
        assert out.shape[0] == 3
        assert ds._validate_cache()
        _no_temporaries(str(tmp_path))

    def test_build_lock_is_a_file_beside_the_cache_dir(self, tmp_path):
        ds = _make_ds(tmp_path)
        lock = ds._lock_path()
        assert os.path.dirname(lock) == str(tmp_path)
        assert lock.endswith("build.lock")
        ds.cache()
        assert os.path.isfile(lock)
        assert lock not in _dir_state(ds.cache_dir)

    def test_previous_swap_wreckage_is_swept_on_next_publish(self, tmp_path):
        """A builder killed between the two swap renames leaves a hidden
        ``<cache>.previous-*`` sibling; the next publish (which holds the
        build lock, so every other builder is dead or blocked) must sweep it
        instead of letting wreckage accumulate beside the cache forever.
        """
        ds = _make_ds(tmp_path)
        ds.cache()
        wreckage = f"{ds.cache_dir}.previous-999999-1"
        os.makedirs(wreckage)
        with open(os.path.join(wreckage, "stale.parquet"), "wb") as f:
            f.write(b"stale")
        ds._write_cache(_tiny_tables(version=200))
        assert not os.path.exists(wreckage), "crash wreckage beside the cache survived"
        assert pq.read_table(ds.table_path("first")).column("v").to_pylist() == [
            200,
            201,
            202,
        ]
        _no_temporaries(str(tmp_path))


class TestBuildLock:
    def test_concurrent_builds_are_serialized_and_rebuilt_once(self, tmp_path):
        """Two threads race an invalid-cache load: the lock serializes the
        rebuilds and the lock-held re-check makes the loser serve the
        winner's artifact instead of building twice.
        """
        calls = {"cache": 0}
        gate = threading.Event()
        lock = threading.Lock()

        offline = tmp_path / "offline.bin"
        offline.write_bytes(CONTENT)

        class _Slow(_TinyTwo):
            def cache(self):
                with lock:
                    calls["cache"] += 1
                gate.set()  # the test releases the second racer mid-build
                time.sleep(0.3)
                self._write_cache(_tiny_tables())

        slow = _Slow()
        slow.dataset_name = "tinyslow"
        slow._path = str(tmp_path / "tinyslow.bin")
        slow._cache_dir = str(tmp_path / "cache_tinyslow")

        results: list = []
        errors: list = []

        def racer():
            try:
                results.append(slow.load(original_dataset_path=str(offline)))
            except Exception as e:  # pragma: no cover - failure diagnostics
                errors.append(e)

        t1 = threading.Thread(target=racer)
        t1.start()
        assert gate.wait(timeout=10)  # first builder is inside cache()
        t2 = threading.Thread(target=racer)
        t2.start()  # enters while the first build is still writing
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert not any(t.is_alive() for t in (t1, t2))
        assert not errors, errors
        assert len(results) == 2
        assert calls["cache"] == 1, (
            "exactly one rebuild must run; the lock-serialized second load "
            "must serve the first builder's artifact (a double build is the "
            "self-heal churn loop the pin guard was written against)"
        )
        _no_temporaries(str(tmp_path))

    def test_lock_blocks_a_second_holder_until_release(self, tmp_path):
        """Cross-holder mutual exclusion on the very lockfile the production
        face uses (second taker only enters after the first exits).
        """
        ds = _make_ds(tmp_path)
        order = []
        entered = threading.Event()
        release = threading.Event()

        def holder():
            with ds._build_lock():
                order.append("hold")
                entered.set()
                release.wait(timeout=10)
                order.append("release")

        def waiter():
            entered.wait(timeout=10)
            with ds._build_lock():
                order.append("second")

        t1, t2 = threading.Thread(target=holder), threading.Thread(target=waiter)
        t1.start()
        t2.start()
        assert entered.wait(timeout=10)
        time.sleep(0.2)
        assert order == ["hold"], "second holder entered while the first held the lock"
        release.set()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert order == ["hold", "release", "second"]

    def test_lock_is_reentrant_in_the_same_thread(self, tmp_path):
        """load() -> cache() nests through _write_cache without deadlocking."""
        ds = _make_ds(tmp_path)
        with ds._build_lock():
            ds.cache()  # inner _build_lock must be a no-op, not a deadlock
        assert ds._validate_cache()  # build completed under the outer lock
        assert os.path.isfile(ds.table_path("first"))


class TestWorldTraceStreamedBuildIsAtomic:
    """The streamed (corpus-scale) build face gets the same guarantee: the
    ParquetWriter only ever opens files inside the staging directory, so a
    crash mid-stream — the harvest accident shape — cannot poison the live
    cache that other processes are reading.
    """

    def test_crash_midstream_leaves_live_untouched(self, tmp_path, monkeypatch):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root)
        d.cache()
        live_before = _dir_state(d.cache_dir)

        def exploding(name, text):
            raise ValueError("simulated mid-stream decoder death")

        # the first table (trajectory) writes fully INSIDE staging, then the
        # meta build dies at its per-member validity gate — exactly where a
        # corpus-scale crash hits (the gate runs inside the task worker,
        # which this tiny fixture drives in-process)
        monkeypatch.setattr(cw, "check_meta_json", exploding)

        # Spy on every ParquetWriter target: the streamed builders must never
        # even OPEN a file inside the live cache directory (opening with "w"
        # truncates, which is what poisoned innocent readers pre-#13).
        opened: list[str] = []
        real_writer = cw.pq.ParquetWriter

        def spying_writer(target, *args, **kwargs):
            opened.append(os.path.abspath(str(target)))
            return real_writer(target, *args, **kwargs)

        monkeypatch.setattr(cw.pq, "ParquetWriter", spying_writer)
        with pytest.raises(ValueError, match="mid-stream"):
            d.cache()

        assert opened, "the spy never saw a ParquetWriter open"
        live = os.path.abspath(d.cache_dir)
        assert all(
            os.path.dirname(p) != live for p in opened
        ), f"streamed build opened a file inside the live cache: {opened}"
        assert all(
            os.path.basename(os.path.dirname(p)).startswith(".staging-") for p in opened
        ), f"streamed build wrote outside the staging directory: {opened}"
        assert _dir_state(d.cache_dir) == live_before, (
            "a crashed streamed rebuild must leave the live cache exactly as "
            "it was — never a half-written Parquet file"
        )
        _no_temporaries(os.path.dirname(d.cache_dir))
        # the surviving live set is still complete and readable (the tiny
        # synthetic corpus intentionally does not match the shipped pins, so
        # full pin validation is not the claim here — wholeness is)
        for name in d.TABLES:
            pq.read_table(d.table_path(name))
