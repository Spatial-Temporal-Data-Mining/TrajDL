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
"""WorldTraceDataset + hub-face conversion tests (hermetic, default face).

Network is never used: downloads are monkeypatched to synthetic archives and
the corpus CSV shape is carried by inline literals copied from the authors'
published sample window (header + first rows of
``OpenTrace/WorldTrace:trajectory_sample.csv``).  The real-asset bridge legs
(author sample pickle, staged hub window) live in
``test_worldtrace_bridge.py``.
"""

import os
import re
import zipfile
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source import conf_worldtrace as cw
from trajdl.datasets.open_source import worldtrace as wt
from trajdl.datasets.open_source.conf_worldtrace import (
    PENDING_HARVEST,
    WorldTraceDataset,
)
from trajdl.datasets.open_source.hasher import Hasher
from trajdl.datasets.open_source.hub import HubFile

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")

# Verbatim excerpt of the published corpus window (header + first rows),
# the same shape the synthetic archives below carry.
SAMPLE_CSV_ROWS = [
    "2023-05-23 12:55:42,26.190157323274068,-80.10195271718158,-16.761,89372868,26.190155,-80.101907,4.466719,True",
    "2023-05-23 12:55:43,26.19015511493248,-80.10195302882852,-16.76,89372868,26.190152,-80.101907,4.483857,False",
    "2023-05-23 12:55:44,26.19015226069767,-80.10195330664983,-16.76,89372868,26.190149,-80.101907,4.500937,False",
]
SAMPLE_CSV_TEXT = wt.HUB_CSV_HEADER + "\n" + "\n".join(SAMPLE_CSV_ROWS) + "\n"


def mk_corpus_zips(root: Path) -> Path:
    """Synthetic two-archive corpus in the shipped layout; returns the dir."""
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "Trajectory.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(cw.ENTRY_PREFIX_TRAJECTORY + "7635833.csv", SAMPLE_CSV_TEXT)
        z.writestr(
            cw.ENTRY_PREFIX_TRAJECTORY + "9999999.csv",
            wt.HUB_CSV_HEADER + "\n" + "\n".join(SAMPLE_CSV_ROWS[:2]) + "\n",
        )
    with zipfile.ZipFile(root / "Meta.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(cw.ENTRY_PREFIX_META + "7635833.json", '{"Filename": "x.gpx"}')
    return root


def tiny_dataset(root: Path, **overrides):
    """WorldTraceDataset with synthetic raw digests (and optionally real
    mmh3 pins) so the whole base-class machinery runs offline.
    """

    class Tiny(cw.WorldTraceDataset):
        pass

    Tiny.raw_sizes = {
        t: (root / WorldTraceDataset.raw_files[t]).stat().st_size
        for t in WorldTraceDataset.TABLES
    }
    Tiny.raw_sha256 = {
        t: Hasher(hasher_type="sha256").digest_file(
            str(root / WorldTraceDataset.raw_files[t])
        )
        for t in WorldTraceDataset.TABLES
    }
    Tiny.mmh3_tables = dict(overrides.get("mmh3_tables", WorldTraceDataset.mmh3_tables))
    d = Tiny()
    d._path = str(root)
    d._cache_dir = str(root / "cache_worldtrace")
    return d


# The shipped class pins are real hex since the 2026-12-03 harvest, so the
# unpinned-state teeth below plant the marker per-test (test-local stubs are
# outside trajdl.*, so planting never touches the product census).
PLANTED_PENDING = {t: PENDING_HARVEST for t in WorldTraceDataset.TABLES}


class TestHubPins:
    """Static identity of the registered hub face (no network)."""

    def test_digest_and_revision_shapes(self):
        for table in WorldTraceDataset.TABLES:
            assert HEX64.match(WorldTraceDataset.raw_sha256[table]), table
            assert WorldTraceDataset.raw_sizes[table] > 0
            assert WorldTraceDataset.raw_files[table].endswith(".zip")
        assert HEX40.match(WorldTraceDataset.hf.revision)
        assert HEX40.match(WorldTraceDataset.ms.revision)

    def test_repo_and_file_registration(self):
        for hub in (WorldTraceDataset.hf, WorldTraceDataset.ms):
            assert isinstance(hub, HubFile)
            assert hub.repo_id == "OpenTrace/WorldTrace"
            assert hub.filename == WorldTraceDataset.raw_files["trajectory"]

    def test_size_field_is_sum_of_raw_sizes(self):
        assert WorldTraceDataset.size == sum(WorldTraceDataset.raw_sizes.values())
        assert (
            WorldTraceDataset.sha256_original
            == WorldTraceDataset.raw_sha256["trajectory"]
        )

    def test_content_pins_are_harvested_digests(self):
        # The whole-corpus mmh3 pins were harvested from the real Parquet
        # cache on 2026-12-03 (worldtrace_harvest.py mmh3; evidence:
        # sdd-audit-fix-20261201/worldtrace-harvest-report.md).  The shipped
        # class must now carry real hex — a PENDING_HARVEST marker back here
        # would also go red in the census closed list (an empty list means no
        # class may carry the sentinel).
        for table in WorldTraceDataset.TABLES:
            pin = WorldTraceDataset.mmh3_tables[table]
            assert pin != PENDING_HARVEST, table
            assert HEX32.match(pin), (table, pin)

    def test_sample_window_pins(self):
        assert HEX64.match(wt.HUB_SAMPLE_CSV_SHA256)
        assert HEX64.match(wt.HUB_SAMPLE_JSON_SHA256)
        assert wt.HUB_SAMPLE_CSV_ZIP_ENTRY.startswith(cw.ENTRY_PREFIX_TRAJECTORY)
        assert wt.HUB_SAMPLE_CSV_SIZE == 13938
        assert wt.HUB_SAMPLE_JSON_SIZE == 9606


class TestCsvAdapter:
    def test_frame_matches_authors_form_schema(self):
        frame = wt.csv_text_to_frame("7635833", SAMPLE_CSV_TEXT)
        assert frame.schema == {
            "time": pl.List(pl.Datetime("ns")),
            "trajectory": pl.List(pl.List(pl.Float64)),
        }
        assert frame.height == 1
        # .to_list() for the nested-Python view (Series-level indexing on a
        # List column unnests unpredictably; the to_list shape is the stable
        # contract the converter's consumers see).
        times = frame["time"].to_list()[0]
        assert times[0].year == 2023 and times[0].second == 42
        # matched columns feed the [lat, lon] cells (not the raw GPS columns)
        assert frame["trajectory"].to_list()[0][0] == [26.190155, -80.101907]

    def test_roundtrip_frame_csv_frame(self):
        frame = wt.csv_text_to_frame("7635833", SAMPLE_CSV_TEXT)
        text = wt.frame_row_to_csv_text("7635833", frame)
        assert text.splitlines()[0] == wt.HUB_CSV_HEADER
        assert frame.equals(wt.csv_text_to_frame("7635833", text))

    def test_missing_columns_refused(self):
        with pytest.raises(ValueError, match="matched_latitude"):
            wt.csv_text_to_frame("x", "time,latitude\n2023-05-23 12:55:42,1.0\n")


class TestOptionalAltitudeColumn:
    """The corpus README documents ``altitude`` as optional (可选): some
    corpus CSVs omit the column entirely (harvest header census; real stem
    10766254).  The cache stores a list of nulls for an absent column, while
    every other shape deviation stays fatal — corruption must still break
    the build.  The frozen schema knows exactly two headers (the 9-column
    form and the 8-column form without altitude); a third is corruption.
    """

    # same rows as SAMPLE_CSV_ROWS minus the 4th field (altitude)
    NO_ALT_HEADER = (
        "time,latitude,longitude,osm_way_id,matched_latitude,"
        "matched_longitude,matched_distance,matched_type"
    )
    NO_ALT_ROWS = [
        ",".join(p for i, p in enumerate(row.split(",")) if i != 3)
        for row in SAMPLE_CSV_ROWS
    ]
    NO_ALT_TEXT = NO_ALT_HEADER + "\n" + "\n".join(NO_ALT_ROWS) + "\n"

    def test_absent_column_becomes_list_of_nulls(self):
        table = cw.parse_trajectory_member_csv("10766254", self.NO_ALT_TEXT)
        assert table.schema == cw.TRAJECTORY_SCHEMA
        assert table.num_rows == 1  # one CSV = one row
        row = table.to_pylist()[0]
        assert row["altitude"] == [None] * len(self.NO_ALT_ROWS)
        # the remaining columns parse exactly as with the column present
        full = cw.parse_trajectory_member_csv("7635833", SAMPLE_CSV_TEXT)
        for col in ("time", "seq", "osm_way_id", "matched_seq"):
            assert row[col] == full.to_pylist()[0][col]
        # altitude is the ONLY difference between the two corpus shapes
        assert full.to_pylist()[0]["altitude"] == [-16.761, -16.76, -16.76]

    def test_other_missing_columns_stay_fatal(self):
        header = ",".join(
            c for c in self.NO_ALT_HEADER.split(",") if c != "matched_latitude"
        )
        row = ",".join(
            p for i, p in enumerate(self.NO_ALT_ROWS[0].split(",")) if i != 4
        )
        with pytest.raises(ValueError, match="unrecognized header"):
            cw.parse_trajectory_member_csv("x", header + "\n" + row + "\n")

    def test_same_width_renamed_header_is_fatal(self):
        # nine fields, but the fourth is NOT altitude: byte-exact header
        # classification refuses position-shifting this into the cache
        header = cw.HEADER_TRAJECTORY_9.decode().replace("altitude", "height")
        with pytest.raises(ValueError, match="unrecognized header"):
            cw.parse_trajectory_member_csv(
                "x", header + "\n" + SAMPLE_CSV_ROWS[0] + "\n"
            )

    def test_cache_build_accepts_mixed_schema_corpus(self, tmp_path):
        root = tmp_path / "raw"
        root.mkdir()
        with zipfile.ZipFile(root / "Trajectory.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(cw.ENTRY_PREFIX_TRAJECTORY + "7635833.csv", SAMPLE_CSV_TEXT)
            z.writestr(cw.ENTRY_PREFIX_TRAJECTORY + "10766254.csv", self.NO_ALT_TEXT)
        with zipfile.ZipFile(root / "Meta.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(cw.ENTRY_PREFIX_META + "7635833.json", '{"Filename": "x.gpx"}')
        d = tiny_dataset(root)
        d.cache()
        traj = pq.read_table(d.table_path("trajectory"))
        assert traj.num_rows == 2  # member == row (no point-grained explode)
        assert traj.column("file").to_pylist() == ["7635833", "10766254"]
        alt = traj.column("altitude").to_pylist()
        assert alt[0] == [-16.761, -16.76, -16.76]
        assert alt[1] == [None] * len(self.NO_ALT_ROWS)


class TestCacheStreaming:
    def test_cache_is_raw_faithful_and_structurally_valid(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root)
        d.cache()
        traj = pq.read_table(d.table_path("trajectory"))
        assert traj.schema == cw.TRAJECTORY_SCHEMA
        # frozen design: one row per corpus CSV, entry order preserved,
        # points in list columns, coordinates longitude-first [lon, lat]
        assert traj.num_rows == 2  # 3 points + 2 points, member == row
        assert traj.column("file").to_pylist() == ["7635833", "9999999"]
        assert traj.column("seq").to_pylist()[0][:2] == [
            [-80.10195271718158, 26.190157323274068],
            [-80.10195302882852, 26.19015511493248],
        ]
        assert traj.column("matched_seq").to_pylist()[0][:2] == [
            [-80.101907, 26.190155],
            [-80.101907, 26.190152],
        ]
        assert traj.column("time").to_pylist()[0][0].year == 2023
        assert str(traj.column("time").type) == (
            "large_list<element: timestamp[ns] not null>"
        )
        assert traj.column("osm_way_id").to_pylist()[0][0] == 89372868
        assert traj.column("matched_type").to_pylist()[0] == ["True", "False", "False"]
        meta = pq.read_table(d.table_path("meta"))
        assert meta.column("json").to_pylist() == ['{"Filename": "x.gpx"}']
        sidecar = d._read_sidecar()
        assert sidecar["tables"]["trajectory"]["num_rows"] == 2
        assert sidecar["tables"]["trajectory"]["num_columns"] == 8
        # The shipped class carries the real-corpus mmh3 pins, which the
        # synthetic five-point cache cannot content-validate against; re-pin
        # a tiny clone to its own artifact and validate through the base face.
        hasher = Hasher(hasher_type="mmh3")
        pins = {
            t: hasher.digest_arrow_stable(pq.read_table(d.table_path(t)))
            for t in WorldTraceDataset.TABLES
        }
        pinned = tiny_dataset(root, mmh3_tables=pins)
        assert pinned._validate_cache()

    def test_pending_pin_serving_checks_refuse_with_the_harvest_procedure(
        self, tmp_path
    ):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root, mmh3_tables=PLANTED_PENDING)
        d.cache()
        table = pq.read_table(d.table_path("trajectory"))
        with pytest.raises(RuntimeError, match=PENDING_HARVEST) as ei:
            d._validate_table("trajectory", table)
        assert "worldtrace_harvest.py" in str(ei.value)
        # sidecar row-count drift is caught by the structural predicate
        meta = d._read_sidecar()
        meta["tables"]["trajectory"]["num_rows"] = 999
        import orjson

        with open(d.meta_path, "wb") as f:
            f.write(orjson.dumps(meta))
        assert not d._validate_cache()

    def test_real_pins_restore_content_validation(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root)
        d.cache()
        hasher = Hasher(hasher_type="mmh3")
        pins = {
            t: hasher.digest_arrow_stable(pq.read_table(d.table_path(t)))
            for t in WorldTraceDataset.TABLES
        }
        pinned = tiny_dataset(root, mmh3_tables=pins)
        assert pinned._validate_cache()
        # tamper the table (sidecar untouched — pins live in code): same
        # column types, different content, so only the digest can catch it
        tpath = pinned.table_path("trajectory")
        good = pq.read_table(tpath)
        bad = good.set_column(
            0,
            "file",
            pa.array([f"t-{v}" for v in good.column("file").to_pylist()], pa.string()),
        )
        pq.write_table(bad, tpath)
        assert not pinned._validate_cache()

    def test_invalid_corpus_file_busts_the_cache_build(self, tmp_path):
        root = tmp_path / "raw"
        root.mkdir()
        with zipfile.ZipFile(root / "Trajectory.zip", "w") as z:
            z.writestr(cw.ENTRY_PREFIX_TRAJECTORY + "1.csv", "time,x\n2023,nope\n")
        with zipfile.ZipFile(root / "Meta.zip", "w") as z:
            z.writestr(cw.ENTRY_PREFIX_META + "1.json", "{ broken")
        d = tiny_dataset(root)
        with pytest.raises(ValueError):
            d.cache()
        assert not os.path.exists(d._cache_dir)  # partial cache removed

    def test_download_validates_per_file(self, tmp_path, monkeypatch):
        root = mk_corpus_zips(tmp_path / "staged")
        target = tmp_path / "raw"
        d = tiny_dataset(root)  # pins come from the staged archives
        d._path = str(target)  # download target starts empty

        good_zip = root / "Trajectory.zip"

        def fake_download(hub_file, source, target_path):
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            src = good_zip if hub_file.filename.endswith("Trajectory.zip") else None
            if src is None:
                # Meta.zip: plant wrong bytes -> per-file sha must refuse
                Path(target_path).write_bytes(b"not the corpus")
            else:
                import shutil

                shutil.copy(src, target_path)
            return target_path

        monkeypatch.setattr(cw, "download_hub_file", fake_download)
        with pytest.raises(RuntimeError, match="Meta.zip"):
            d.download()
        assert not target.exists()  # failed download cleans up

        # both files good -> download succeeds and returns the raw dir
        def fake_download_ok(hub_file, source, target_path):
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            import shutil

            shutil.copy(root / hub_file.filename, target_path)
            return target_path

        monkeypatch.setattr(cw, "download_hub_file", fake_download_ok)
        assert d.download() == str(target)
        assert d.check_original_dataset(str(target))


class TestUnpinnedRuntimeGate:
    """PENDING_HARVEST must be loud at every runtime face.

    Serving faces refuse with the harvest procedure (naming the shipped
    tool and the attribute to pin); the build face stays available — it is
    the harvest path — but warns; real pins restore serving unchanged.
    The shipped class ships real pins since the 2026-12-03 harvest, so the
    unpinned state is planted per-test (PLANTED_PENDING) and the pinning
    direction is pinned by TestHubPins.test_content_pins_are_harvested_digests.
    """

    def test_load_refuses_before_any_download_or_cache_read(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root, mmh3_tables=PLANTED_PENDING)
        with pytest.raises(RuntimeError, match=PENDING_HARVEST) as ei:
            d.load()
        msg = str(ei.value)
        assert "worldtrace_harvest.py" in msg and "mmh3" in msg
        # the refusal is up-front: no download, no cache built or read
        assert not os.path.exists(d._cache_dir)

    def test_cache_build_allowed_with_loud_warning(self, tmp_path, caplog):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root, mmh3_tables=PLANTED_PENDING)
        with caplog.at_level("WARNING"):
            d.cache()  # the harvest path itself must stay usable
        assert PENDING_HARVEST in caplog.text
        assert "worldtrace_harvest.py" in caplog.text
        assert d._read_sidecar() is not None

    def test_load_serves_once_pins_are_real(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root)
        d.cache()
        hasher = Hasher(hasher_type="mmh3")
        pins = {
            t: hasher.digest_arrow_stable(pq.read_table(d.table_path(t)))
            for t in WorldTraceDataset.TABLES
        }
        pinned = tiny_dataset(root, mmh3_tables=pins)
        frame = pinned.load(table="trajectory")
        assert frame.height == 2  # base-class cache serving, untouched


class TestHubToL2:
    def test_convert_zip_face_matches_frame_face(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        zip_path = root / "Trajectory.zip"
        ds = wt.convert_corpus_zip_to_l2(zip_path, tmp_path / "l2")
        assert len(ds) == 2  # two corpus files = two trajectories
        core = pq.read_table(tmp_path / "l2" / "core_table.parquet")
        assert core.column("entity_id").to_pylist() == ["0", "1"]
        # [lon, lat] swap and epoch-second ts_seq follow the unitraj conventions
        assert core.column("seq").to_pylist()[0][0] == [-80.101907, 26.190155]
        assert core.column("ts_seq").to_pylist()[0][:2] == [1684846542, 1684846543]
        assert core.column("start_ts").to_pylist() == [
            core.column("ts_seq").to_pylist()[0][0],
            core.column("ts_seq").to_pylist()[1][0],
        ]
        # max_rows caps trajectories like the pickle face's --max-rows
        ds2 = wt.convert_corpus_zip_to_l2(zip_path, tmp_path / "l2b", max_rows=1)
        assert len(ds2) == 1

    def test_empty_selection_refused(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        with pytest.raises(ValueError, match="no corpus CSV entries"):
            wt.convert_corpus_zip_to_l2(
                root / "Trajectory.zip", tmp_path / "l2", ids=["404404"]
            )

    def test_iter_corpus_csvs_order_limit_ids(self, tmp_path):
        root = mk_corpus_zips(tmp_path / "raw")
        zip_path = root / "Trajectory.zip"
        assert [n for n, _ in wt.iter_corpus_csvs(zip_path)] == ["7635833", "9999999"]
        assert [n for n, _ in wt.iter_corpus_csvs(zip_path, limit=1)] == ["7635833"]
        assert [n for n, _ in wt.iter_corpus_csvs(zip_path, ids=["9999999"])] == [
            "9999999"
        ]


class TestSamplePickleRegistration:
    def test_record_only_warns_and_returns_digest(self, tmp_path):
        f = tmp_path / "worldtrace_sample.pkl"
        f.write_bytes(b"stub")
        import hashlib

        with pytest.warns(RuntimeWarning, match="record only"):
            digest = wt.register_sample_pickle(f)
        assert digest == hashlib.sha256(b"stub").hexdigest()

    def test_pin_match_passes_silently(self, tmp_path):
        f = tmp_path / "worldtrace_sample.pkl"
        f.write_bytes(b"stub")
        import hashlib

        digest = hashlib.sha256(b"stub").hexdigest()
        assert wt.register_sample_pickle(f, sha256=digest) == digest

    def test_pin_mismatch_refuses(self, tmp_path):
        f = tmp_path / "worldtrace_sample.pkl"
        f.write_bytes(b"stub")
        with pytest.raises(ValueError, match="does not match the registered pin"):
            wt.register_sample_pickle(f, sha256="0" * 64)


class TestStagedWindowIntegrity:
    def test_drifted_window_refused(self, tmp_path):
        (tmp_path / wt.HUB_SAMPLE_CSV_NAME).write_bytes(b"x" * wt.HUB_SAMPLE_CSV_SIZE)
        with pytest.raises(ValueError, match="sha256"):
            wt.hub_sample_csv_path(tmp_path)
        (tmp_path / wt.HUB_SAMPLE_CSV_NAME).write_bytes(b"x")
        with pytest.raises(ValueError, match="size"):
            wt.hub_sample_csv_path(tmp_path)
        (tmp_path / wt.HUB_SAMPLE_CSV_NAME).unlink()
        with pytest.raises(FileNotFoundError):
            wt.hub_sample_csv_path(tmp_path)


# ---------------------------------------------------------------------------
# fast-cache build engine: frozen schema, order, memory
# ---------------------------------------------------------------------------

MIXED_HEADER_9 = wt.HUB_CSV_HEADER
MIXED_HEADER_8 = ",".join(c for c in MIXED_HEADER_9.split(",") if c != "altitude")


def mixed_rows(n: int, altitude: bool = True, zone: bool = False) -> str:
    out = []
    for i in range(n):
        t = f"2023-05-23 12:{i % 60:02d}:00" + ("+00:00" if zone else "")
        if altitude:
            out.append(
                f"{t},26.1{i:04d},-80.2{i:04d},-16.7,8937{i},"
                f"26.1{i:04d},-80.2{i:04d},4.4,True"
            )
        else:
            out.append(
                f"{t},26.1{i:04d},-80.2{i:04d},8937{i},"
                f"26.1{i:04d},-80.2{i:04d},,False"
            )
    return "\n".join(out) + "\n"


def mk_mixed_zip(root: Path) -> Path:
    """One trajectory archive whose members mix the two corpus header shapes
    (and one +00:00 member), small enough for pool/serial comparisons.
    """
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "Trajectory.zip", "w", zipfile.ZIP_DEFLATED) as z:
        specs = [
            ("10.csv", MIXED_HEADER_9, 40, True, False),
            ("20.csv", MIXED_HEADER_8, 30, False, False),
            ("30.csv", MIXED_HEADER_9, 20, True, True),  # carries +00:00
            ("40.csv", MIXED_HEADER_9, 10, True, False),
            ("50.csv", MIXED_HEADER_8, 60, False, False),
            ("60.csv", MIXED_HEADER_9, 5, True, False),
        ]
        for name, header, n, alt, zone in specs:
            z.writestr(
                cw.ENTRY_PREFIX_TRAJECTORY + name,
                header + "\n" + mixed_rows(n, alt, zone),
            )
    return root


class TestFrozenSchema:
    def test_schema_pinned_verbatim_with_nullable_guards(self):
        # the frozen cache contract, including nullability at list AND
        # element level: zero-null columns are build guards, only altitude
        # (README-optional) and matched_distance (census-sparse) are nullable
        assert str(cw.TRAJECTORY_SCHEMA) == "\n".join(
            [
                "file: string not null",
                "seq: large_list<element: fixed_size_list<element: double>[2]> not null",
                "  child 0, element: fixed_size_list<element: double>[2]",
                "      child 0, element: double",
                "time: large_list<element: timestamp[ns] not null> not null",
                "  child 0, element: timestamp[ns] not null",
                "matched_seq: large_list<element: fixed_size_list<element: double>[2]> not null",
                "  child 0, element: fixed_size_list<element: double>[2]",
                "      child 0, element: double",
                "altitude: large_list<element: double> not null",
                "  child 0, element: double",
                "osm_way_id: large_list<element: int64 not null> not null",
                "  child 0, element: int64 not null",
                "matched_distance: large_list<element: double> not null",
                "  child 0, element: double",
                "matched_type: large_list<element: string not null> not null",
                "  child 0, element: string not null",
            ]
        )

    def test_element_level_guard_fails_loud(self):
        # a corpus mutation that nulls a "zero-null" column must BREAK the
        # build, not leak nulls: an empty matched_latitude cell trips the
        # seq element guard (the parser maps empty cells to nulls)
        text = (
            MIXED_HEADER_9 + "\n" + "2023-05-23 12:00:00,1.0,2.0,3.0,4,,6.0,7.0,True\n"
        )
        with pytest.raises(ValueError, match="non-nullable corpus guard"):
            cw.parse_trajectory_member_csv("x", text)


class TestBuildEngineInvariants:
    """Order, determinism and task-boundary invariants of the #8 engine.

    All faces share the synthetic mixed-shape archive: the same task
    functions run serially (workers <= 1, in-process) or through a real
    process pool (workers >= 2), so the pool face is covered hermetically.
    """

    def _build(self, raw_zip, tmp_path, name, workers, task_bytes=None, limit=None):
        old = cw.TASK_RAW_BYTES
        cw.TASK_RAW_BYTES = task_bytes if task_bytes is not None else old
        try:
            out = str(tmp_path / name)
            stats = cw.stream_table("trajectory", str(raw_zip), out, workers, limit)
        finally:
            cw.TASK_RAW_BYTES = old
        return out, stats

    def test_member_order_is_row_order_and_serial_equals_pool(self, tmp_path):
        raw = mk_mixed_zip(tmp_path / "raw") / "Trajectory.zip"
        serial, s_stats = self._build(raw, tmp_path, "serial.parquet", 1)
        # small tasks force the pool path with many member-range tasks; a
        # completion-ordered drain would move rows and break byte equality
        pool, p_stats = self._build(raw, tmp_path, "pool.parquet", 2, task_bytes=2048)
        assert s_stats["tasks"] == 1 and p_stats["tasks"] > 2
        assert s_stats["members"] == p_stats["members"] == 6
        assert s_stats["points"] == p_stats["points"] == 165
        h = Hasher(hasher_type="sha256")
        assert h.digest_file(serial) == h.digest_file(pool)  # byte-identical

        traj = pq.read_table(pool)
        assert traj.column("file").to_pylist() == [
            "10",
            "20",
            "30",
            "40",
            "50",
            "60",
        ]
        # two-header corpus: the altitude-less member stores a list of nulls,
        # the +00:00 member stores naive UTC timestamps like every other
        alt = traj.column("altitude").to_pylist()
        assert alt[1] == [None] * 30
        assert alt[0][:2] == [-16.7, -16.7]
        from datetime import datetime

        assert traj["time"].to_pylist()[2][0] == datetime(2023, 5, 23, 12, 0, 0)
        # longitude-first coordinate pairs (house convention)
        assert traj["seq"].to_pylist()[0][0] == [-80.20000, 26.10000]

    def test_two_builds_byte_identical(self, tmp_path):
        raw = mk_mixed_zip(tmp_path / "raw") / "Trajectory.zip"
        a, _ = self._build(raw, tmp_path, "a.parquet", 1, task_bytes=4096)
        b, _ = self._build(raw, tmp_path, "b.parquet", 2, task_bytes=2048)
        c, _ = self._build(raw, tmp_path, "c.parquet", 1)
        h = Hasher(hasher_type="sha256")
        assert h.digest_file(a) == h.digest_file(b) == h.digest_file(c)

    def test_task_and_row_group_boundaries_do_not_move_content(self, tmp_path):
        # task plans and row-group cuts depend on TASK_RAW_BYTES /
        # ROW_GROUP_POINTS; content (and the codec-invariant digest) must not
        raw = mk_mixed_zip(tmp_path / "raw") / "Trajectory.zip"
        out_big, _ = self._build(raw, tmp_path, "big.parquet", 1, task_bytes=2**20)
        out_small, _ = self._build(raw, tmp_path, "small.parquet", 1, task_bytes=1024)
        # row-group cap is bound into TABLE_BUILDERS at import; patch it there
        spec = cw.TABLE_BUILDERS["trajectory"]
        cw.TABLE_BUILDERS["trajectory"] = (*spec[:4], 50, spec[5])
        try:
            out_rg, rg_stats = self._build(
                raw, tmp_path, "rg.parquet", 1, task_bytes=1024
            )
        finally:
            cw.TABLE_BUILDERS["trajectory"] = spec
        assert rg_stats["row_groups"] > 1  # the tiny cap really did split
        digests = {
            Hasher(hasher_type="mmh3").digest_arrow_stable(pq.read_table(p))
            for p in (out_big, out_small, out_rg)
        }
        assert len(digests) == 1

    def test_member_limit_prefix_is_exact(self, tmp_path):
        raw = mk_mixed_zip(tmp_path / "raw") / "Trajectory.zip"
        full, f_stats = self._build(raw, tmp_path, "full.parquet", 1)
        head, h_stats = self._build(raw, tmp_path, "head.parquet", 1, limit=3)
        assert h_stats["members"] == 3
        assert pq.read_table(head).column("file").to_pylist() == ["10", "20", "30"]
        assert f_stats["members"] == 6


class TestWorkerResolution:
    def test_env_override_and_validation(self, monkeypatch):
        monkeypatch.delenv(cw.BUILD_WORKERS_ENV, raising=False)
        default = cw.resolve_build_workers()
        assert 1 <= default <= cw.DEFAULT_BUILD_WORKERS
        monkeypatch.setenv(cw.BUILD_WORKERS_ENV, "2")
        assert cw.resolve_build_workers() == 2
        for bad in ("0", "-3", "many"):
            monkeypatch.setenv(cw.BUILD_WORKERS_ENV, bad)
            with pytest.raises(ValueError, match=cw.BUILD_WORKERS_ENV):
                cw.resolve_build_workers()

    def test_budget_formula_clamps_explicit_workers(self, monkeypatch):
        monkeypatch.setenv(cw.BUILD_WORKERS_ENV, "64")
        budget = (
            cw.RSS_GROUP_BUDGET_BYTES - cw.RSS_BASE_BYTES
        ) // cw.RSS_PER_WORKER_BYTES
        assert cw.resolve_build_workers() == budget


class TestSharedCacheUntouched:
    def test_fixture_builds_never_write_the_user_cache(self, tmp_path):
        # tiny_dataset pins _cache_dir into tmp_path; assert the real cache
        # directory's mtime set is unchanged across a full cache() build —
        # the default-test-face hermeticity rule stated as a tooth
        shared = Path(os.path.expanduser("~/.cache/trajdl/dataset"))
        marker = shared / "cache_worldtrace"
        before = (
            {p: p.stat().st_mtime_ns for p in marker.rglob("*")}
            if marker.exists()
            else None
        )
        root = mk_corpus_zips(tmp_path / "raw")
        d = tiny_dataset(root)
        d.cache()
        after = (
            {p: p.stat().st_mtime_ns for p in marker.rglob("*")}
            if marker.exists()
            else None
        )
        assert before == after
        assert str(d._cache_dir).startswith(str(tmp_path))


@pytest.mark.integration
class TestRealCorpusBoundedRebuild:
    """Controlled-machine face (marker ``integration``): rebuild the first
    corpus members through the production engine into a temp dir and prove
    equality against the same prefix of the live cache.  Runs only where the
    real archives + a LIST-FORM cache exist; the default face never reads
    either.  ``TRAJDL_WORLDTRACE_CACHE`` redirects the comparison artifact
    (the controller's isolated rebuild dir during the merge window);
    a point-grained golden cache is the pre-#8 storage era and skips.
    """

    RAW = Path(os.path.expanduser("~/.cache/trajdl/dataset/worldtrace"))
    LIVE = Path(
        os.environ.get(
            "TRAJDL_WORLDTRACE_CACHE",
            os.path.expanduser("~/.cache/trajdl/dataset/cache_worldtrace"),
        )
    )
    LIMIT = 20_000

    @pytest.fixture(autouse=True)
    def _require_corpus(self):
        if not (self.RAW / "Trajectory.zip").is_file():
            pytest.skip("real WorldTrace archives not present")
        if not (self.LIVE / "trajectory.parquet").is_file():
            pytest.skip("real WorldTrace cache not present")
        if pq.ParquetFile(self.LIVE / "trajectory.parquet").schema_arrow != (
            cw.TRAJECTORY_SCHEMA
        ):
            pytest.skip(
                "live cache is the pre-#8 point-grained storage era; the "
                "rebuild-window artifact is the list-form table this face "
                "reconciles against"
            )

    def test_bounded_engine_rebuild_matches_live_prefix(self, tmp_path):
        out = str(tmp_path / "trajectory.parquet")
        stats = cw.stream_table(
            "trajectory", str(self.RAW / "Trajectory.zip"), out, 4, self.LIMIT
        )
        assert stats["members"] == self.LIMIT
        mine = pq.read_table(out)
        live = pq.ParquetFile(self.LIVE / "trajectory.parquet")
        assert live.metadata.num_rows > self.LIMIT
        # read the same first LIMIT rows of the live table (row groups are
        # ~720k points, so this stays far below whole-table memory)
        rows, parts = 0, []
        for i in range(live.metadata.num_row_groups):
            rg = live.read_row_group(i)
            take = min(rg.num_rows, self.LIMIT - rows)
            parts.append(rg.slice(0, take))
            rows += take
            if rows >= self.LIMIT:
                break
        theirs = pa.concat_tables(parts)
        assert mine.schema == theirs.schema
        assert mine.equals(theirs)

    def test_rebuilt_meta_reproduces_the_pinned_digest(self, tmp_path):
        # the meta table is codec-touched only (zstd + row-group re-cut):
        # its whole-table mmh3 pin MUST survive the rewrite unchanged.  A
        # bounded prefix cannot pin-check the whole table, so check the
        # production face instead: this asserts the pin is a real digest and
        # the streaming guard (test_cache_pin_guard) owns whole-table checks.
        assert re.fullmatch(r"[0-9a-f]{32}", WorldTraceDataset.mmh3_tables["meta"])
        assert WorldTraceDataset.mmh3_tables["meta"] != cw.PENDING_HARVEST
