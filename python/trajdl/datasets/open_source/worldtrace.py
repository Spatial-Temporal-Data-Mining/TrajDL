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

"""WorldTrace hub-face conversion: corpus rows -> L2 TrajectoryDataset.

This module is the hub-side twin of
:mod:`trajdl.datasets.modules.unitraj_convert` (the authors'-pickle face):
both faces end in the *same* schema-pinned polars frame (``time`` /
``trajectory`` cells) and the same
:func:`~trajdl.datasets.modules.unitraj_convert.rows_to_trajs` ->
``TrajectoryDataset.init_from_seqs`` tail, so a trajectory that exists on
both faces lands in L2 bit-identically.  The conversion-calibration evidence
(bridge tests under ``py_tests/datasets/open_source/``) is what licenses
run.sh's hub path to replace the authors' sample pickle.

Coordinate convention: the corpus CSV's ``matched_latitude`` /
``matched_longitude`` columns feed the frame's ``trajectory`` cells — the
authors' sample pickle carries 6-decimal map-matched coordinates, exactly
the precision of these columns (the raw ``latitude`` / ``longitude`` columns
carry full-precision GPS), and UniTraj is trained on matched traces.

The published sample files (``trajectory_sample.csv`` / ``meta_sample.json``)
are windows onto the corpus: the CSV is byte-identical to the corpus entry
``data/yuanshao/OpenTrace/Trajectory/7635833.csv`` inside the digest-pinned
``Trajectory.zip`` (verified 2026-12-02 by HTTP-range surgery: the range-
inflated entry hashes to the same SHA-256 as the standalone file on both
hubs).  The constants below pin that equivalence for tooling and tests.
"""

import csv
import hashlib
import io
import os
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator

import polars as pl

from ..modules.unitraj_convert import rows_to_trajs
from .conf_worldtrace import ENTRY_PREFIX_TRAJECTORY

if TYPE_CHECKING:
    from trajdl.datasets import TrajectoryDataset

# ---------------------------------------------------------------------------
# Published sample windows (hub face, cross-hub-verified 2026-12-02: the
# HuggingFace and ModelScope copies hash identically to these pins).
# ---------------------------------------------------------------------------

HUB_SAMPLE_CSV_NAME = "trajectory_sample.csv"
HUB_SAMPLE_CSV_SIZE = 13938
HUB_SAMPLE_CSV_SHA256 = (
    "136d0419eeb2b76fae424ac38031f682b289a7600e58a419bb79ada147878c50"
)
HUB_SAMPLE_JSON_NAME = "meta_sample.json"
HUB_SAMPLE_JSON_SIZE = 9606
HUB_SAMPLE_JSON_SHA256 = (
    "2b6bc7ae108ca993cef286caabae00343c0a70386d6fe1539ae6e63528caec40"
)

#: Corpus entry inside Trajectory.zip whose inflated bytes are byte-identical
#: to the published ``trajectory_sample.csv`` (same SHA-256, verified by
#: range-extraction from the digest-pinned archive).
HUB_SAMPLE_CSV_ZIP_ENTRY = ENTRY_PREFIX_TRAJECTORY + "7635833.csv"

#: Header of the corpus trajectory CSVs, verbatim (column order included).
HUB_CSV_HEADER = (
    "time,latitude,longitude,altitude,osm_way_id,"
    "matched_latitude,matched_longitude,matched_distance,matched_type"
)

# ---------------------------------------------------------------------------
# authors' sample pickle: digest registration (record by default, pin on demand)
# ---------------------------------------------------------------------------

#: sha256 of the authors' ``worldtrace_sample.pkl`` (2000 trajectories,
#: 19018422 bytes) as published in the authors' GitHub repository, computed
#: locally 2026-12-02 from the controller's copy.  Registration value: a
#: staged copy that drifted must not silently bridge against it.
WORLDTRACE_SAMPLE_PKL_SHA256 = (
    "2a52f8d254b1bed3815527397aca8df73e03742b62b303a45aeb4f383714d95a"
)
WORLDTRACE_SAMPLE_PKL_SIZE = 19018422


def register_sample_pickle(path: str | Path, *, sha256: str | None = None) -> str:
    """Register (and optionally pin) the authors' sample pickle by digest.

    Returns the file's SHA-256.  Without ``sha256`` the digest is recorded
    only: a :class:`RuntimeWarning` reports it so the operator can pin it.
    With ``sha256`` a mismatch raises :class:`ValueError` — the bridge legs
    must refuse to calibrate the hub face against a file that is not the
    authors' artifact.
    """
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if sha256 is not None:
        if digest != sha256:
            raise ValueError(
                f"{path}: sha256 {digest} does not match the registered pin "
                f"{sha256}; refuse to bridge against a non-author sample file"
            )
    else:
        warnings.warn(
            f"registering {path}: sha256={digest} (record only; pass "
            "sha256=... to make future runs refuse on drift)",
            RuntimeWarning,
            stacklevel=2,
        )
    return digest


# ---------------------------------------------------------------------------
# hub CSV face -> authors'-form polars frame -> L2
# ---------------------------------------------------------------------------


def csv_text_to_frame(name: str, text: str) -> pl.DataFrame:
    """One corpus trajectory CSV -> the authors'-form schema-pinned frame.

    The output is exactly what
    :func:`~trajdl.datasets.modules.unitraj_convert.frame_to_polars` builds
    from the authors' pickle for the same trajectory: ``time`` as
    ``List(Datetime("ns"))`` (the corpus times are second-resolution
    ISO-8601) and ``trajectory`` as ``List(List(Float64))`` ``[lat, lon]``
    cells sourced from the matched columns (see the module docstring).  No
    timezone arithmetic is involved: second-resolution parsing to epoch ns
    is exact.
    """
    reader = csv.DictReader(io.StringIO(text))
    need = {"time", "matched_latitude", "matched_longitude"}
    if not need.issubset(set(reader.fieldnames or [])):
        raise ValueError(
            f"trajectory CSV {name} lacks required columns {sorted(need - set(reader.fieldnames or []))}"
        )
    times_ns: list[int] = []
    points: list[list[float]] = []
    for row in reader:
        # second-resolution corpus stamps -> epoch-ns ints, explicitly UTC so
        # the conversion never depends on the machine timezone (and needs no
        # numpy face — see the C2 fast-path registry).
        naive = datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S")
        times_ns.append(int(naive.replace(tzinfo=timezone.utc).timestamp()) * 10**9)
        points.append([float(row["matched_latitude"]), float(row["matched_longitude"])])
    return pl.DataFrame(
        {
            "time": [
                pl.Series(times_ns, dtype=pl.Int64).cast(pl.Datetime("ns")).to_list()
            ],
            "trajectory": [points],
        },
        schema={
            "time": pl.List(pl.Datetime("ns")),
            "trajectory": pl.List(pl.List(pl.Float64)),
        },
    )


def frame_row_to_csv_text(name: str, frame: pl.DataFrame, row: int = 0) -> str:
    """One authors'-form frame row -> corpus-format CSV text.

    The inverse of :func:`csv_text_to_frame` used by the bridge calibration:
    an authors'-pickle trajectory is re-emitted in the corpus CSV shape, and
    the hub face must then convert it back to a bit-identical L2 row.  The
    matched columns carry the frame's coordinates; the raw GPS columns stay
    empty (the frame does not carry them, and the hub converter reads only
    time + matched columns).  Coordinate strings use ``repr``-shortest
    float formatting, which round-trips float64 exactly.
    """
    times, traj = frame.row(row)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HUB_CSV_HEADER.split(","))
    for t, (lat, lon) in zip(times, traj):
        writer.writerow(
            [
                t.strftime("%Y-%m-%d %H:%M:%S"),
                "",
                "",
                "",
                "",
                repr(lat),
                repr(lon),
                "",
                "",
            ]
        )
    return buf.getvalue()


def iter_corpus_csvs(
    zip_path: str | Path,
    limit: int | None = None,
    ids: Iterable[str] | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield ``(file stem, CSV text)`` over a corpus ``Trajectory.zip``.

    Entries are visited in central-directory order (the corpus ship order,
    deterministic for a digest-pinned archive).  ``limit`` caps the number
    of CSVs yielded; ``ids`` (file stems) restricts to a documented subset
    while keeping that order.
    """
    wanted = set(ids) if ids is not None else None
    seen = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith(ENTRY_PREFIX_TRAJECTORY):
                continue
            stem = os.path.splitext(os.path.basename(info.filename))[0]
            if wanted is not None and stem not in wanted:
                continue
            with zf.open(info) as fh:
                yield stem, io.TextIOWrapper(fh, encoding="utf-8").read()
            seen += 1
            if limit is not None and seen >= limit:
                return


def convert_corpus_zip_to_l2(
    zip_path: str | Path,
    out_dir: str | Path,
    max_rows: int | None = None,
    ids: Iterable[str] | None = None,
) -> "TrajectoryDataset":
    """Corpus ``Trajectory.zip`` -> persisted L2 TrajectoryDataset.

    The hub-side twin of
    :func:`trajdl.datasets.modules.unitraj_convert.convert`: same frame
    schema, same :func:`~trajdl.datasets.modules.unitraj_convert.rows_to_trajs`
    conversion conventions (epoch-second ``ts_seq``, ``[lon, lat]`` ``seq``,
    row-number ``entity_id``), same ``init_from_seqs`` + ``save`` tail — just
    reading the open CSV corpus face instead of the authors' pickle.
    ``max_rows`` caps trajectories (same semantics as the pickle face's
    ``--max-rows``); ``ids`` selects documented subset stems for bridge
    alignment.
    """
    from trajdl.datasets import TrajectoryDataset

    frames = [
        csv_text_to_frame(stem, text)
        for stem, text in iter_corpus_csvs(zip_path, limit=max_rows, ids=ids)
    ]
    if not frames:
        raise ValueError(f"no corpus CSV entries converted from {zip_path}")
    frame = pl.concat(frames)
    rows = rows_to_trajs(frame)
    ds = TrajectoryDataset.init_from_seqs(rows)
    ds.save(out_dir)
    return ds


def hub_sample_csv_path(staged_dir: str | Path) -> Path:
    """Locate + integrity-check a staged copy of the published sample CSV.

    Returns the path; raises :class:`FileNotFoundError` / :class:`ValueError`
    on a missing file or size / SHA-256 drift (the pinned identity of the
    hub window doubles as the fixture integrity recheck, the same discipline
    as the author-asset fixtures).
    """
    path = Path(staged_dir) / HUB_SAMPLE_CSV_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{HUB_SAMPLE_CSV_NAME} not staged under {staged_dir}")
    if path.stat().st_size != HUB_SAMPLE_CSV_SIZE:
        raise ValueError(f"{path}: size drifted from {HUB_SAMPLE_CSV_SIZE}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != HUB_SAMPLE_CSV_SHA256:
        raise ValueError(f"{path}: sha256 {digest} != hub pin {HUB_SAMPLE_CSV_SHA256}")
    return path
