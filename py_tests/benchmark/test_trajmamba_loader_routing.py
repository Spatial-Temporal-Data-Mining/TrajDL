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

"""Lock for the trajmamba UniTE h5 read routing.

The trajmamba benchmark scripts must not read h5 themselves
(``pd.read_hdf`` / ``HDFStore`` zero-tolerance under
``scripts/benchmark/trajmamba/``); every frame arrives through the frozen
product layer ``trajdl.datasets.open_source``:

- the pois / road_info model-input tables come from the city loader classes
  ``UniteChengduDataset`` / ``UniteXianDataset`` (hub cache ingestion);
- the authors' processed-corpus h5 (traj_meta, not hub-distributed: it carries
  the authors' derived feature columns the hub ``trips`` table does not have)
  is decoded by the package's fixed-frame HDFStore reader
  ``h5_frame.read_fixed_frame_store`` — the same PyTables reader the UniTE
  loaders' ``cache()`` uses.

Teeth:

1. source scan: zero raw-h5 reads in the family's python files;
2. frame equality, both cities, trips/pois/road_info: the retired reader
   contract ``pd.read_hdf(<hub h5>, key=...)`` and the loader frame agree on
   columns, row order, dtypes and values — modulo the object-column notation:
   the product loader preserves the author's list structure (``road_info.level``
   is a ``large_list<large_string>`` in which a scalar string is promoted to a
   one-element list, as documented in ``h5_frame``), while the authors' h5
   stores the same column as a mix of scalar strings and lists and the retired
   ``pd.read_hdf`` face read that mix verbatim; object columns are therefore
   compared value-for-value modulo that documented notation (list elements
   comma-joined on both faces). Also modulo the ``trips`` storage shape (the
   cache stores one row per trip; equality is checked on the flatten face,
   which equals the raw point stream minus the dropped ``seq_i`` order key);
3. reader equality on an authors-style trips frame: ``read_fixed_frame_store``
   reproduces ``pd.read_hdf`` (columns, row order, dtypes, values) so the
   corpus conversion is data-identical to the retired contract.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAJMAMBA_DIR = REPO_ROOT / "scripts" / "benchmark" / "trajmamba"

CITIES = ("chengdu", "xian")
# The three tables the trajmamba pipeline consumes (trips: corpus-side reader
# contract; pois/road_info: loader-routed model inputs).
TABLES = ("trips", "pois", "road_info")


def _city_dataset(city: str):
    from trajdl.datasets.open_source.conf import UniteChengduDataset, UniteXianDataset

    return {"chengdu": UniteChengduDataset, "xian": UniteXianDataset}[city]()


def _is_missing(v: object) -> bool:
    """Missing-value test for object-column members (None / NaN / NaT).

    Never applied to list / ndarray members — ``pd.isna`` returns an element
    mask there, which has no single truth value (the ambiguity the object
    columns of these frames actually carry).
    """
    if isinstance(v, (list, tuple, np.ndarray)):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _canonical_values(col: pd.Series) -> list:
    """Canonical value form of an object column, modulo the documented notation.

    Missing members become ``None``; list / tuple / ndarray members become
    their elements ``str``-joined by commas; scalar members pass through.
    The two compared faces differ only in notation (the authors' h5 mixes
    scalar strings and lists, the product loader keeps the list structure and
    promotes a scalar string to a one-element list), so comparing this
    canonical list is a value-identity check: reordered, extra, missing or
    different elements produce different canonical strings.
    """
    return [
        (
            None
            if _is_missing(v)
            else (
                ",".join(str(x) for x in v)
                if isinstance(v, (list, tuple, np.ndarray))
                else v
            )
        )
        for v in col
    ]


def assert_frames_equal(pre: pd.DataFrame, post: pd.DataFrame) -> None:
    """Positional frame equality (row order): columns, dtypes, values.

    Object columns carrying list elements (the authors' ``road_info.level``)
    are compared value-for-value modulo the documented notation difference:
    the loader preserves the author's list structure (a scalar string is
    promoted to a one-element list), the retired ``pd.read_hdf`` face kept
    the raw scalar/list mix, so both sides are canonicalised to comma-joined
    strings before the value compare — reordering, extra, missing or
    different elements stay red. The frame row index is not part of the
    contract (the h5 export's index labels are per-trip local, and
    ``read_fixed_frame_store`` drops the index like
    ``from_pandas(preserve_index=False)``).
    """
    pre = pre.reset_index(drop=True)
    post = post.reset_index(drop=True)
    assert list(pre.columns) == list(post.columns)
    assert len(pre) == len(post)
    for col in pre.columns:
        a, b = pre[col], post[col]
        if a.dtype == object:
            assert _canonical_values(a) == _canonical_values(
                b
            ), f"values[{col}] differ (after comma-join canonicalisation)"
            assert b.dtype == object or isinstance(
                pd.api.types.pandas_dtype(b.dtype), pd.StringDtype
            ), (
                f"values[{col}]: routed dtype {b.dtype} does not carry the "
                "object column's values (the loader preserves list columns "
                "as lists; all-string columns may route as pandas' str dtype)"
            )
        elif str(a.dtype) == "float64":
            assert str(b.dtype) == "float64", f"dtype[{col}]: {a.dtype} vs {b.dtype}"
            assert np.array_equal(
                a.to_numpy(), b.to_numpy(), equal_nan=True
            ), f"values[{col}] float mismatch"
        else:
            assert str(a.dtype) == str(b.dtype), f"dtype[{col}]: {a.dtype} vs {b.dtype}"
            assert a.equals(b), f"values[{col}] mismatch"


def test_frame_equality_tooth_catches_list_value_drift():
    """The object-column compare is value identity, not notation blindness.

    Hermetic mini-tooth: the notation-only face — the authors' scalar/list mix
    against the loader's list-structure column (scalar strings promoted to
    one-element lists) — passes, while a reordered, a shortened, a different
    or a dropped list value all stay red.
    """
    pre = pd.DataFrame(
        {
            "level": [
                "unclassified",
                ["trunk", "motorway"],
                "primary",
                ["tertiary", "secondary"],
            ]
        }
    )

    def loader_face(levels: list) -> pd.DataFrame:
        return pd.DataFrame({"level": [np.array(v, dtype=object) for v in levels]})

    assert_frames_equal(
        pre,
        loader_face(
            [
                ["unclassified"],
                ["trunk", "motorway"],
                ["primary"],
                ["tertiary", "secondary"],
            ]
        ),
    )
    for drift in (
        [
            ["unclassified"],
            ["motorway", "trunk"],
            ["primary"],
            ["tertiary", "secondary"],
        ],
        [["unclassified"], ["trunk"], ["primary"], ["tertiary", "secondary"]],
        [["unclassified"], ["trunk", "motorway"], ["principal"], ["tertiary"]],
    ):
        with pytest.raises(AssertionError, match=r"values\[level\]"):
            assert_frames_equal(pre, loader_face(drift))
    with pytest.raises(AssertionError):
        assert_frames_equal(
            pre,
            loader_face([["unclassified"], ["trunk", "motorway"], ["primary"]]),
        )


def test_no_raw_h5_reads_in_trajmamba_scripts():
    """DR-1 red line: the family's python files never open h5 directly."""
    offenders = []
    for py in TRAJMAMBA_DIR.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        # call forms only (docstrings may name the retired contract)
        for token in ("read_hdf(", "HDFStore(", "tables.open_file("):
            if token in text:
                offenders.append(f"{py.relative_to(REPO_ROOT)}: {token}")
    assert offenders == [], (
        "scripts/benchmark/trajmamba must consume frames via "
        "trajdl.datasets.open_source, not raw h5 reads: " + "; ".join(offenders)
    )


def test_corpus_reader_matches_read_hdf_on_authors_trips(tmp_path):
    """read_fixed_frame_store == pd.read_hdf for the authors-style trips frame.

    The traj_meta corpus tables mix int64 / float64 (with NaN) / datetime64 —
    exactly the block kinds the conversion relies on; the routed reader must
    reproduce the retired pd.read_hdf contract bit-for-bit.
    """
    pytest.importorskip("tables")
    from trajdl.datasets.open_source.h5_frame import read_fixed_frame_store

    rng = np.random.default_rng(39)
    n = 64
    df = pd.DataFrame(
        {
            "trip": np.repeat(np.arange(4, dtype=np.int64), n // 4),
            "seq_i": np.tile(np.arange(n // 4, dtype=np.int64), 4),
            "time": pd.date_range("2018-09-29", periods=n, freq="2s").astype(
                "datetime64[ns]"
            ),
            "lng": rng.random(n) * 100,
            "lat": rng.random(n) * 40,
            "road": rng.integers(0, 4315, n).astype(np.int64),
            "road_prop": rng.random(n),
            "timestamp": rng.random(n) * 1e9,
            "delta_t": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "distance": rng.random(n),
            "speed": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
            "acc": rng.random(n),
            "courseAngle": rng.random(n) * 360,
        }
    )
    path = tmp_path / "city_train_compressed_keep-0.h5"
    df.to_hdf(path, key="trips", format="fixed")

    pre = pd.read_hdf(path, key="trips")
    post = read_fixed_frame_store(path)["trips"].to_pandas()
    assert_frames_equal(pre, post)


@pytest.mark.parametrize("city", CITIES)
@pytest.mark.parametrize("table", TABLES)
def test_hub_loader_frame_equality(city, table):
    """Retired ``pd.read_hdf(<hub h5>, key=...)`` == the product loader frame.

    ``trips`` is compared through the documented flatten face
    (:func:`trip_rows_to_points`): the cache stores it one row per trip
    (ruling #11), so the loader frame equals the raw point-grain h5 frame
    minus ``seq_i`` — the order key replaced by the list index.
    """
    pytest.importorskip("tables")
    ds = _city_dataset(city)
    if not os.path.isfile(ds.path):
        pytest.skip(
            f"hub raw h5 for {city!r} not present at {ds.path} "
            "(present once the hub dataset has been fetched; hermetic CI skips)"
        )
    pre = pd.read_hdf(ds.path, key=table)
    post = ds.load(table=table, return_as="pa")
    if table == "trips":
        from trajdl.datasets.open_source.conf_unite import trip_rows_to_points

        kept = [c for c in pre.columns if c != "seq_i"]
        pre = pre[kept]
        post_pd = trip_rows_to_points(post).select(kept).to_pandas()
    else:
        post_pd = post.to_pandas()
    assert_frames_equal(pre, post_pd)
