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

"""Teeth for the hub-wide parquet configuration, the codec dispatch law and
the zero-null flag helper, under the shape-dispatch ruling (b) of 2026-12-04.
"""

import inspect

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source import names as dataset_names
from trajdl.datasets.open_source.conf_base import (
    ROW_GROUP_TARGET_BYTES,
    parquet_write_options,
    pin_zero_null_flags,
)
from trajdl.datasets.open_source.hasher import Hasher


def _mixed_table(n=10):
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("s", pa.large_string()),
            pa.field("lat", pa.float64()),
            pa.field(
                "poly",
                pa.large_list(
                    pa.field(
                        "element",
                        pa.list_(pa.field("element", pa.float64()), 2),
                    )
                ),
            ),
            pa.field("lv", pa.large_list(pa.field("element", pa.large_string()))),
        ]
    )
    return pa.table(
        {
            "id": pa.array(range(n), type=pa.int64()),
            "s": pa.array([f"x{i}" for i in range(n)]),
            "lat": pa.array([float(i) for i in range(n)], type=pa.float64()),
            "poly": pa.array([[[float(i), 2.0 * i]] for i in range(n)]),
            "lv": pa.array((([["a"], ["b", "c"]] * ((n + 1) // 2))[:n])),
        },
        schema=schema,
    )


def _flat_law_leaf_paths(field: pa.Field, prefix: str | None = None):
    """Leaf walker of the retired face (self-contained test replica).

    Yields ``(parquet leaf path, leaf type)`` exactly as the base-commit
    helper did — LIST groups flatten to the wire names ``…list.element…``,
    struct children keep their names (the same wire-name trap this file's
    sibling tooth pins against the shipped helper).
    """
    path = field.name if prefix is None else f"{prefix}.{field.name}"
    typ = field.type
    if (
        pa.types.is_list(typ)
        or pa.types.is_large_list(typ)
        or pa.types.is_fixed_size_list(typ)
    ):
        yield from _flat_law_leaf_paths(
            pa.field("element", typ.value_field.type), f"{path}.list"
        )
    elif pa.types.is_struct(typ):
        for i in range(typ.num_fields):
            yield from _flat_law_leaf_paths(typ.field(i), path)
    else:
        yield path, typ


def _flat_law_write_options(table: pa.Table) -> dict:
    """Replica of the retired flat law (the face at the branch base).

    The pre-dispatch rule was BYTE_STREAM_SPLIT on EVERY floating leaf and
    dictionary pages on string leaves only.  Kept here (not in the shipped
    face) as the witness for the no-perturbation tooth below: for a schema
    with no list-nested float leaf the shape dispatch must be a literal
    no-op against this face.
    """
    dictionary_paths: list[str] = []
    bss_paths: list[str] = []
    for field in table.schema:
        for path, leaf_type in _flat_law_leaf_paths(field):
            if pa.types.is_floating(leaf_type):
                bss_paths.append(path)
            elif (
                pa.types.is_string(leaf_type)
                or pa.types.is_large_string(leaf_type)
                or pa.types.is_binary(leaf_type)
                or pa.types.is_large_binary(leaf_type)
            ):
                dictionary_paths.append(path)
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


def test_parquet_write_options_leaf_paths():
    opts = parquet_write_options(_mixed_table())
    assert opts["compression"] == "zstd"
    # shape dispatch at the true flattened parquet leaf paths (the spike
    # trap: nested leaves end in .list.element[...]): the scalar double
    # ``lat`` takes BYTE_STREAM_SPLIT, the list-nested double leaves of
    # ``poly`` take dictionary pages, string leaves keep dictionaries, and
    # int leaves appear in neither list.
    assert opts["use_byte_stream_split"] == ["lat"]
    assert opts["use_dictionary"] == [
        "s",
        "poly.list.element.list.element",
        "lv.list.element",
    ]
    # row groups target ROW_GROUP_TARGET_BYTES of Arrow bytes, capped by rows
    table = _mixed_table()
    expected = min(
        table.num_rows,
        max(1, round(ROW_GROUP_TARGET_BYTES / (table.nbytes / table.num_rows))),
    )
    assert opts["row_group_size"] == expected


def test_parquet_write_options_degenerate_lists_are_false():
    table = pa.table({"i": pa.array([1, 2], type=pa.int64())})
    opts = parquet_write_options(table)
    assert opts["use_dictionary"] is False
    assert opts["use_byte_stream_split"] is False
    assert opts["row_group_size"] == 2
    empty = pa.table({"i": pa.array([], type=pa.int64())})
    assert parquet_write_options(empty)["row_group_size"] == 1


# ---------------------------------------------------------------------------
# dispatch truth table: shape -> codec, machine-pinned per
# leaf SHAPE through real parquet metadata, so every future dataset gets
# its codecs deterministically from its schema — no dataset name, no
# measurement, no human in the loop.
# ---------------------------------------------------------------------------

# (column, arrow type, sample values, expected codec face) — every column
# shares 3 rows so the fixture is one valid table.
_TRUTH_TABLE = [
    ("f32", pa.float32(), [1.5, 2.5, 3.5], "bss"),
    ("f64", pa.float64(), [1.5, 2.5, 3.5], "bss"),
    ("ll_f64", pa.large_list(pa.float64()), [[1.5], [2.5, 3.5], [4.5]], "dict"),
    ("l_f32", pa.list_(pa.float32()), [[1.5], [2.5, 3.5], [4.5]], "dict"),
    (
        "fsl_f64_2",
        pa.list_(pa.float64(), 2),
        [[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]],
        "dict",
    ),
    (
        "ll_fsl_f64_2",
        pa.large_list(pa.list_(pa.float64(), 2)),
        [[[1.5, 2.5]], [[3.5, 4.5], [5.5, 6.5]], [[7.5, 8.5]]],
        "dict",
    ),
    (
        "ll_list_f64",
        pa.large_list(pa.list_(pa.float64())),
        [[[1.5]], [[2.5, 3.5]], [[4.5]]],
        "dict",
    ),
    (
        "st_f64",
        pa.struct([pa.field("p", pa.float64())]),
        [{"p": 1.5}, {"p": 2.5}, {"p": 3.5}],
        "bss",
    ),
    (
        "ll_st_f64",
        pa.large_list(pa.struct([pa.field("x", pa.float64())])),
        [[{"x": 1.5}], [{"x": 2.5}, {"x": 3.5}], [{"x": 4.5}]],
        "dict",
    ),
    ("s", pa.large_string(), ["a", "b", "c"], "dict"),
    ("ls", pa.list_(pa.large_string()), [["a"], ["b", "c"], ["d"]], "dict"),
    ("i", pa.int64(), [7, 8, 9], "none"),
    ("tsl", pa.large_list(pa.timestamp("ns")), [[1, 2], [3], [4, 5]], "none"),
]

# flattened parquet wire path of each truth-table leaf
_TRUTH_LEAF_PATHS = {
    "f32": "f32",
    "f64": "f64",
    "ll_f64": "ll_f64.list.element",
    "l_f32": "l_f32.list.element",
    "fsl_f64_2": "fsl_f64_2.list.element",
    "ll_fsl_f64_2": "ll_fsl_f64_2.list.element.list.element",
    "ll_list_f64": "ll_list_f64.list.element.list.element",
    "st_f64": "st_f64.p",
    "ll_st_f64": "ll_st_f64.list.element.x",
    "s": "s",
    "ls": "ls.list.element",
    "i": "i",
    "tsl": "tsl.list.element",
}


def _truth_table() -> pa.Table:
    return pa.table(
        {
            column: pa.array(values, type=arrow_type)
            for column, arrow_type, values, _expect in _TRUTH_TABLE
        }
    )


def test_codec_dispatch_truth_table(tmp_path):
    """Every shape lands on its ruled codec — in options AND on disk."""
    table = _truth_table()
    opts = parquet_write_options(table)
    dict_paths = set(opts["use_dictionary"])
    bss_paths = set(opts["use_byte_stream_split"])

    for column, _t, _v, expect in _TRUTH_TABLE:
        leaf = _TRUTH_LEAF_PATHS[column]
        face = "dict" if leaf in dict_paths else "bss" if leaf in bss_paths else "none"
        assert face == expect, f"dispatched face for {column} (leaf {leaf})"

    # write for real and read the codecs back from the parquet metadata
    fpath = str(tmp_path / "dispatch.parquet")
    pq.write_table(table, fpath, **opts)
    md = pq.ParquetFile(fpath).metadata
    rg = md.row_group(0)
    enc = {
        rg.column(j).path_in_schema: set(rg.column(j).encodings)
        for j in range(md.num_columns)
    }
    for column, _t, _v, expect in _TRUTH_TABLE:
        leaf_enc = enc[_TRUTH_LEAF_PATHS[column]]
        has_dict = "RLE_DICTIONARY" in leaf_enc
        has_bss = "BYTE_STREAM_SPLIT" in leaf_enc
        if expect == "dict":
            assert has_dict, f"{column}: dictionary page missing on disk"
            assert not has_bss, f"{column}: dict leaf must not carry BSS"
        elif expect == "bss":
            assert has_bss, f"{column}: BYTE_STREAM_SPLIT missing on disk"
            assert not has_dict, f"{column}: BSS leaf must not carry a dictionary"
        else:
            assert not has_dict and not has_bss, f"{column}: unexpected codec"
    # zstd everywhere (unchanged by the dispatch)
    assert {rg.column(j).compression for j in range(md.num_columns)} == {"ZSTD"}


def test_codec_dispatch_dict_bss_exclusive(tmp_path):
    """No leaf ever carries both dictionary and BYTE_STREAM_SPLIT."""
    for idx, table in enumerate((_truth_table(), _mixed_table())):
        opts = parquet_write_options(table)
        dict_paths = opts["use_dictionary"]
        bss_paths = opts["use_byte_stream_split"]
        if dict_paths and bss_paths:
            assert not set(dict_paths) & set(bss_paths), "option lists overlap"
        fpath = str(tmp_path / f"excl_{idx}.parquet")
        pq.write_table(table, fpath, **opts)
        md = pq.ParquetFile(fpath).metadata
        rg = md.row_group(0)
        for j in range(md.num_columns):
            leaf_enc = set(rg.column(j).encodings)
            assert not (
                "RLE_DICTIONARY" in leaf_enc and "BYTE_STREAM_SPLIT" in leaf_enc
            ), (
                f"leaf {rg.column(j).path_in_schema} carries both codecs "
                "(a dictionary silently disables BYTE_STREAM_SPLIT — the spike trap)"
            )


def test_codec_dispatch_is_dataset_name_free():
    """The shipped codec dispatch contains zero dataset identifiers.

    The law is a pure function of the Arrow type structure; a corpus name
    anywhere in this code path would mean a per-dataset fork snuck back in
    (the shape-dispatch ruling (b): zero dataset names).  The dispatch functions
    are extracted from the shipped module's source by AST so this probe
    neither imports a private name nor reaches into the module's attributes.
    """
    import ast

    import trajdl.datasets.open_source.conf_base as conf_base_module

    src = inspect.getsource(conf_base_module)
    dispatch_src = "\n".join(
        ast.get_source_segment(src, node)
        for node in ast.parse(src).body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {"_leaf_field_paths", "leaf_codec_paths", "parquet_write_options"}
    )
    assert (
        "def parquet_write_options" in dispatch_src
        and "def leaf_codec_paths" in dispatch_src
    ), "the probe went vacuous: the dispatch functions were not extracted"
    lowered = dispatch_src.lower()
    identifiers = {
        value
        for value in vars(dataset_names).values()
        if isinstance(value, str) and value
    }
    assert identifiers, "dataset-name census is empty; the tooth went vacuous"
    offenders = sorted(name.lower() for name in identifiers if name.lower() in lowered)
    assert not offenders, f"dataset identifiers in the codec code path: {offenders}"


def test_codec_dispatch_noop_without_list_nested_floats():
    """No-perturbation proof: no list-nested float leaf ⇒ old face == new.

    For every schema whose float leaves are all scalar, the dispatched
    option sets are LITERALLY the retired flat law's (same paths, same
    order, same row-group arithmetic), so such tables cannot drift.
    """
    n = 8
    schemas = [
        # scalar floats only next to strings/ints (check-in table shape)
        pa.table(
            {
                "u": pa.array(range(n), type=pa.int64()),
                "s": pa.array([f"x{i}" for i in range(n)], type=pa.large_string()),
                "lat": pa.array([float(i) for i in range(n)], type=pa.float64()),
                "lng": pa.array([float(i) for i in range(n)], type=pa.float64()),
                "f32": pa.array([float(i) for i in range(n)], type=pa.float32()),
            }
        ),
        # lists of non-floats and a struct of scalar floats — still no
        # float sitting UNDER a list
        pa.table(
            {
                "ls": pa.array(
                    [["a"], ["b", "c"]] * (n // 2),
                    type=pa.large_list(pa.large_string()),
                ),
                "li": pa.array(
                    [[1, 2], [3]] * (n // 2), type=pa.large_list(pa.int64())
                ),
                "st": pa.array(
                    [{"a": float(i), "b": "z"} for i in range(n)],
                    type=pa.struct(
                        [pa.field("a", pa.float64()), pa.field("b", pa.large_string())]
                    ),
                ),
                "tsl": pa.array(
                    [[k, k + 1] if k % 2 else [k] for k in range(n)],
                    type=pa.large_list(pa.timestamp("us")),
                ),
            }
        ),
        # degenerate: no float leaves at all
        _mixed_table(n).select(["id", "s", "lv"]),
        # empty table face
        pa.table({"lat": pa.array([], type=pa.float64())}),
    ]
    for table in schemas:
        assert parquet_write_options(table) == _flat_law_write_options(
            table
        ), f"dispatch perturbed a schema with no list-nested float: {table.schema}"
    # and the complement is non-vacuous: one list-nested float DOES dispatch
    assert parquet_write_options(_mixed_table()) != _flat_law_write_options(
        _mixed_table()
    )


def test_house_config_roundtrip_is_digest_immune(tmp_path):
    table = pin_zero_null_flags(
        _mixed_table(), ["id", "s", "lat", "poly", "lv"], where="test"
    )
    path = str(tmp_path / "house.parquet")
    pq.write_table(table, path, **parquet_write_options(table))
    back = pq.read_table(path)
    assert back.equals(table)
    # the mmh3 stable digest hashes logical content, never parquet bytes:
    # the #8/#12/#15 codec switches must not move any pin (spike P2,
    # per-table face)
    digest = Hasher(hasher_type="mmh3").digest_arrow_stable
    assert digest(back) == digest(table)
    md = pq.ParquetFile(path).metadata
    rg = md.row_group(0)
    by_leaf = {rg.column(j).path_in_schema: rg.column(j) for j in range(md.num_columns)}
    # shape dispatch on disk: the scalar double leaf keeps BYTE_STREAM_SPLIT,
    # the list-nested double leaves land on dictionary pages, and no leaf
    # carries both codecs (the spike trap).
    assert "BYTE_STREAM_SPLIT" in by_leaf["lat"].encodings
    assert "RLE_DICTIONARY" not in by_leaf["lat"].encodings
    assert "RLE_DICTIONARY" in by_leaf["poly.list.element.list.element"].encodings
    assert (
        "BYTE_STREAM_SPLIT" not in by_leaf["poly.list.element.list.element"].encodings
    )
    assert "RLE_DICTIONARY" in by_leaf["lv.list.element"].encodings
    assert {cc.compression for cc in by_leaf.values()} == {"ZSTD"}


def test_pin_zero_null_flags_flips_every_level():
    table = pin_zero_null_flags(_mixed_table(), ["poly", "lv"], where="test")
    poly = table.schema.field("poly")
    assert not poly.nullable
    assert not poly.type.value_field.nullable
    assert not poly.type.value_field.type.value_field.nullable
    assert not table.schema.field("lv").type.value_field.nullable
    # untouched columns keep their declared flags
    assert table.schema.field("id").nullable


def test_pin_zero_null_flags_fail_loud_on_measured_nulls():
    # a null at the DEEPEST level (one coordinate double) must also breach
    rows = [[[1.0, 2.0]], [[None, 3.0]]]
    table = pa.table(
        {"poly": pa.array(rows, type=pa.large_list(pa.list_(pa.float64(), 2)))}
    )
    with pytest.raises(ValueError, match="carries nulls"):
        pin_zero_null_flags(table, ["poly"], where="probe")
    with pytest.raises(ValueError, match="unknown columns"):
        pin_zero_null_flags(_mixed_table(), ["nope"], where="probe")
