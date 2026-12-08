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

"""Input-surface contract tests (the typed/raw data boundary).

Three pins:

1. the raw-table accepted set is exactly ``{'pyarrow.Table'}`` at every
   entry point that funnels through ``df_to_arrow`` (``init_from_table``
   on both Arrow datasets, the DataModule ``init_from_table`` family, and
   ``set_feature_table``) — the polars arm was deleted by the polars-free
   runtime ruling (2026-12, ruling 13) and the rejection text names only
   the surviving shape; everything else — lists, dicts, plain ndarrays,
   pandas frames, polars frames — raises the one-shape ``ValueError``, and
   the rejection text never points at pandas (C6);
2. ``AbstractTokenizer.encode_locseq`` accepts only the typed
   ``LocSeq``/Arrow-``ListScalar``/list-or-tuple shapes and raises
   ``ValueError`` on the formerly tolerated inputs (a bare ``str`` used
   to tokenize character-by-character);
3. the ``__getitems__``/``__getitem__`` fast paths are behavior-frozen:
   the flat all-integer branch and the flatten branch return identical
   datasets, and an empty-but-present feature table travels with the
   slice instead of being dropped by a truthy check.
"""

import re

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from trajdl import CoordinateSystem, LocSeq, Trajectory
from trajdl.datasets.arrow.abstract import df_to_arrow
from trajdl.datasets.arrow.locseq import LocSeqDataset
from trajdl.datasets.arrow.traj import TrajectoryDataset
from trajdl.datasets.modules.gmvsae import GMVSAEDataModule
from trajdl.datasets.modules.trajcl import TrajCLDataModule
from trajdl.tokenizers import SimpleTokenizer

ONE_SHAPE = "`table` should be an instance of {'pyarrow.Table'}"

LOCSEQ_TOKENIZER_VOCAB = {"a": 0, "b": 1}


def _locseq_table() -> pa.Table:
    ds = LocSeqDataset.init_from_seqs(
        [
            LocSeq.from_list([f"loc_{i}_{j}" for j in range(3)], entity_id=str(i))
            for i in range(3)
        ]
    )
    return ds.core_table


def _trajectory_table() -> pa.Table:
    ds = TrajectoryDataset.init_from_seqs(
        [
            Trajectory.from_list(
                [[116.0 + i * 0.01, 39.0 + i * 0.01]],
                CoordinateSystem.Wgs84,
                entity_id=str(i),
            )
            for i in range(3)
        ]
    )
    return ds.core_table


def _tiny_locseq_dataset() -> LocSeqDataset:
    return LocSeqDataset.init_from_seqs(
        [
            LocSeq.from_list(["a", "b"], entity_id="0"),
            LocSeq.from_list(["b", "a"], entity_id="1"),
            LocSeq.from_list(["a", "a"], entity_id="2"),
        ]
    )


class TestRawTableAcceptedSet:
    """``df_to_arrow`` and every entry point that funnels through it."""

    @pytest.fixture
    def pa_table(self) -> pa.Table:
        return _locseq_table()

    def test_df_to_arrow_accepts_pyarrow_only(self, pa_table: pa.Table):
        assert df_to_arrow(pa_table) is pa_table

    @pytest.mark.parametrize(
        "bad_table",
        [
            [{"seq": ["a"], "entity_id": "0"}],  # list of row dicts
            [[116.0, 39.0], [116.1, 39.1]],  # list[list[float]]
            np.array([[116.0, 39.0], [116.1, 39.1]]),  # raw ndarray
            {"seq": ["a", "b"]},  # bare dict
            "core_table.parquet",  # a path is not a table
            pl.DataFrame({"seq": [["a"]], "entity_id": ["0"]}),  # polars arm: deleted
        ],
        ids=["list-of-dicts", "list-of-list", "ndarray", "dict", "str", "polars-df"],
    )
    def test_df_to_arrow_rejects_non_contract_shapes(self, bad_table):
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            df_to_arrow(bad_table)

    def test_df_to_arrow_rejects_pandas_without_naming_it(self):
        """The pandas arm is gone (C6) and the error text must not suggest it."""
        pd = pytest.importorskip("pandas")
        frame = pd.DataFrame({"seq": [["a", "b"]], "entity_id": ["0"]})
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)) as excinfo:
            df_to_arrow(frame)
        assert "pandas" not in str(excinfo.value)

    def test_init_from_table_matrix_locseq(self, pa_table: pa.Table):
        assert len(LocSeqDataset.init_from_table(pa_table, coord_system=None)) == (
            pa_table.num_rows
        )
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            # list-of-dicts is not an accepted table shape
            LocSeqDataset.init_from_table(pa_table.to_pylist(), coord_system=None)

    def test_init_from_table_matrix_trajectory(self):
        table = _trajectory_table()
        ok_traj = TrajectoryDataset.init_from_table(
            table, coord_system=CoordinateSystem.Wgs84
        )
        assert len(ok_traj) == 3
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            TrajectoryDataset.init_from_table(
                np.arange(3), coord_system=CoordinateSystem.Wgs84
            )

    def test_set_feature_table_accepted_set(self):
        feature_pa = pa.table({"extra": pa.array([0, 1, 2], type=pa.int64())})

        ds = _tiny_locseq_dataset()
        ds.set_feature_table(feature_pa)
        assert ds.feature_table is not None
        assert ds.feature_table.equals(feature_pa)

        ds3 = _tiny_locseq_dataset()
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            ds3.set_feature_table([{"extra": 0}, {"extra": 1}, {"extra": 2}])

        ds4 = _tiny_locseq_dataset()
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            ds4.set_feature_table(pl.DataFrame({"extra": [0, 1, 2]}))


class TestDataModuleAcceptedSet:
    """The DataModule ``init_from_table`` family shares the raw-table set."""

    def test_locseq_module_accepts_raw_arrow_table(self):
        module = GMVSAEDataModule(tokenizer=None)
        table = _locseq_table()
        assert len(module.init_from_table(table)) == table.num_rows

    def test_locseq_module_rejects_raw_list(self):
        module = GMVSAEDataModule(tokenizer=None)
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            module.init_from_table(_locseq_table().to_pylist())

    def test_locseq_module_rejects_raw_polars(self):
        """The polars raw-table arm is deleted (ruling 13)."""
        module = GMVSAEDataModule(tokenizer=None)
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            module.init_from_table(pl.from_arrow(_locseq_table()))

    def test_trajectory_module_rejects_raw_list_with_coord(self):
        """With coord_system declared the type guard still reaches df_to_arrow."""
        module = TrajCLDataModule()
        with pytest.raises(ValueError, match=re.escape(ONE_SHAPE)):
            module.init_from_table(
                _trajectory_table().to_pylist(), coord_system=CoordinateSystem.Wgs84
            )


class TestEncodeLocseqAcceptedSet:
    """``encode_locseq`` accepted/rejected shapes after the [36] collapse."""

    @pytest.fixture
    def tokenizer(self) -> SimpleTokenizer:
        return SimpleTokenizer.from_vocab(init_vocab=dict(LOCSEQ_TOKENIZER_VOCAB))

    @pytest.fixture
    def pa_scalar(self):
        return pa.scalar(["a", "b", "a"], type=pa.list_(pa.string()))

    def test_accepted_shapes_agree(self, tokenizer, pa_scalar):
        expected = [0, 1, 0]
        assert tokenizer.encode_locseq(["a", "b", "a"]) == expected
        assert tokenizer.encode_locseq(("a", "b", "a")) == expected
        assert tokenizer.encode_locseq(pa_scalar) == expected
        assert tokenizer.encode_locseq(LocSeq.from_list(["a", "b", "a"])) == expected
        # special tokens still decorate every accepted shape identically
        decorated = [tokenizer.bos, *expected, tokenizer.eos]
        for shape in (["a", "b", "a"], ("a", "b", "a"), pa_scalar):
            assert (
                tokenizer.encode_locseq(
                    shape, add_bos=True, add_eos=True, return_as="py"
                )
                == decorated
            )

    @pytest.mark.parametrize(
        "bad_input",
        [
            "ab",  # bare str — the old code silently tokenized per character
            {"a": 1, "b": 2},  # dict — the old code silently tokenized keys
            42,  # not iterable at all
            np.array(["a", "b"], dtype=object),  # raw ndarray of strings
            np.array([[0.0, 1.0]], dtype=np.float64),  # raw coordinate matrix
        ],
        ids=["str", "dict", "int", "ndarray-str", "ndarray-float"],
    )
    def test_rejected_shapes_raise(self, tokenizer, bad_input):
        with pytest.raises(ValueError, match="`loc_seq` should be an instance of"):
            tokenizer.encode_locseq(bad_input)

    def test_rejection_does_not_point_at_pandas(self, tokenizer):
        with pytest.raises(ValueError) as excinfo:
            tokenizer.encode_locseq({"a": 1})
        assert "pandas" not in str(excinfo.value)


class TestGetitemsFastPathEquivalence:
    """Fast-path behavior freeze: flat vs nested index shapes are equal."""

    @pytest.fixture
    def dataset(self) -> LocSeqDataset:
        ds = _tiny_locseq_dataset()
        ds.set_feature_table(pa.table({"extra": pa.array([10, 20, 30])}))
        return ds

    def test_flat_and_nested_index_shapes_return_same_dataset(self, dataset):
        expected_core = dataset.core_table.take([0, 2, 1])
        expected_feature = dataset.feature_table.take([0, 2, 1])
        variants = {
            "python-ints": [0, 2, 1],
            "numpy-ints": [np.int64(0), np.int32(2), 1],
            "ndarray": np.array([0, 2, 1], dtype=np.int64),
            "nested-lists": [[0, 2], [1]],
            "nested-ndarrays": [np.array([0, 2]), np.array([1])],
        }
        for name, indices in variants.items():
            result = dataset.__getitems__(indices)
            assert result.core_table.equals(expected_core), name
            assert result.feature_table is not None, name
            assert result.feature_table.equals(expected_feature), name

    def test_range_input_uses_flat_branch(self, dataset):
        """A plain ``range`` (all-int elements) equals the equivalent list."""
        assert dataset.__getitems__(range(3)).core_table.equals(
            dataset.__getitems__([0, 1, 2]).core_table
        )

    def test_single_row_slice_keeps_feature_table(self, dataset):
        row = dataset[1]
        assert len(row) == 1
        assert row.feature_table is not None
        assert row.feature_table["extra"][0].as_py() == 20

    def test_empty_feature_table_travels_with_the_slice(self):
        """Empty-table disposition: 0-row feature table is present, not falsy.

        A truthy ``if not self.feature_table`` check used to drop it, so the
        sliced dataset silently lost the feature-table binding (and its
        schema) instead of enforcing the row-alignment invariant.
        """
        empty = LocSeqDataset.init_from_seqs([])
        empty.set_feature_table(pa.table({"extra": pa.array([], type=pa.int64())}))
        sliced = empty[0]
        assert sliced.feature_table is not None
        assert len(sliced.feature_table) == 0
        batch = empty.__getitems__([0])
        assert batch.feature_table is not None
        assert len(batch.feature_table) == 0


def test_tokenizer_special_token_ids_unchanged_by_collapse():
    """Pin: the collapse only rejects shapes, never re-maps ids."""
    tokenizer = SimpleTokenizer.from_vocab(init_vocab=dict(LOCSEQ_TOKENIZER_VOCAB))
    assert tokenizer.token_to_id("a") == LOCSEQ_TOKENIZER_VOCAB["a"]
    assert tokenizer.token_to_id("zzz") == tokenizer.unk
    assert tokenizer.encode_locseq(["a", "zzz"], add_bos=True, return_as="py") == [
        tokenizer.bos,
        0,
        tokenizer.unk,
    ]
