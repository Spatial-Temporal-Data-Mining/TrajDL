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

from typing import List

import numpy as np
import pyarrow as pa
import pytest
from trajdl import LocSeq
from trajdl.common.enum import TokenEnum
from trajdl.datasets import LocSeqDataset
from trajdl.tokenizers.locseq import LocSeqTokenizer


def _points_dataset(seqs: List[List[str]]) -> LocSeqDataset:
    """Build a LocSeqDataset from token lists via the Arrow points path."""
    keys = np.repeat(np.arange(len(seqs), dtype=np.int64), [len(s) for s in seqs])
    locs = [tok for s in seqs for tok in s]
    points = pa.table(
        {"k": pa.array(keys, pa.int64()), "loc": pa.array(locs, pa.string())}
    )
    return LocSeqDataset.init_from_points(points, seq_key="k", loc="loc")


def _random_seqs(
    rng: np.random.Generator, n: int, prefix: str = "L"
) -> List[List[str]]:
    seqs = []
    for _ in range(n):
        length = int(rng.integers(1, 20))
        ids = rng.zipf(1.6, size=length) % 400
        seqs.append([f"{prefix}{i}" for i in ids])
    return seqs


def _three_splits() -> List[List[List[str]]]:
    rng = np.random.default_rng(20261115)
    train = _random_seqs(rng, 300)
    val = _random_seqs(rng, 80)
    # Tokens with the "T" prefix only exist in the third split.
    test = _random_seqs(rng, 60) + _random_seqs(rng, 40, prefix="T")
    return [train, val, test]


@pytest.mark.parametrize("count_se", [False, True])
@pytest.mark.parametrize("min_count", [0, 3, 50])
def test_fit_datasets_equals_fit(count_se, min_count):
    splits = _three_splits()
    dss = [_points_dataset(s) for s in splits]

    got = LocSeqTokenizer.fit_datasets(dss, count_se, min_count)
    expected = LocSeqTokenizer.fit(
        splits=[[LocSeq.from_list(s) for s in split] for split in splits],
        count_start_end_token=count_se,
        min_count=min_count,
    )
    assert got.vocab == expected.vocab
    # Insertion order (== id order) must match too, not just the mapping.
    assert list(got.vocab.items()) == list(expected.vocab.items())


def test_fit_datasets_keyword_arguments():
    dss = [_points_dataset(s) for s in _three_splits()]
    positional = LocSeqTokenizer.fit_datasets(dss, True, 3)
    keyword = LocSeqTokenizer.fit_datasets(dss, count_start_end_token=True, min_count=3)
    assert positional.vocab == keyword.vocab


def test_fit_datasets_min_count_filters_bos_eos_like_fit():
    # 2 sequences -> BOS/EOS count 2 < min_count, so both drop out of the
    # frequency-sorted part and are re-appended at the special-token tail.
    seqs = [["a", "a", "a", "b"], ["a", "b", "b", "c"]]
    got = LocSeqTokenizer.fit_datasets([_points_dataset(seqs)], True, 3)
    expected = LocSeqTokenizer.fit(
        splits=[[LocSeq.from_list(s) for s in seqs]],
        count_start_end_token=True,
        min_count=3,
    )
    assert list(got.vocab.items()) == list(expected.vocab.items())


def test_fit_datasets_rejects_pad_token():
    seqs = [["a", TokenEnum.PAD_TOKEN.value, "b"]]
    with pytest.raises(AssertionError) as fit_err:
        LocSeqTokenizer.fit(splits=[[LocSeq.from_list(s) for s in seqs]])
    with pytest.raises(AssertionError) as ds_err:
        LocSeqTokenizer.fit_datasets([_points_dataset(seqs)])
    assert str(ds_err.value) == str(fit_err.value)


@pytest.mark.parametrize("count_se", [False, True])
def test_fit_datasets_accepts_empty_dataset(count_se):
    non_empty = _points_dataset(_three_splits()[0])
    empty = _points_dataset([])
    assert len(empty) == 0

    with_empty = LocSeqTokenizer.fit_datasets([non_empty, empty], count_se)
    without = LocSeqTokenizer.fit_datasets([non_empty], count_se)
    assert list(with_empty.vocab.items()) == list(without.vocab.items())


def _cast_seq(ds: LocSeqDataset, value_type: pa.DataType) -> LocSeqDataset:
    """Re-wrap a dataset with its seq column cast to ``list<value_type>``."""
    table = ds.core_table
    idx = table.schema.get_field_index("seq")
    table = table.set_column(idx, "seq", table.column("seq").cast(pa.list_(value_type)))
    return LocSeqDataset(table)


def _as_list_string(ds: LocSeqDataset) -> LocSeqDataset:
    return _cast_seq(ds, pa.string())


@pytest.mark.parametrize("count_se", [False, True])
def test_fit_datasets_accepts_list_string_seq(count_se):
    seqs = _three_splits()[0]
    ds = _as_list_string(_points_dataset(seqs))
    assert ds.seq.type == pa.list_(pa.string())

    got = LocSeqTokenizer.fit_datasets([ds], count_se, 3)
    expected = LocSeqTokenizer.fit(
        splits=[[LocSeq.from_list(s) for s in seqs]],
        count_start_end_token=count_se,
        min_count=3,
    )
    assert list(got.vocab.items()) == list(expected.vocab.items())


@pytest.mark.parametrize("count_se", [False, True])
def test_fit_datasets_mixed_string_types_multi_chunk(count_se):
    train, val, test = _three_splits()
    # list<string>, two chunks (concatenated tables keep their chunks).
    first = _as_list_string(_points_dataset(train[:150])).core_table
    second = _as_list_string(_points_dataset(train[150:])).core_table
    multi = LocSeqDataset(pa.concat_tables([first, second]))
    assert multi.seq.type == pa.list_(pa.string())
    assert multi.seq.num_chunks == 2
    # list<large_string>, single chunk.
    large = _cast_seq(_points_dataset(val + test), pa.large_string())
    assert large.seq.type == pa.list_(pa.large_string())

    got = LocSeqTokenizer.fit_datasets([multi, large], count_se, 3)
    expected = LocSeqTokenizer.fit(
        splits=[
            [LocSeq.from_list(s) for s in train],
            [LocSeq.from_list(s) for s in val + test],
        ],
        count_start_end_token=count_se,
        min_count=3,
    )
    assert list(got.vocab.items()) == list(expected.vocab.items())


def test_fit_datasets_all_empty_matches_fit():
    got = LocSeqTokenizer.fit_datasets([_points_dataset([])], True)
    expected = LocSeqTokenizer.fit(splits=[[]], count_start_end_token=True)
    assert list(got.vocab.items()) == list(expected.vocab.items())
