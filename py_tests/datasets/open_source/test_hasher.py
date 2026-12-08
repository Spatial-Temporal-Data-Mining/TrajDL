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

import os

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import pytest
from trajdl.datasets.open_source.hasher import Hasher

from ...conftest import FOLDER


def test_hasher():
    df = pd.DataFrame([[0, 3, 2], [5, 1, 6], [2, 1, 1]], columns=["a", "b", "c"])
    pd_parquet_path = os.path.join(FOLDER, "test_pd.parquet")
    pl_parquet_path = os.path.join(FOLDER, "test_pl.parquet")
    df.to_parquet(pd_parquet_path, index=False)

    pl_df = pl.read_parquet(pd_parquet_path)
    pl_df.write_parquet(pl_parquet_path)

    for hasher_type in ["mmh3", "sha256"]:
        hasher = Hasher(hasher_type=hasher_type)
        # digest_file should differ for different parquet writers
        assert hasher.digest_file(pd_parquet_path) != hasher.digest_file(
            pl_parquet_path
        )

    # digest_arrow_stable should be consistent across parquet writers
    # since it hashes logical content, not serialization format
    pd_table = pq.read_table(pd_parquet_path)
    pl_table = pq.read_table(pl_parquet_path)
    for hasher_type in ["mmh3", "sha256"]:
        hasher = Hasher(hasher_type=hasher_type)
        assert hasher.digest_arrow_stable(pd_table) == hasher.digest_arrow_stable(
            pl_table
        )

    # stable hash should be deterministic across calls
    hasher = Hasher(hasher_type="mmh3")
    hash_first = hasher.digest_arrow_stable(pl_table)
    hash_second = hasher.digest_arrow_stable(pl_table)
    assert hash_first == hash_second

    with pytest.raises(ValueError):
        Hasher(hasher_type="MD5")
