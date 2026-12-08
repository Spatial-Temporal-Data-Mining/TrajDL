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

"""UniTE 数据集类的 hub 钉版与校验常量测试（P2）。"""

import re

import pytest
from trajdl.datasets.open_source.conf import UniteChengduDataset, UniteXianDataset

HEX40 = re.compile(r"^[0-9a-f]{40}$")


@pytest.mark.parametrize(
    "ds,repo,name",
    [
        (UniteChengduDataset, "Davidham3/UniTE-chengdu", "chengdu.h5"),
        (UniteXianDataset, "Davidham3/UniTE-xian", "xian.h5"),
    ],
)
def test_unite_hub_pinning(ds, repo, name):
    d = ds()
    assert d.hf.repo_id == repo and d.ms.repo_id == repo
    assert d.hf.filename == name and d.ms.filename == name
    # revision 必须是钉死的 40 位 commit hash（禁止分支/TODO）
    assert HEX40.match(d.hf.revision) and HEX40.match(d.ms.revision)
    assert d.sha256_original and re.match(r"^[0-9a-f]{64}$", d.sha256_original)
    assert d.mmh3_tables and len(d.mmh3_tables) == len(d.TABLES)
    for tbl, pin in d.mmh3_tables.items():
        assert tbl in d.TABLES and re.match(r"^[0-9a-f]{32}$", pin)
    assert d.primary_table == d.TABLES[0] == "trips"
    assert d.size > 0
