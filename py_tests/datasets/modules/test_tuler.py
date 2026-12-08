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

import pytest
from trajdl.datasets.modules.tuler import TULERDataModule, load_user_map, save_user_map
from trajdl.tokenizers import LocSeqTokenizer


def test_tuler_data_module(locseq_tokenizer: LocSeqTokenizer):
    _ = TULERDataModule(
        tokenizer=locseq_tokenizer,
    )


# ---------------------------------------------------------------------------
# user_map persistence: open JSON envelope, pickle refusal
# ---------------------------------------------------------------------------

_USER_MAP = {"alice": 0, "bob": 1, "用户-3": 2}


def test_user_map_json_roundtrip(tmp_path):
    import json

    path = tmp_path / "user_map.json"
    save_user_map(_USER_MAP, path)
    # 开放格式：文件本体是纯 JSON，可直接检视
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["format"] == "trajdl_user_map"
    assert doc["schema_version"] == 1
    assert doc["user_map"] == _USER_MAP
    assert load_user_map(path) == _USER_MAP


def test_user_map_json_envelope_deviations_rejected(tmp_path):
    import json

    path = tmp_path / "bad.json"

    path.write_text(
        json.dumps({"format": "other", "schema_version": 1, "user_map": {}})
    )
    with pytest.raises(ValueError, match="format tag"):
        load_user_map(path)

    path.write_text(json.dumps({"format": "trajdl_user_map", "schema_version": 99}))
    with pytest.raises(ValueError, match="schema version"):
        load_user_map(path)

    path.write_text(
        json.dumps(
            {"format": "trajdl_user_map", "schema_version": 1, "user_map": {"a": "x"}}
        )
    )
    with pytest.raises(ValueError, match="non-negative int"):
        load_user_map(path)

    path.write_text("{ not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_user_map(path)


def test_user_map_refuses_legacy_pickle_by_default(tmp_path):
    import pickle

    path = tmp_path / "user_map.pkl"
    with open(path, "wb") as f:
        pickle.dump(_USER_MAP, f)
    with pytest.raises(ValueError, match="allow_legacy_pickle_user_map"):
        load_user_map(path)
    with pytest.raises(ValueError, match="remote code execution"):
        load_user_map(path)


def test_user_map_legacy_opt_in_warns_and_type_checks(tmp_path):
    import pickle

    path = tmp_path / "user_map.pkl"
    with open(path, "wb") as f:
        pickle.dump(_USER_MAP, f)
    with pytest.warns(DeprecationWarning):
        assert load_user_map(path, allow_legacy_pickle_user_map=True) == _USER_MAP

    bogus = tmp_path / "bogus.pkl"
    with open(bogus, "wb") as f:
        pickle.dump(["not", "a", "map"], f)
    with pytest.raises(ValueError, match="must be a mapping"):
        load_user_map(bogus, allow_legacy_pickle_user_map=True)


def test_tuler_data_module_reads_json_user_map(tmp_path, locseq_tokenizer):
    path = tmp_path / "user_map.json"
    save_user_map(_USER_MAP, path)
    dm = TULERDataModule(tokenizer=locseq_tokenizer, user_map=str(path))
    dm.setup("fit")
    assert dm.user_map == _USER_MAP


def test_tuler_data_module_refuses_legacy_pickle_user_map(tmp_path, locseq_tokenizer):
    import pickle

    path = tmp_path / "user_map.pkl"
    with open(path, "wb") as f:
        pickle.dump(_USER_MAP, f)
    dm = TULERDataModule(tokenizer=locseq_tokenizer, user_map=str(path))
    with pytest.raises(ValueError, match="allow_legacy_pickle_user_map"):
        dm.setup("fit")
    with pytest.warns(DeprecationWarning):
        dm = TULERDataModule(
            tokenizer=locseq_tokenizer,
            user_map=str(path),
            allow_legacy_pickle_user_map=True,
        )
        dm.setup("fit")
    assert dm.user_map == _USER_MAP
