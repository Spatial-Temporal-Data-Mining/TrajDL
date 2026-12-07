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
"""Relocation teeth for ``Bucketizer`` (module move landed 2026-12-04).

The class moved from ``trajdl.tokenizers.slot`` to
``trajdl.tokenizers.bucketizers`` and the ``slot`` package is gone.  The open
JSON format pins the writing class's module path into the document, so the
compatibility contract is: documents saved before the move (they name the old
module) must keep loading via the ``RELOCATED_MODULES`` remap in
``trajdl.tokenizers.serialization``, while new saves name the new module.
These tests pin both directions of that contract plus the export surface.
"""

import importlib
import json

import pytest
from trajdl.tokenizers import Bucketizer
from trajdl.tokenizers.bucketizers import Bucketizer as BucketizerAtHome
from trajdl.tokenizers.serialization import loads_tokenizer


def _handwritten_old_path_doc(payload: dict) -> bytes:
    """A document exactly as written before the relocation: the ``module``
    key names the old ``trajdl.tokenizers.slot`` path.
    """
    return json.dumps(
        {
            "format": "trajdl_tokenizer",
            "schema_version": 1,
            "module": "trajdl.tokenizers.slot",
            "class": "Bucketizer",
            "payload": payload,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def test_pre_relocation_document_loads_unchanged():
    """PRIMARY compatibility witness: a document pinning the old module path
    loads through the serialization type gate onto the relocated class.
    """
    doc = _handwritten_old_path_doc(
        {"lower_bound": 0.0, "upper_bound": 1440.5, "num_buckets": 10}
    )
    loaded = loads_tokenizer(doc, origin="pre-relocation artifact")
    assert type(loaded) is BucketizerAtHome
    assert loaded.lower_bound == 0.0
    assert loaded.upper_bound == 1440.5
    assert loaded.num_buckets == 10
    assert loaded.bucket_size == (1440.5 - 0.0) / 10


def test_new_saves_name_the_new_module(tmp_path):
    """New saves pin the new module path (the remap is for old documents
    only; the writer never falls back to the old name).
    """
    import json

    path = tmp_path / "bucketizer.json"
    Bucketizer(lower_bound=0, upper_bound=60, num_buckets=12).save(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["module"] == "trajdl.tokenizers.bucketizers"
    assert doc["class"] == "Bucketizer"
    loaded = Bucketizer.load(path)
    # integer bounds keep their JSON int type across the roundtrip (repr fidelity)
    assert type(loaded.lower_bound) is int and loaded.lower_bound == 0


def test_old_module_path_is_gone():
    """The ambiguous ``tokenizers.slot`` package is deleted, not kept as an
    import alias: the relocation is closed at the module level, and document
    compatibility rides the RELOCATED_MODULES remap instead.
    """
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("trajdl.tokenizers.slot")


def test_top_level_export():
    """The contract's export face includes the top-level export: the class is
    reachable as ``trajdl.tokenizers.Bucketizer`` and it is the one class.
    """
    import trajdl.tokenizers

    assert trajdl.tokenizers.Bucketizer is BucketizerAtHome
