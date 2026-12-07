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

"""Witness for the single special-token loop of ``AbstractTokenizer.check_vocab``.

Every one of the 5 special tokens must be present in the vocabulary, or the
constructor raises. This is the equivalence witness for the merge that removed
the two historical duplicate loops: they accepted/rejected exactly the same
vocab sets; after merging them into one,
this test pins that a vocab missing *any* single special token is rejected
with the surviving message.
"""

import re

import pytest
from trajdl.common.enum import TokenEnum
from trajdl.tokenizers import SimpleTokenizer


@pytest.mark.parametrize("missing", list(TokenEnum))
def test_check_vocab_rejects_vocab_missing_any_special_token(missing):
    vocab = {"a": 0, "b": 1}
    for idx, token in enumerate(TokenEnum, start=2):
        vocab[token.value] = idx
    del vocab[missing.value]

    with pytest.raises(
        ValueError,
        match=re.escape(f"Token '{missing}' should exist in vocab."),
    ):
        SimpleTokenizer(vocab)
