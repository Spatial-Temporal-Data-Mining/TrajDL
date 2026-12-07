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

"""Runtime enforcement of the vocab-tail convention.

``AbstractTokenizer.check_vocab`` pins the contract rule "special tokens sit
at the tail of the vocabulary" with
``max(vocab[t.value] for t in TokenEnum) == len(vocab) - 1`` (the contract's
prescribed assertion, raised as ``ValueError``).
These teeth run over the repo's tokenizer families: every family must
build a passing vocabulary (positive), a vocabulary whose specials are not at
the tail must be refused (negative), and the JSON load route must run the
same gate (the decoders reconstruct through ``__init__``, so a hand-written
or legacy artifact with front-loaded specials fails at load, not silently).
"""

import json
import re

import pytest
from trajdl.common.enum import TokenEnum
from trajdl.tokenizers import (
    AbstractTokenizer,
    LocSeqTokenizer,
    SimpleTokenizer,
)

TAIL_CHECK = "Special tokens should be placed at the tail of vocab"


def _assert_specials_at_tail(tokenizer: AbstractTokenizer) -> None:
    """The prescribed tail invariant, asserted explicitly per family."""
    max_special_idx = max(tokenizer.vocab[token.value] for token in TokenEnum)
    assert max_special_idx == len(tokenizer.vocab) - 1


def test_locseq_tokenizer_vocab_passes_tail_check(locseq_tokenizer):
    _assert_specials_at_tail(locseq_tokenizer)


def test_t2vec_tokenizer_vocab_passes_tail_check(t2vec_tokenizer):
    _assert_specials_at_tail(t2vec_tokenizer)


def test_trajcl_tokenizer_vocab_passes_tail_check(trajcl_tokenizer):
    _assert_specials_at_tail(trajcl_tokenizer)


def test_simple_tokenizer_vocab_passes_tail_check():
    tokenizer = SimpleTokenizer.from_vocab(init_vocab={"a": 0, "b": 1})
    _assert_specials_at_tail(tokenizer)


def test_common_tail_appends_five_specials_in_order():
    """The shared-tail rule: the five specials are appended at the
    tail in BOS / EOS / UNK / MASK / PAD order (SimpleTokenizer.from_vocab
    enriches a plain business vocab through exactly that path).
    """
    tokenizer = SimpleTokenizer.from_vocab(init_vocab={"a": 0, "b": 1})
    tail = [
        tokenizer.id2token[idx] for idx in range(len(tokenizer) - 5, len(tokenizer))
    ]
    assert tail == [
        TokenEnum.BOS_TOKEN.value,
        TokenEnum.EOS_TOKEN.value,
        TokenEnum.UNK_TOKEN.value,
        TokenEnum.MASK_TOKEN.value,
        TokenEnum.PAD_TOKEN.value,
    ]


def test_front_loaded_specials_rejected():
    """NLP-style front-loaded special tokens violate the tail rule and now raise."""
    vocab = {
        "[BOS]": 0,
        "[EOS]": 1,
        "[UNK]": 2,
        "[MASK]": 3,
        "[PAD]": 4,
        "a": 5,
        "b": 6,
    }
    with pytest.raises(ValueError, match=re.escape(TAIL_CHECK)):
        SimpleTokenizer(vocab=vocab)


def test_trailing_business_token_rejected_via_from_vocab():
    """A vocabulary where all five specials are present but a business token
    owns the last index is refused by the ``from_vocab`` construction route
    (all specials already present, so nothing is appended and the check
    fires).
    """
    init_vocab = {
        "a": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[UNK]": 3,
        "[MASK]": 4,
        "[PAD]": 5,
        "b": 6,
    }
    with pytest.raises(ValueError, match=re.escape(TAIL_CHECK)):
        SimpleTokenizer.from_vocab(init_vocab=init_vocab)


def test_locseq_direct_construction_rejects_front_loaded_specials():
    vocab = {
        "[PAD]": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[UNK]": 3,
        "[MASK]": 4,
        "a": 5,
    }
    with pytest.raises(ValueError, match=re.escape(TAIL_CHECK)):
        LocSeqTokenizer(vocab=vocab)


def test_load_route_enforces_tail_check(tmp_path):
    """The JSON load route is not a bypass: the codecs reconstruct through
    ``cls(...)`` -> ``__init__`` -> ``check_vocab``, so a persisted document
    with front-loaded specials raises at ``load_pretrained`` time.
    """
    doc = {
        "format": "trajdl_tokenizer",
        "schema_version": 1,
        "module": "trajdl.tokenizers.simple",
        "class": "SimpleTokenizer",
        "payload": {
            "vocab": [
                ["[BOS]", 0],
                ["[EOS]", 1],
                ["[UNK]", 2],
                ["[MASK]", 3],
                ["[PAD]", 4],
                ["a", 5],
                ["b", 6],
            ]
        },
    }
    path = tmp_path / "front_loaded.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(TAIL_CHECK)):
        AbstractTokenizer.load_pretrained(path)


def test_compliant_saved_tokenizer_still_loads(tmp_path):
    """Reverse tooth: the check does not break the load path for compliant
    vocabularies (save/load roundtrip stays green).
    """
    tokenizer = SimpleTokenizer.from_vocab(init_vocab={"a": 0, "b": 1})
    path = tmp_path / "compliant.json"
    tokenizer.save_pretrained(path)
    loaded = AbstractTokenizer.load_pretrained(path)
    assert loaded.vocab == tokenizer.vocab
    _assert_specials_at_tail(loaded)
