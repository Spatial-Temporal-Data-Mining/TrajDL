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

"""Bit-reproducibility witness for the STLSTM benchmark asset layer.

Sibling of ``test_tuler_determinism.py`` (the TULER/STLSTM pretrain-face pins);
ruling 2026-12-04: the STLSTM asset layer carries the same reproducibility
contract as the TULER one, and its own face now gets the empirical bit-identity
teeth that the TULER ruling archived only as an external evidence record.

Two run-level random sources fed the historical STLSTM asset layer, neither
covered by ``seed_everything``:

1. the gensim word2vec base (``scripts/benchmark/stlstm/pretrain.sh`` ->
   ``scripts/word2vec.py``) was trained with ``--workers -1``; gensim's
   list-corpus training updates the shared weight matrices lock-free across
   worker threads (Hogwild), so the trained vectors were bit-varying per run
   even at the fixed asset seed.  Fixed to ``workers=1``; the face pin lives
   in ``test_tuler_determinism.py`` (parametrized over both pretrain faces).
2. row/asset order: STLSTM has no user map (that is a TULER-only artifact), so
   the set-iteration disease cannot copy itself onto this face verbatim; its
   analogue here was under-specified sort order in the sample preparation
   (same-second check-ins left in an order the sort engine does not promise),
   fixed by unique tie-broken sort keys and explicit ``maintain_order``.

Teeth here are the empirical arm the TULER guard defers to an evidence record:

* two consecutive trainings through the real trainer face
  (``scripts/word2vec.py``, the entry both pretrain scripts call) on one
  fixture corpus must save bit-identical semantic products — digest over the
  trained vectors, the vocabulary order and the final training loss.  (The
  whole pickle is deliberately out of scope: gensim stamps wall-clock timings
  into ``Word2Vec.history``, so the container bytes vary by design; the
  semantic-array digest is the pinned caliber.)
* two consecutive asset builds through the real preparation functions must
  emit digest-equal train/val/test products with the users in sorted order
  (the STLSTM analogue of the sorted-rank user-map assertion), and the
  preparation face must never carry a ``list(set(...))`` conversion.
"""

import argparse
import hashlib
import importlib.util
import re
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from gensim.models import Word2Vec
from trajdl import LocSeq
from trajdl.datasets import LocSeqDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
WORD2VEC_PY = REPO_ROOT / "scripts" / "word2vec.py"
SAMPLES_PY = REPO_ROOT / "scripts" / "benchmark" / "stlstm" / "scripts" / "samples.py"


def _load_module(name: str, path: Path):
    """Load a script face by path (both are scripts, not package modules)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_digest(model: Word2Vec) -> str:
    """Semantic digest of a trained asset: trained vectors (bytes of the
    float32 matrix) plus the vocabulary order they are indexed by.  This is
    the caliber the asset-layer rulings pin; the pickle container bytes are
    wall-clock-varying and excluded on purpose (see module docstring).
    """
    h = hashlib.sha256()
    h.update("\n".join(model.wv.index_to_key).encode("utf-8"))
    h.update(b"\0")
    h.update(model.wv.vectors.tobytes())
    return h.hexdigest()


class TestStlstmW2vBitReproducible:
    """The w2v asset trainer face (``scripts/word2vec.py``) must be
    bit-reproducible run to run on identical input, which is the property the
    ``workers=1`` pretrain contract buys (gensim docs: full reproducibility
    requires ``workers=1``).
    """

    @pytest.fixture(scope="class")
    def word2vec(self):
        return _load_module("stlstm_word2vec_face_under_test", WORD2VEC_PY)

    @pytest.fixture(scope="class")
    def fixture_corpus(self, tmp_path_factory) -> Path:
        """Mini arrow corpus, mirroring the pretrain.sh corpus shape (a
        ``train_ds`` LocSeqDataset directory) at fixture scale.

        Token ids are pure integer arithmetic — no ``hash()`` — so the corpus
        itself is hash-seed invariant.
        """
        seqs = []
        for i in range(10):
            for k in range(2):
                toks = [f"loc_{(i * 7 + k * 3 + j * 5) % 150:03d}" for j in range(15)]
                seqs.append(LocSeq.from_list(toks, entity_id=f"user_{i:02d}"))
        ds_dir = tmp_path_factory.mktemp("stlstm_w2v_corpus") / "train_ds"
        LocSeqDataset.init_from_seqs(seqs).save(ds_dir)
        return ds_dir

    # Fixture-scale mirror of the knob set scripts/benchmark/stlstm/pretrain.sh
    # passes (vector_size/epochs shrunk for runtime; every determinism-relevant
    # knob — workers, seed, sg/hs/negative/sample — kept verbatim).
    _TRAIN_ARGS = dict(
        vector_size=16,
        alpha=0.025,
        window=5,
        min_count=0,
        max_vocab_size=None,
        sample=0.001,
        seed=42,
        workers=1,
        min_alpha=0.0001,
        sg=1,
        hs=0,
        negative=5,
        ns_exponent=0.75,
        cbow_mean=1,
        shrink_windows=1,
        epochs=3,
        null_word=0,
    )

    def test_double_training_saves_bit_identical_asset(
        self, word2vec, fixture_corpus, tmp_path
    ):
        sentences = word2vec.load_sentences(str(fixture_corpus))
        digests, losses = [], []
        for tag in ("runA", "runB"):
            model = word2vec.train_word2vec(
                sentences, argparse.Namespace(**self._TRAIN_ARGS)
            )
            losses.append(model.get_latest_training_loss())
            out = tmp_path / f"word2vec_{tag}.model"
            model.save(str(out))
            # Digest the persisted artifact as reloaded: that is what the
            # training stage consumes, so save+load is part of the witness.
            digests.append(_model_digest(Word2Vec.load(str(out))))
        assert digests[0] == digests[1], (
            "two consecutive workers=1 trainings on the same corpus must save "
            "bit-identical vectors + vocabulary order (asset-layer "
            f"determinism); got {digests[0][:16]} vs {digests[1][:16]}"
        )
        assert losses[0] == losses[1], (
            "two consecutive workers=1 trainings must report the same final "
            f"training loss; got {losses[0]} vs {losses[1]}"
        )


class TestStlstmAssetOrder:
    """The preparation face (``samples.py``) must build the same asset bytes
    every run — the STLSTM arm of the order-determinism contract (its analogue
    of the TULER sorted user map: users and rows carry a data-determined order,
    never a set/hash/thread order).
    """

    BASE_TIME = datetime(2020, 1, 1, 0, 0, 0)

    @pytest.fixture(scope="class")
    def samples(self):
        return _load_module("stlstm_samples_face_under_test", SAMPLES_PY)

    @pytest.fixture()
    def tied_checkins(self) -> pl.DataFrame:
        """Same-second ties plus hash-hostile user order.

        Users are listed in an order that differs from sorted order and have
        different name lengths, so a set-iteration (PYTHONHASHSEED) dependency
        in the emitted order would show up with high probability.  ``alice``
        day 0 contains two check-ins in the same second at different places,
        listed in reversed location order, so the correct order cannot be
        "whichever order they arrived in".
        """

        def t(seconds: int) -> datetime:
            return self.BASE_TIME + timedelta(seconds=seconds)

        rows = []
        # (user, day): five check-ins per day keeps every session inside the
        # 4..10 length filter; 10 days per user keep all three splits
        # non-empty under the 6:2:2 chronological cut.
        for user in ("zara", "alice", "ming"):
            for day in range(10):
                for k in range(5):
                    sec = day * 86400 + k * 60
                    rows.append((user, t(sec), 40.0 + day, -105.0 + k, f"l{k}"))
        # Same-second tie for alice on day 0: loc "a0" shares the second of
        # loc "l2" (sec 120) at a different place.  Listed at the END of the
        # frame although it sorts FIRST by the loc_id tie key, so the correct
        # output order cannot be "whichever order the rows arrived in".
        rows.append(("alice", t(120), 40.0, -105.0, "a0"))
        return pl.DataFrame(
            rows,
            schema={
                "user_id": pl.Utf8,
                "check_in_time": pl.Datetime("us"),
                "lat": pl.Float64,
                "lng": pl.Float64,
                "loc_id": pl.Utf8,
            },
        )

    def _build_splits(self, samples, checkins: pl.DataFrame):
        sessions = samples.build_sessions(samples.build_detail_df(checkins))
        return samples.split_sessions(sessions)

    @staticmethod
    def _digest(df: pl.DataFrame) -> str:
        h = hashlib.sha256()
        h.update(str(df.schema).encode("utf-8"))
        for row in df.rows():
            h.update(repr(row).encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()

    def test_double_build_emits_digest_equal_products(self, samples, tied_checkins):
        first = self._build_splits(samples, tied_checkins)
        second = self._build_splits(samples, tied_checkins)
        for name, df_a, df_b in zip(("train", "val", "test"), first, second):
            assert self._digest(df_a) == self._digest(df_b), (
                f"the {name} product must be digest-identical across two "
                "builds of the same input (row order may only depend on the "
                "data, never on thread or hash order)"
            )

    def test_users_emit_in_sorted_order(self, samples, tied_checkins):
        for df in self._build_splits(samples, tied_checkins):
            emitted = df["user_id"].unique(maintain_order=True).to_list()
            assert emitted == sorted(emitted), (
                "user order in every emitted split must equal sorted order "
                f"(set-iteration order would make it hash-seed dependent); "
                f"got {emitted}"
            )

    def test_preparation_face_has_no_unordered_set_conversion(self):
        """The TULER user_map disease must not migrate onto this face: no
        ``list(set(...))`` (a set-to-sequence conversion whose order flows
        into emitted row/label order).
        """
        face = SAMPLES_PY.read_text(encoding="utf-8")
        offenders = re.findall(r"list\(\s*set\(", face)
        assert not offenders, (
            "stlstm sample preparation must not convert a set to a sequence "
            f"(iteration order is PYTHONHASHSEED-dependent); found {offenders}"
        )
