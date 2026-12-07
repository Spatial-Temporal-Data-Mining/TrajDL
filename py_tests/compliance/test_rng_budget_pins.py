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

"""SD-3 RNG-budget pins: the default-generator consumption ledger (ruling 14).

Normative rule (SD-3): the RNG
consumption sequence is part of the seed contract.  Any construction/setup
change that adds, removes, or moves default-generator draws — even a
value-preserving one — is a protocol shift requiring explicit declaration
and evidence.  The gate that institutionalizes the tale w2v finetune bisect
(commit ``3c2f416``, report ``sdd-audit-fix-20261201/tale-bisect-report.md``):
dropping the forest aux parameters at finetune construction removed
~3.25M default-generator draws *before* the predictor init and every
per-epoch ``randperm``, shifting the whole downstream stream — both sides
bitwise-deterministic within themselves, the seed-42 bitwise anchor broken
across, and single-step loss+grads ``torch.equal`` structurally blind to it
(the aux outputs are never consumed downstream, so the single forward the
old evidence compared was bit-identical on both sides).

What a pin is
-------------

A **generator pin** seeds the torch default generator with the fixed pin
seed, replays a named construction sequence exactly as production would
order it, and digests ``sha256(torch.default_generator.get_state())`` —
the terminal state of the consumed Philox stream.  Two sequences with the
same pin digest consumed the same stream budget; one added, removed, or
moved draw changes the digest and goes red naming the pin.  Unlike a
single-step equivalence assertion this observes the *stream*, which is
what decides every later draw in a real ``fit`` (predictor init, shuffle
order, dropout).

An **epoch-0 proxy pin** additionally replays the run-level chain in
miniature — construction → epoch-0 ``randperm`` (the ``RandomSampler``
analog) → one deterministic batch → training loss — and pins the pair
``(sha256(loss bits), generator digest)``.  It is the fast-tier stand-in
for the run-level epoch-0 aggregate-loss fingerprint of the evidence
standard for hot-path/contract refactors; the true epoch-0
(tale w2v_ns seed-42 ``[epoch 0 train-end] train_loss``, historical
6.997523 → post-shift 6.546901 on L20 / 6.534555 on V100) needs the full
NYC corpus and a training run, so it stays a benchmark-tier face,
registered as such in the test-tier policy — never a silently-skipped pytest
tooth (R4 parity_gold slow-registration precedent: a pytest tier marks
only hermetic genuinely-slow points).

Ledger semantics (closed ledger per the house census convention of
``test_dr1_pickle_ratchet.py`` / the [20] skip registry):

* ``(name -> pinned digest)``, exact both ways: a ledger row without a
  registered sequence is red, a registered sequence without a row is red;
* **registering a pin** = add the construction to ``CONSTRUCTION_SEQUENCES``
  (or ``EPOCH0_SEQUENCES``), compute the digest once with
  ``rng_budget_digest(SEED, fn)`` under the pinned torch version, and land
  it as a row whose note names the face and the ``SD-3`` clause;
* a legitimate protocol shift re-anchors the row **in the same commit**
  and must say so (SD-3 requires declaration + evidence, never a silent
  digest bump);
* digests are torch-version-scoped like parity goldens (pinned here at
  torch 2.6.0 Philox): a torch major bump re-anchors the whole ledger in
  one declared commit;
* every row's note must carry the ``SD-3`` provenance tag (non-vacuity,
  mirrors the DR1 door-tag tooth).

Teeth in this file: the forest/forest-``None`` arm pair *is* the historical
``3c2f416`` shift and must keep producing different pin digests and
different epoch-0 proxy losses (discrimination proof); a planted extra
``torch.rand`` draw must turn exactly the mutated pin red, named; pins
must actually execute (non-None artifacts, pairwise-distinct digests,
seed-sensitivity canary).  The CUDA arm pins the default CUDA generator's
Philox state after a fixed protocol draw (device-side streams feed
train-time dropout); it is gated by a ``skipif`` registered in the [20]
skip-policy registry — reported, never silent.
"""

import hashlib
import struct
from collections import namedtuple
from typing import Any, Callable, Dict, Tuple

import pytest
import torch
import torch.nn.functional as F
from trajdl import LocSeq
from trajdl.algorithms.embeddings.tale import SliceHuffmanForest, TaleEmbedding
from trajdl.algorithms.embeddings.w2v import NS as TrajdlNS
from trajdl.algorithms.loc_pred.gru import GruLocPredictor
from trajdl.algorithms.tale import TaleTrainingFramework
from trajdl.common.samples import NextLocPredSample
from trajdl.tokenizers import LocSeqTokenizer

#: The house pin seed (matches the tale seed-42 bitwise anchor).
SEED = 42

# Construction sizes for the synthetic-but-realistic pin faces: a 9-token
# tokenizer, a time-sliced Huffman forest, embedding dim 8.  Values do not
# matter; determinism and realism of the draw *sequence* do.
_PIN_DIM = 8
_PIN_HIDDEN = 8
_EPOCH0_POOL = 32
_EPOCH0_BATCH = 4
_CUDA_DRAWS = 4096

_NEEDS_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device absent — the default CUDA generator stream cannot be replayed",
)


# ---------------------------------------------------------------------------
# The reusable helper: future slices register pins through this.
# ---------------------------------------------------------------------------

RngBudget = namedtuple("RngBudget", "digest stream_cursor artifact")


def default_generator_digest() -> str:
    """sha256 over the CPU default generator's serialized Philox state."""
    state = torch.default_generator.get_state().numpy().tobytes()
    return hashlib.sha256(state).hexdigest()


def default_generator_cursor() -> int:
    """Diagnostic-only readout of the Philox stream cursor (state bytes
    [16:24) under torch 2.6's CPU serialization).  Used in failure messages
    to show *how far* the stream moved; the pin itself is the digest.
    """
    state = torch.default_generator.get_state().numpy().tobytes()
    return struct.unpack("<Q", state[16:24])[0]


def rng_budget_digest(seed: int, construction: Callable[[], Any]) -> RngBudget:
    """Replay ``construction()`` from a freshly seeded default generator and
    digest the terminal stream state.

    Register a new pin by wrapping the production construction sequence in a
    zero-argument callable (same order production runs it in), calling this
    helper once under the pinned torch version, and landing the returned
    digest as a ``PIN_LEDGER`` row with an ``SD-3``-tagged note.
    """
    torch.manual_seed(seed)
    cursor_before = default_generator_cursor()
    artifact = construction()
    return RngBudget(
        digest=default_generator_digest(),
        stream_cursor=default_generator_cursor() - cursor_before,
        artifact=artifact,
    )


# ---------------------------------------------------------------------------
# Deterministic fixtures for the pin sequences (no external data, C1/C2).
# ---------------------------------------------------------------------------


def _pin_tokenizer() -> LocSeqTokenizer:
    seqs = [LocSeq.from_list([str(i % 7) for i in range(24)], entity_id="u")]
    return LocSeqTokenizer.fit(splits=[seqs], count_start_end_token=True)


def _pin_forest(tokenizer: LocSeqTokenizer) -> SliceHuffmanForest:
    encoded = tokenizer.encode_locseq(
        loc_seq=[str(i % 7) for i in range(24)], return_as="py"
    )
    timestamps = [i * 3600 for i in range(24)]
    return SliceHuffmanForest([encoded], [timestamps], slice_len=240, influ_len=0)


def _pin_epoch0_batch(tokenizer: LocSeqTokenizer, rows: torch.Tensor):
    """Deterministic mini-pool sliced by the epoch-0 shuffle draw.  Pool
    contents are arithmetic (no RNG); which rows land in the batch is
    decided entirely by the ``randperm`` stream position.
    """
    v = len(tokenizer)
    full_seq = torch.stack(
        [
            torch.LongTensor([(int(r) * 7 + k * 3) % (v - 1) + 1 for k in range(4)])
            for r in rows
        ]
    )
    trg_seq = torch.LongTensor([[(int(r) * 5 + 1) % (v - 1) + 1] for r in rows])
    return NextLocPredSample(
        full_seq=full_seq,
        valid_len=torch.LongTensor([4] * len(rows)),
        trg_seq=trg_seq,
        ts_src=torch.zeros(len(rows), 4, dtype=torch.long),
        pre_len=1,
    )


def _epoch0_proxy_arm(with_forest: bool) -> torch.Tensor:
    """Miniature epoch-0 of the tale w2v finetune construction chain:
    embedding build -> predictor build -> shuffle draw -> one-batch loss.

    ``with_forest=True`` replays the pre-``3c2f416`` finetune construction,
    which allocated (and zeroed) the hierarchical-softmax aux parameters
    even for the finetune arm that never consumes their outputs — the
    value-preserving draw storm (~3.25M historical draws; scaled here by
    the pin forest) that moved predictor weights and the epoch-0 shuffle.
    ``with_forest=False`` is the ratified arm.  token_emb rows are
    bit-identical between arms by construction (aux draws happen after the
    token table is initialized and zeroed after their own draws); what
    differs is everything the stream feeds afterwards — exactly the
    bisected failure mode.
    """
    tokenizer = _pin_tokenizer()
    forest = _pin_forest(tokenizer) if with_forest else None
    emb = TaleEmbedding(tokenizer, embedding_dim=_PIN_DIM, forest=forest)
    predictor = GruLocPredictor(
        emb,  # injected exactly as TaleTrainingFramework does in production
        embedding_dim=_PIN_DIM,
        hidden_size=_PIN_HIDDEN,
        tokenizer=tokenizer,
        dropout=0.0,
    )
    perm = torch.randperm(_EPOCH0_POOL)  # RandomSampler analog for epoch 0
    batch = _pin_epoch0_batch(tokenizer, perm[:_EPOCH0_BATCH])
    logits = predictor(batch.full_seq, batch.valid_len, batch.pre_len, batch.ts_src)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), batch.trg_seq.reshape(-1)
    )
    return loss.detach().clone()


# ---------------------------------------------------------------------------
# The pin ledger (closed census; only-re-anchor-in-the-same-declared-commit).
# ---------------------------------------------------------------------------

CONSTRUCTION_SEQUENCES: Dict[str, Callable[[], Any]] = {
    # The 3c2f416 pair: finetune arm (forest=None, ratified) vs the era arm
    # that built the aux parameters.  Their pin digests differing IS the
    # historical protocol shift remaining visible to the machine.
    "tale_finetune_embedding_forest_none": lambda: TaleEmbedding(
        _pin_tokenizer(), embedding_dim=_PIN_DIM, forest=None
    ),
    "tale_pretrain_embedding_forest": lambda: TaleEmbedding(
        _pin_tokenizer(),
        embedding_dim=_PIN_DIM,
        forest=_pin_forest(_pin_tokenizer()),
    ),
    # The full finetune face: predictor head + framework assembly after the
    # embedding construction (what a real finetune fit() sees at setup).
    "tale_finetune_frame_gru_head": lambda: TaleTrainingFramework(
        tokenizer=_pin_tokenizer(),
        embedding_dim=_PIN_DIM,
        mode="train",
        predictor=GruLocPredictor(
            embedding_dim=_PIN_DIM,
            hidden_size=_PIN_HIDDEN,
            tokenizer=_pin_tokenizer(),
            dropout=0.0,
        ),
    ),
    # The w2v_ns asset face (ASSET_SEED side of the same tale chain: the
    # base embedding whose seed-42 anchor 383.06483 never moved).
    "w2v_ns_asset_construction": lambda: TrajdlNS(
        num_vocab=64, embed_dimension=_PIN_DIM
    ),
}

EPOCH0_SEQUENCES: Dict[str, Callable[[], torch.Tensor]] = {
    "tale_finetune_epoch0_proxy_current": lambda: _epoch0_proxy_arm(False),
    "tale_finetune_epoch0_proxy_era_replay": lambda: _epoch0_proxy_arm(True),
}

#: (name, sha256 of the CPU default-generator state after the sequence, note).
#: Digests taken under torch 2.6.0 on the 2026-12-03 tip, seed 42.
PIN_LEDGER: Tuple[Tuple[str, str, str], ...] = (
    (
        "tale_finetune_embedding_forest_none",
        "aed53e3fc05c3946fa1f3005cea6c9b3b6382b3553276cc95e82f57b48411826",
        "SD-3:TALE finetune embedding arm (forest=None) — the ratified "
        "post-3c2f416 stream; tale w2v seed-42 anchor era for the finetune face",
    ),
    (
        "tale_pretrain_embedding_forest",
        "6ed52db8b72b5378f2b2f706041821c8ec780fdc82887ccd3874461cde36b838",
        "SD-3:TALE pretrain embedding arm (forest built) — also the era "
        "finetune construction shape before 3c2f416; the aux-parameter draw "
        "block this pin and the forest=None arm discriminate",
    ),
    (
        "tale_finetune_frame_gru_head",
        "9bb2f1444d80f7102d534b0db744a7208dd1df4651a35de5b00dcafb6bbd57b2",
        "SD-3:TALE finetune framework face (GRU author-protocol head + "
        "framework assembly); downstream predictor init lives on this stream",
    ),
    (
        "w2v_ns_asset_construction",
        "f3e13fc59efa61c92a165c0f37f546267c732b8fb7a55d66683fcac311ce1dc8",
        "SD-3:w2v NS asset-layer construction (ASSET_SEED face shared by "
        "tale/stlstm/tuler bases; asset stream must not absorb setup drift)",
    ),
)

#: (name, (sha256 of the loss float32 bits, generator digest), note).
EPOCH0_LEDGER: Tuple[Tuple[str, Tuple[str, str], str], ...] = (
    (
        "tale_finetune_epoch0_proxy_current",
        (
            "b1523270dc90ace520b805ed21de51c51100dbfd85c7c8cf9117096efd7889aa",
            "95ef84c85bf3e0b5abe3da90dfb4ab0712d948ec9b42df6ddf87382982a30770",
        ),
        "SD-3:epoch-0 aggregate-loss proxy of the tale w2v finetune chain "
        "(mini epoch-0 loss 3.5034456); run-level true epoch-0 stays "
        "benchmark-tier (test_strategy §13)",
    ),
    (
        "tale_finetune_epoch0_proxy_era_replay",
        (
            "60990518737ab74896453b3bc135437bcab49896849eb2a18bba756e6f7febd5",
            "cbfc274e42c7aa9e3fafe99f6220fce30c5a37d2f9d3fb86794300ac6984b035",
        ),
        "SD-3:era-replay of the same proxy through the pre-3c2f416 "
        "construction (aux draws present; mini epoch-0 loss 3.6703384 — "
        "different batch + predictor stream, same-shape miniature of "
        "6.997523→6.546901); pinned so the discrimination evidence itself "
        "cannot rot into a self-reflexive comparison",
    ),
)

#: The default CUDA generator's Philox state after the fixed protocol draw
#: (torch.manual_seed(42) + one torch.rand(4096, device="cuda") launch).
#: Kept out of the CPU ledger because it executes only on CUDA hosts.
CUDA_PIN = (
    "cuda_default_generator_after_protocol_draw",
    "a74dafa0d9664c13c356885986b5087a6c8e62d78244b58e334db4c3ca063b0b",
    "SD-3:device-side stream protocol (train-time dropout lives here)",
)

_LEDGER_TAG = "SD-3"


# ---------------------------------------------------------------------------
# Comparison kernel shared by the live guard and the teeth.
# ---------------------------------------------------------------------------


def _generator_pin_verdict(
    name: str, pinned: str, construction: Callable[[], Any], seed: int = SEED
) -> str:
    """Empty string when the pin holds; a named failure message otherwise."""
    result = rng_budget_digest(seed, construction)
    if result.digest == pinned:
        return ""
    return (
        f"RNG-budget pin {name!r} drifted: the default-generator stream "
        f"state after the sequence changed (seed {seed}, "
        f"cursor moved {result.stream_cursor}). "
        f"pinned={pinned}\nactual  ={result.digest}\n"
        "The construction sequence consumed a different draw budget — "
        "per seed_standard §4.3 this is a protocol shift: restore the "
        "stream, or re-anchor this row in the same commit WITH a declared "
        "protocol-shift note and evidence."
    )


def _epoch0_pin_verdict(
    name: str,
    pinned: Tuple[str, str],
    sequence: Callable[[], torch.Tensor],
    seed: int = SEED,
) -> str:
    torch.manual_seed(seed)
    loss = sequence()
    loss_sha = hashlib.sha256(loss.numpy().tobytes()).hexdigest()
    gen = default_generator_digest()
    if (loss_sha, gen) == tuple(pinned):
        return ""
    return (
        f"epoch-0 fingerprint pin {name!r} drifted (seed {seed}):\n"
        f"  loss bits  pinned={pinned[0]} actual={loss_sha}\n"
        f"  generator  pinned={pinned[1]} actual={gen}\n"
        "Construction -> shuffle -> one-batch-loss moved: the run-level "
        "aggregate changed (seed_standard §4.3 / test_strategy §13)."
    )


# ---------------------------------------------------------------------------
# Live guards.
# ---------------------------------------------------------------------------


def test_generator_pins_match_ledger():
    """Every registered construction replays to its pinned digest."""
    problems = [
        _generator_pin_verdict(name, pinned, CONSTRUCTION_SEQUENCES[name])
        for name, pinned, _note in PIN_LEDGER
    ]
    problems = [p for p in problems if p]
    assert not problems, "\n".join(problems)


def test_epoch0_fingerprints_match_ledger():
    """The miniature construction -> shuffle -> one-batch chain replays
    bitwise: epoch-0 aggregate-loss evidence in the fast tier.
    """
    problems = [
        _epoch0_pin_verdict(name, pinned, EPOCH0_SEQUENCES[name])
        for name, pinned, _note in EPOCH0_LEDGER
    ]
    problems = [p for p in problems if p]
    assert not problems, "\n".join(problems)


@_NEEDS_CUDA
def test_cuda_default_generator_pin():
    """Device-side protocol arm: manual_seed(42) + one fixed protocol draw
    leaves the default CUDA generator at the pinned Philox state, and the
    digest responds to an extra draw (the pin is armed, not decoration).
    """
    torch.manual_seed(SEED)
    torch.rand(_CUDA_DRAWS, device="cuda")
    actual = hashlib.sha256(
        torch.cuda.default_generators[0].get_state().cpu().numpy().tobytes()
    ).hexdigest()
    assert actual == CUDA_PIN[1], (
        f"RNG-budget pin {CUDA_PIN[0]!r} drifted: pinned={CUDA_PIN[1]} "
        f"actual={actual} — device-stream protocol shift (seed_standard §4.3)"
    )
    torch.rand(_CUDA_DRAWS, device="cuda")  # planted extra draw
    moved = hashlib.sha256(
        torch.cuda.default_generators[0].get_state().cpu().numpy().tobytes()
    ).hexdigest()
    assert moved != actual, (
        "the CUDA digest did not move after an extra protocol draw — the "
        "state readout is vacuous; the pin proves nothing"
    )


# ---------------------------------------------------------------------------
# Closed-ledger census + non-vacuity (house ratchet shape).
# ---------------------------------------------------------------------------

PIN_LEDGER_NAMES = tuple(n for n, _p, _note in PIN_LEDGER)
EPOCH0_LEDGER_NAMES = tuple(n for n, _p, _note in EPOCH0_LEDGER)


def test_pin_ledgers_are_closed_census():
    """Exact both ways: ledger rows <-> registered sequences, for both
    ledgers; every note carries the SD-3 provenance tag.
    """
    assert set(PIN_LEDGER_NAMES) == set(CONSTRUCTION_SEQUENCES), (
        "the generator pin ledger and the registered construction sequences "
        f"diverged: ledger-only={sorted(set(PIN_LEDGER_NAMES) - set(CONSTRUCTION_SEQUENCES))} "
        f"sequence-only={sorted(set(CONSTRUCTION_SEQUENCES) - set(PIN_LEDGER_NAMES))} — "
        "register or retire the row in the same commit"
    )
    assert set(EPOCH0_LEDGER_NAMES) == set(EPOCH0_SEQUENCES), (
        "the epoch-0 fingerprint ledger and the registered proxy sequences "
        f"diverged: ledger-only={sorted(set(EPOCH0_LEDGER_NAMES) - set(EPOCH0_SEQUENCES))} "
        f"sequence-only={sorted(set(EPOCH0_SEQUENCES) - set(EPOCH0_LEDGER_NAMES))}"
    )
    assert all(
        _LEDGER_TAG in note for *_r, note in PIN_LEDGER
    ), "a generator pin lost its SD-3 provenance tag"
    assert all(
        _LEDGER_TAG in note for *_r, note in EPOCH0_LEDGER
    ), "an epoch-0 fingerprint pin lost its SD-3 provenance tag"
    assert len(PIN_LEDGER) + len(EPOCH0_LEDGER) >= 6, (
        "pin census below the seeded floor (4 generator + 2 epoch-0): the "
        "ledger was hollowed out"
    )


PIN_LEDGER_NAMES = tuple(n for n, _p, _note in PIN_LEDGER)
EPOCH0_LEDGER_NAMES = tuple(n for n, _p, _note in EPOCH0_LEDGER)


def test_teeth_forest_pair_discriminates_the_historical_shift():
    """The pin pair (forest=None vs forest) IS the 3c2f416 face: the aux
    construction must keep consuming a strictly larger stream budget, and
    the epoch-0 proxy losses of the two arms must differ — the machine
    statement that the tooth catches the culprit class.  If someone made
    the arms stream-equal again this test names the collapse.
    """
    fin = rng_budget_digest(
        SEED, CONSTRUCTION_SEQUENCES["tale_finetune_embedding_forest_none"]
    )
    pre = rng_budget_digest(
        SEED, CONSTRUCTION_SEQUENCES["tale_pretrain_embedding_forest"]
    )
    assert fin.digest != pre.digest, (
        "the forest/forest=None arms consumed the SAME stream — the "
        "aux-draw block that 3c2f416 removed has collapsed; the ledger can "
        "no longer discriminate the historical shift"
    )
    assert pre.stream_cursor > fin.stream_cursor, (
        f"expected the forest arm to consume a larger Philox cursor delta "
        f"(aux init + zero-fill draws), got pre={pre.stream_cursor} "
        f"fin={fin.stream_cursor}"
    )
    torch.manual_seed(SEED)
    loss_now = EPOCH0_SEQUENCES["tale_finetune_epoch0_proxy_current"]()
    torch.manual_seed(SEED)
    loss_era = EPOCH0_SEQUENCES["tale_finetune_epoch0_proxy_era_replay"]()
    assert not torch.equal(loss_now, loss_era), (
        "epoch-0 proxy losses identical across the arms — the miniature "
        "run-level discriminator went blind (single-step equality's blind "
        "spot reopened)"
    )


def test_teeth_planted_extra_draw_goes_red_named():
    """Mutation teeth: exactly one extra default-generator draw inside a
    construction must turn that pin (and only that pin) red, named — the
    same kernel the live guard runs.
    """
    clean = CONSTRUCTION_SEQUENCES["tale_finetune_frame_gru_head"]

    def mutated() -> Any:
        out = clean()
        torch.rand(1)  # planted: one extra draw at construction tail
        return out

    pinned = {name: p for name, p, _note in PIN_LEDGER}
    verdict = _generator_pin_verdict(
        "tale_finetune_frame_gru_head",
        pinned["tale_finetune_frame_gru_head"],
        mutated,
    )
    assert (
        "tale_finetune_frame_gru_head" in verdict
    ), "a planted extra draw did NOT move the frame pin — tooth vacuous"
    # And the unmutated sibling pin stays green on the same kernel.
    green = _generator_pin_verdict(
        "w2v_ns_asset_construction",
        pinned["w2v_ns_asset_construction"],
        CONSTRUCTION_SEQUENCES["w2v_ns_asset_construction"],
    )
    assert green == "", f"the control pin went red without a mutation: {green}"

    def mutated_epoch0() -> torch.Tensor:
        torch.rand(1)  # planted: a setup draw before the construction
        return _epoch0_proxy_arm(False)

    pinned0 = {name: p for name, p, _note in EPOCH0_LEDGER}
    verdict0 = _epoch0_pin_verdict(
        "tale_finetune_epoch0_proxy_current",
        pinned0["tale_finetune_epoch0_proxy_current"],
        mutated_epoch0,
    )
    assert "tale_finetune_epoch0_proxy_current" in verdict0, (
        "a planted extra draw did NOT move the epoch-0 fingerprint — the "
        "run-level proxy tooth is vacuous"
    )


def test_liveness_pins_execute_and_digests_are_distinct():
    """No vacuous pins: every construction returns a live artifact, all pin
    digests are pairwise distinct, and the digest reacts to the seed knob
    (the same state digest under seed 42 and 43 would mean the seeding or
    the state readout is dead).
    """
    digests = {}
    for name, fn in CONSTRUCTION_SEQUENCES.items():
        result = rng_budget_digest(SEED, fn)
        assert result.artifact is not None, f"pin {name} produced no artifact"
        digests[name] = result.digest
    assert len(set(digests.values())) == len(
        digests
    ), f"pin collision — two faces share a stream digest: {digests}"
    base = rng_budget_digest(SEED, CONSTRUCTION_SEQUENCES["w2v_ns_asset_construction"])
    other = rng_budget_digest(43, CONSTRUCTION_SEQUENCES["w2v_ns_asset_construction"])
    assert base.digest != other.digest, (
        "seed 42 and seed 43 produced the same stream digest — seeding is "
        "not reaching the default generator"
    )
