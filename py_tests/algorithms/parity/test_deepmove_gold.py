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
"""Integrity gates for the DeepMove code-form goldens (gold_deepmove).

Three duties, all in the fast tier (no model runs):

* ``test_gold_literals_match_pinned_digests`` recomputes every digest in
  ``gold_deepmove.LITERAL_PINS`` from the literal module itself.  The pins
  were taken over the original blob tensors' raw bytes before those blobs
  were deleted, so this is simultaneously the float32-decimal round-trip
  assertion and the guard against silently editing an inline golden.
* ``test_grad_probe_golds_match_pins`` checks the form-B surfaces: each
  digest + row-probe expectation carries exactly the shape, dtype and
  ``GRAD_PROBE_PINS`` sha registered for its key, and its inline probe rows
  reproduce their share of the captured bytes... which the third test proves
  against the blob itself while the blob exists.
* ``test_goldens_equal_committed_blobs`` is the zero-binary guard and the
  regeneration re-check in one: while the fixture dir is binary-free — the
  shipped-tree state, since the blobs were deleted with the code-form
  migration — it asserts no ``.pt`` / ``.npz`` / ``.pkl`` crept back (a
  committed stale blob can no longer hide behind a silent skip; it now
  enters the bitwise comparison and fails loudly if it drifts).  A
  contributor who regenerates the fixtures (contributor-layer generator)
  gets a bit-for-bit re-check of these goldens — inline literals and probe
  rows alike — against the fresh capture before the digests are re-pinned.
  (Ledger-sync wave 2026-12-02: this used to ``pytest.skip`` while the blob
  was absent, a permanently-true gate — not 紧 under the [20] skip policy,
  which requires fixture drift to fail loudly.)
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from py_tests.algorithms.parity import gold_deepmove

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "deepmove"

#: Zero-binary ruling (R-program): no binary fixture may live (or come back)
#: under the code-form families' fixture dirs.
BINARY_SUFFIXES = {".pt", ".npz", ".pkl"}

BLOBS = {
    "attn_energy": (
        FIXTURE_DIR / "attn_energy.pt",
        gold_deepmove.attn_energy_cases_fixture,
    ),
    "mean_pool": (
        FIXTURE_DIR / "mean_pool.pt",
        gold_deepmove.mean_pool_fixture,
    ),
    "forward_parity": (
        FIXTURE_DIR / "forward_parity.pt",
        gold_deepmove.forward_parity_fixture,
    ),
}


def _is_probe(obj):
    return isinstance(obj, dict) and obj.get("kind") == "digest+row-probes"


def _walk_leaves(obj, path=""):
    """Yield (path, leaf) pairs; probe dicts and tensors are leaves."""
    if isinstance(obj, torch.Tensor) or _is_probe(obj):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_leaves(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_leaves(v, f"{path}/{i}")
    else:
        yield path, obj


def test_gold_literals_match_pinned_digests():
    for key, (shape, dtype, sha) in gold_deepmove.LITERAL_PINS.items():
        arr = gold_deepmove.literal_array(key)
        assert arr.shape == shape, (key, arr.shape, shape)
        assert arr.dtype == np.dtype(dtype), (key, arr.dtype, dtype)
        got = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        assert got == sha, key


def test_grad_probe_golds_match_pins():
    fixture = gold_deepmove.forward_parity_fixture()
    seen = set()
    for mode, case in fixture.items():
        for pname, gold in case["expected_grads"].items():
            key = f"forward_parity::{mode}/expected_grads/{pname}"
            if not _is_probe(gold):
                assert key not in gold_deepmove.GRAD_PROBE_PINS, key
                continue
            assert key in gold_deepmove.GRAD_PROBE_PINS, key
            shape, sha = gold_deepmove.GRAD_PROBE_PINS[key]
            assert gold["shape"] == shape, key
            assert gold["dtype"] == "float32", key
            assert gold["sha256"] == sha, key
            rows = gold["rows"]
            assert set(rows) == {0, shape[0] // 2, shape[0] - 1}, key
            for r, probe in rows.items():
                assert probe.shape == (shape[1],), (key, r)
                assert probe.dtype == torch.float32, (key, r)
            seen.add(key)
    assert seen == set(
        gold_deepmove.GRAD_PROBE_PINS
    ), "GRAD_PROBE_PINS and the accessor probe golds drifted apart"


@pytest.mark.parametrize("name", sorted(BLOBS))
def test_goldens_equal_committed_blobs(name):
    blob_path, loader = BLOBS[name]
    if not blob_path.exists():
        # Shipped-tree state (zero-binary ruling): assert the family fixture
        # dir stays binary-free instead of skipping — the always-true skip
        # gate of the code-form migration was retired by the ledger-sync wave
        # ([20] 紧: a condition that is always true on the default face is not
        # a gate; drift must fail loudly).
        offenders = [
            p.name for p in FIXTURE_DIR.rglob("*") if p.suffix in BINARY_SUFFIXES
        ]
        assert (
            not offenders
        ), f"binary fixtures returned under {FIXTURE_DIR}: {offenders}"
        return
    captured = torch.load(blob_path, map_location="cpu", weights_only=True)
    gold = loader()
    cap_leaves = dict(_walk_leaves(captured))
    gold_leaves = dict(_walk_leaves(gold))
    assert set(cap_leaves) == set(gold_leaves), name
    for path, cap in cap_leaves.items():
        got = gold_leaves[path]
        if _is_probe(got):
            assert isinstance(cap, torch.Tensor), path
            assert cap.shape == got["shape"], (path, cap.shape, got["shape"])
            sha = hashlib.sha256(
                np.ascontiguousarray(cap.numpy()).tobytes()
            ).hexdigest()
            assert sha == got["sha256"], path
            for r, probe in got["rows"].items():
                assert torch.equal(cap[r], probe), (path, r)
        elif isinstance(cap, torch.Tensor):
            assert isinstance(got, torch.Tensor), path
            assert cap.shape == got.shape, (path, cap.shape, got.shape)
            assert cap.dtype == got.dtype, (path, cap.dtype, got.dtype)
            assert torch.equal(cap, got), path
        else:
            assert cap == got, (path, cap, got)
