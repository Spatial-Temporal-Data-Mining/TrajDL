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

"""Digest guards for the code-form CTLE goldens (zero-binary fixture program).

``gold_ctle.py`` replaced the five ``fixtures/ctle/*.pt`` blobs: four small
families are fully inlined (form A) and the erpp predictor weights are frozen
as shape/dtype/sha256 + corner slices (form B).  At conversion time every
inline tensor was proven ``torch.equal`` to its blob and every digest pin was
proven equal to the blob bytes (equivalence gate: the contributor-zone ctle
gold freezer run in check mode).

These tests run in the default (non-slow) gate so a later edit of any literal
in ``gold_ctle.py`` -- one changed digit -- fails here loudly instead of
silently shifting the ``-m slow`` parity consumers.  They also enforce the
family-wide zero-binary ruling: no tensor-serialization blob may come back
under ``fixtures/ctle/``, and no gold tensor may exist without a digest pin.

Contributor-zone tooling: the generators and probes these goldens were
captured with live in the contributor zone of the source repository and are
not part of the release; refreshing these goldens requires them.
"""

import hashlib
from pathlib import Path

import pytest
import torch

from py_tests.algorithms.parity import gold_ctle

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "ctle"

BINARY_SUFFIXES = (".pt", ".pth", ".npz", ".npy", ".pkl")


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().numpy().tobytes()).hexdigest()


def _tensor_paths(payload, prefix=()):
    """Dotted-key paths of every tensor inside a payload dict tree."""
    for key, value in payload.items():
        path = prefix + (key,)
        if torch.is_tensor(value):
            yield path
        elif isinstance(value, dict):
            yield from _tensor_paths(value, path)


def test_ctle_fixture_dir_has_no_binary_blobs():
    """The zero-binary ruling: the ctle family ships code-form goldens only."""
    if not FIXTURE_DIR.exists():
        return
    offenders = [p.name for p in FIXTURE_DIR.rglob("*") if p.suffix in BINARY_SUFFIXES]
    assert not offenders, f"binary fixtures returned under {FIXTURE_DIR}: {offenders}"


def test_digest_registry_covers_every_gold_tensor():
    """No gold tensor may exist without a digest pin (and no stale pins)."""
    for name, builder in gold_ctle.GOLD_FIXTURES.items():
        live = set(_tensor_paths(builder()))
        pinned = set(gold_ctle.GOLD_SHA256[name])
        assert live == pinned, (
            f"{name}: digest registry drifted from the payload "
            f"(missing={sorted(live - pinned)}, stale={sorted(pinned - live)})"
        )


@pytest.mark.parametrize("name", sorted(gold_ctle.GOLD_FIXTURES))
def test_gold_literals_match_pinned_digests(name):
    """float32 repr round-trip + literal-drift guard, per tensor.

    The digest of the tensor rebuilt from the module literals must equal the
    digest recorded from the original blob bytes at conversion time.
    """
    payload = gold_ctle.GOLD_FIXTURES[name]()
    for path, pinned in gold_ctle.GOLD_SHA256[name].items():
        node = payload
        for part in path:
            node = node[part]
        actual = _sha256(node)
        assert actual == pinned, (
            f"{name}/{'.'.join(path)}: gold literal drifted from the pinned "
            f"digest (pinned {pinned}, got {actual}) -- the parity consumers "
            "of this golden are now keyed on different bytes; re-capture "
            "deliberately against the reference implementation, never here."
        )


@pytest.mark.parametrize("key", sorted(gold_ctle.ERPP_WEIGHT_GOLD))
def test_erpp_weight_gold_form_b_contract_shape(key):
    """Form-B records are internally exact (digest/slices/shape/dtype)."""
    spec = gold_ctle.ERPP_WEIGHT_GOLD[key]
    digest = spec["sha256"]
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    assert spec["dtype"] == "torch.float32"
    ndim = len(spec["shape"])
    assert ndim in (1, 2)
    for probe, values in spec["slices"].items():
        assert values, key
        assert all(isinstance(v, float) for v in values), key
        assert probe.startswith("t["), key
        assert (ndim == 1) == (probe.count(",") == 0), (key, probe)


def test_erpp_recorded_output_shape():
    """The archived author-side slice is the (3, 5) grid it claims to be."""
    grid = gold_ctle.ERPP_RECORDED_OUTPUT
    assert len(grid) == 3 and all(len(row) == 5 for row in grid)
    assert all(isinstance(v, float) for row in grid for v in row)
