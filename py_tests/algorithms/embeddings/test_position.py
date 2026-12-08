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

"""Bitwise oracle tests for the shared ``SinusoidalPE`` / ``FourierEncode``.

Every preset row of the WS5 design table (the contributor-layer design plan)
is checked against the
still-original legacy class it absorbs, using ``torch.equal`` throughout --
the design's 数值红线 is bitwise equality, not tolerance.  Oracles are trajdl's
own legacy modules only (never the anchor repo's copy*, TS-1 gate).
"""

import math

import numpy as np
import pytest
import torch
from trajdl.algorithms.embeddings.ctle import (
    PositionalEncoding as CtlePositionalEncoding,
)
from trajdl.algorithms.embeddings.ctle import TemporalEncoding as CtleTemporalEncoding
from trajdl.algorithms.embeddings.position import FourierEncode, SinusoidalPE
from trajdl.algorithms.trajcl.encoder import (
    PositionalEncoding as TrajclPositionalEncoding,
)
from trajdl.algorithms.trajmamba.encode import FourierEncode as MambaFourierEncode
from trajdl.algorithms.transfertraj.layers import (
    FourierEncode as TransferTrajFourierEncode,
)
from trajdl.algorithms.transfertraj.layers import (
    PositionalEncode as TransferTrajPositionalEncode,
)

# --------------------------------------------------------------------------
# Preset factories -- one per row of the WS5 preset table.  All preset
# parameters are written out explicitly (never relying on defaults here):
# these call shapes are exactly what the Tasks 2-5 compat shims will pass.
# --------------------------------------------------------------------------


def _ctle_pe_new(dim=32, max_len=100):
    return SinusoidalPE(
        dim,
        max_len,
        layout="interleaved",
        store="table",
        buffer_name="pe",
        table_shape="row_major",
        forward_mode="return",
        freq_variant="exp_neg_ratio",
    )


def _ctle_pe_legacy(dim=32, max_len=100):
    return CtlePositionalEncoding(embedding_dim=dim, max_len=max_len)


def _trajcl_pe_new(dim=8, dropout=0.1, maxlen=201):
    return SinusoidalPE(
        dim,
        maxlen,
        layout="interleaved",
        store="table",
        buffer_name="pos_embedding",
        table_shape="col_major_T1C",
        forward_mode="add_dropout",
        dropout=dropout,
        freq_variant="exp_mul_div",
    )


def _trajcl_pe_legacy(dim=8, dropout=0.1, maxlen=201):
    return TrajclPositionalEncoding(emb_size=dim, dropout=dropout, maxlen=maxlen)


def _transfertraj_pe_new(hidden_size=64):
    return SinusoidalPE(
        hidden_size,
        layout="halves",
        store="inv_freq",
        buffer_name="inv_freq",
        freq_variant="inv_pow",
    )


def _transfertraj_pe_legacy(hidden_size=64):
    return TransferTrajPositionalEncode(hidden_size=hidden_size)


def _ctle_te_new(embed_size=32):
    return FourierEncode(embed_size)


def _ctle_te_legacy(embed_size=32):
    return CtleTemporalEncoding(embedding_dim=embed_size)


def _transfertraj_fourier_new(embed_size=32):
    return FourierEncode(embed_size)


def _transfertraj_fourier_legacy(embed_size=32):
    return TransferTrajFourierEncode(embed_size=embed_size)


def _trajmamba_fourier_new(embed_size=32):
    return FourierEncode(embed_size)


def _trajmamba_fourier_legacy(embed_size=32):
    return MambaFourierEncode(embed_size=embed_size)


PRESETS = {
    "ctle_pe": (_ctle_pe_new, _ctle_pe_legacy),
    "trajcl_pe": (_trajcl_pe_new, _trajcl_pe_legacy),
    "transfertraj_pe": (_transfertraj_pe_new, _transfertraj_pe_legacy),
    "ctle_te": (_ctle_te_new, _ctle_te_legacy),
    "transfertraj_fourier": (_transfertraj_fourier_new, _transfertraj_fourier_legacy),
    "trajmamba_fourier": (_trajmamba_fourier_new, _trajmamba_fourier_legacy),
}
PRESET_IDS = list(PRESETS)


# --------------------------------------------------------------------------
# Layer 1: state_dict key-set + bitwise-initial-tensor equality
# --------------------------------------------------------------------------


@pytest.mark.parametrize("preset_id", PRESET_IDS)
def test_state_dict_keys_and_initial_tensors_match(preset_id):
    """Legacy-oracle key set and every initial tensor match bitwise."""
    new_factory, legacy_factory = PRESETS[preset_id]
    new = new_factory()
    legacy = legacy_factory()

    new_sd = new.state_dict()
    legacy_sd = legacy.state_dict()
    assert set(new_sd) == set(legacy_sd), preset_id
    for key in legacy_sd:
        assert new_sd[key].shape == legacy_sd[key].shape, (preset_id, key)
        assert new_sd[key].dtype == legacy_sd[key].dtype, (preset_id, key)
        assert torch.equal(new_sd[key], legacy_sd[key]), (preset_id, key)


def test_preset_buffer_shapes():
    """The (1,max_len,dim) vs (201,1,emb) vs (dim/2,) shape contract."""
    assert PRESETS["ctle_pe"][0]().state_dict()["pe"].shape == (1, 100, 32)
    assert PRESETS["trajcl_pe"][0]().state_dict()["pos_embedding"].shape == (201, 1, 8)
    assert PRESETS["transfertraj_pe"][0]().state_dict()["inv_freq"].shape == (32,)


def test_ctle_omega_init_from_numpy_is_bitwise_legacy():
    """``torch.from_numpy(...).float()`` == legacy ``torch.Tensor(np)`` bitwise.

    The plan allows an ``omega_init`` variant parameter *only if* this fails;
    it must not, so this test asserts and never tolerates.
    """
    for dim in (1, 7, 32, 64, 128):
        legacy = torch.Tensor(1 / 10 ** np.linspace(0, 9, dim))
        new = torch.from_numpy(1 / (10 ** np.linspace(0, 9, dim))).float()
        assert new.dtype == torch.float32
        assert torch.equal(legacy, new), dim


# --------------------------------------------------------------------------
# Layer 2: same-weights forward equality (torch.equal, bitwise)
# --------------------------------------------------------------------------


def test_forward_bitwise_ctle_pe():
    new = _ctle_pe_new()
    legacy = _ctle_pe_legacy()
    x = torch.randn(2, 9, 32)
    assert torch.equal(new(x), legacy(x))
    assert new(x).shape == (1, 9, 32)


def test_forward_bitwise_trajcl_pe_eval():
    new = _trajcl_pe_new(dim=4)
    legacy = _trajcl_pe_legacy(dim=4)
    x = torch.randn(17, 3, 4)
    new.eval()
    legacy.eval()
    assert torch.equal(new(x), legacy(x))


def test_forward_bitwise_trajcl_pe_train_dropout():
    """p=0.1 dropout path: re-seed identically before BOTH forwards."""
    new = _trajcl_pe_new(dim=4, dropout=0.1)
    legacy = _trajcl_pe_legacy(dim=4, dropout=0.1)
    x = torch.randn(17, 3, 4)
    new.train()
    legacy.train()
    torch.manual_seed(1234)
    out_new = new(x)
    torch.manual_seed(1234)
    out_legacy = legacy(x)
    assert torch.equal(out_new, out_legacy)
    # dropout is really on (a no-op module would fail this sanity guard)
    assert not torch.equal(out_new, x + legacy.pos_embedding[:17, :])


def test_forward_bitwise_transfertraj_pe_halves():
    new = _transfertraj_pe_new()
    legacy = _transfertraj_pe_legacy()
    pos_seq = torch.rand(2, 9, dtype=torch.float32) * 100.0
    assert torch.equal(new(pos_seq), legacy(pos_seq))
    assert new(pos_seq).shape == (2, 9, 64)


FOURIER_FORWARD_CASES = {
    # preset -> (legacy factory, [(rank-tag, input builder), ...])
    # ctle TE legacy always unsqueezes, so only its native rank-2 feed shape
    # is bitwise-comparable; the rank-3 shape is covered by the transfertraj/
    # trajmamba rows and cross-checked via ``ctle_te`` below.
    "ctle_te": (
        _ctle_te_legacy,
        [("int64_2d", lambda: torch.randint(0, 10**9, (2, 9)))],
    ),
    "transfertraj_fourier": (
        _transfertraj_fourier_legacy,
        [
            ("int64_2d", lambda: torch.randint(0, 10**9, (2, 9))),
            ("float_3d", lambda: torch.rand(2, 9, 1, dtype=torch.float32)),
        ],
    ),
    "trajmamba_fourier": (
        _trajmamba_fourier_legacy,
        [
            ("int64_2d", lambda: torch.randint(0, 10**9, (2, 9))),
            ("float_3d", lambda: torch.rand(2, 9, 1, dtype=torch.float32)),
        ],
    ),
}
FOURIER_FORWARD_IDS = [
    f"{preset}-{tag}"
    for preset, (_legacy_fac, cases) in FOURIER_FORWARD_CASES.items()
    for tag, _builder in cases
]


@pytest.mark.parametrize("case_id", FOURIER_FORWARD_IDS)
def test_forward_bitwise_fourier(case_id):
    preset, tag = case_id.split("-", 1)
    legacy_factory, builders = FOURIER_FORWARD_CASES[preset]
    x = dict(builders)[tag]()
    new = FourierEncode(32)
    legacy = legacy_factory()
    assert torch.equal(new(x), legacy(x))
    assert new(x).shape == (2, 9, 32)


def test_ctle_te_preset_matches_transfertraj_fourier_rank3():
    """Cross-preset: ctle-TE-compat defaults are bitwise transfertraj parity,
    including the rank-3 (B,T,1) feed the ctle legacy class never accepted.
    """
    x = torch.rand(2, 9, 1, dtype=torch.float32)
    new = _ctle_te_new()
    legacy = _transfertraj_fourier_legacy()
    assert torch.equal(new(x), legacy(x))


def test_ctle_te_rank3_delta_is_the_documented_unsqueeze_guard():
    """M-3: pin the disclosed intentional ctle-TE delta on a rank-3 feed.

    The ctle legacy class unsqueezes *unconditionally*, so a rank-3
    (B, T, 1) input broadcasts to rank-4 (B, T, 1, C); the shared module
    guards with ``if x.dim() < 3`` and stays rank-3 (B, T, C) at transfertraj
    parity.  This was so far only disclosed in the FOURIER_FORWARD_CASES
    comment -- asserted here, values still bitwise identical under squeeze.
    """
    x = torch.rand(2, 9, 1, dtype=torch.float32)
    new = _ctle_te_new()
    # Live legacy is now a compat shell (WS5 Task 2), so the oracle is a
    # frozen inline repro of its op order, fed by the shell's own omega/bias;
    # delta accepted per plan (zero live rank-3 consumers).
    shell = _ctle_te_legacy()

    def legacy(x):
        time_encode = x.unsqueeze(-1) * shell.omega.reshape(
            1, 1, -1
        ) + shell.bias.reshape(1, 1, -1)
        return shell.div_term * torch.cos(time_encode)

    assert new(x).shape == (2, 9, 32)
    assert legacy(x).shape == (2, 9, 1, 32)
    assert torch.equal(new(x), legacy(x).squeeze(2))


# --------------------------------------------------------------------------
# Default-argument and raw-table surface
# --------------------------------------------------------------------------


def test_defaults_are_the_ctle_preset():
    """Bare ``SinusoidalPE(dim, max_len)`` == legacy ctle PositionalEncoding."""
    new = SinusoidalPE(32, 100)
    legacy = _ctle_pe_legacy()
    assert set(new.state_dict()) == set(legacy.state_dict())
    assert torch.equal(new.state_dict()["pe"], legacy.state_dict()["pe"])
    x = torch.randn(2, 9, 32)
    assert torch.equal(new(x), legacy(x))


def test_raw_table_shape_matches_legacy_pre_materialisation():
    """``table_shape="raw"`` stores the (max_len, dim) table unshaped."""
    new = SinusoidalPE(32, 100, table_shape="raw")
    legacy = _ctle_pe_legacy()
    assert new.state_dict()["pe"].shape == (100, 32)
    assert torch.equal(new.state_dict()["pe"], legacy.state_dict()["pe"].squeeze(0))


@pytest.mark.parametrize("table_shape", ["raw", "col_major_T1C"])
def test_return_mode_forward_rejects_non_row_major_tables(table_shape):
    """M-1: return-mode forward is pinned to the row_major (1,T,C) contract.

    No legacy class ever forwarded the un-unsqueezed rank-2 table (ctle) or
    a time-first table (trajcl) in return mode, so there is no bitwise
    oracle to reproduce -- the old ``buffer[: x.size(0), :]`` fall-through
    sliced a (max_len, dim) table along the *batch* axis of a (B, T, C)
    feed.  Those shapes stay valid storage materialisations, but forward
    must fail loudly instead of guessing a slice axis.
    """
    pe = SinusoidalPE(32, 100, table_shape=table_shape, forward_mode="return")
    with pytest.raises(ValueError, match="row_major"):
        pe(torch.randn(2, 9, 32))


# --------------------------------------------------------------------------
# Constructor-signature probes: the positional/keyword call shapes the
# Tasks 2-5 compat shims will translate their legacy signatures into.
# --------------------------------------------------------------------------


_PROBE_X_CTLS = torch.randn(2, 9, 32)
_PROBE_X_TRAJCL = torch.randn(17, 3, 8)
_PROBE_X_HALVES = torch.rand(2, 9, dtype=torch.float32) * 100.0
_PROBE_X_FOURIER = torch.randint(0, 10**9, (2, 9))

SHIM_PROBES = {
    # ctle shim: PositionalEncoding(embedding_dim, max_len), positional + kw
    "ctle_pe_positional": (
        lambda: SinusoidalPE(
            32,
            100,
            layout="interleaved",
            store="table",
            buffer_name="pe",
            table_shape="row_major",
            forward_mode="return",
            freq_variant="exp_neg_ratio",
        ),
        lambda: CtlePositionalEncoding(32, 100),
        _PROBE_X_CTLS,
    ),
    "ctle_pe_keyword": (
        lambda: SinusoidalPE(
            dim=32,
            max_len=100,
            layout="interleaved",
            store="table",
            buffer_name="pe",
            table_shape="row_major",
            forward_mode="return",
            freq_variant="exp_neg_ratio",
        ),
        lambda: CtlePositionalEncoding(embedding_dim=32, max_len=100),
        _PROBE_X_CTLS,
    ),
    # trajcl shim: PositionalEncoding(emb_size, dropout, maxlen=201)
    "trajcl_pe_positional": (
        lambda: SinusoidalPE(
            8,
            201,
            layout="interleaved",
            store="table",
            buffer_name="pos_embedding",
            table_shape="col_major_T1C",
            forward_mode="add_dropout",
            dropout=0.1,
            freq_variant="exp_mul_div",
        ),
        lambda: TrajclPositionalEncoding(8, 0.1),
        _PROBE_X_TRAJCL,
    ),
    "trajcl_pe_keyword": (
        lambda: SinusoidalPE(
            dim=8,
            max_len=201,
            layout="interleaved",
            store="table",
            buffer_name="pos_embedding",
            table_shape="col_major_T1C",
            forward_mode="add_dropout",
            dropout=0.1,
            freq_variant="exp_mul_div",
        ),
        lambda: TrajclPositionalEncoding(emb_size=8, dropout=0.1, maxlen=201),
        _PROBE_X_TRAJCL,
    ),
    # transfertraj shim: PositionalEncode(hidden_size)
    "transfertraj_pe_positional": (
        lambda: SinusoidalPE(
            64,
            layout="halves",
            store="inv_freq",
            buffer_name="inv_freq",
            freq_variant="inv_pow",
        ),
        lambda: TransferTrajPositionalEncode(64),
        _PROBE_X_HALVES,
    ),
    "transfertraj_pe_keyword": (
        lambda: SinusoidalPE(
            dim=64,
            layout="halves",
            store="inv_freq",
            buffer_name="inv_freq",
            freq_variant="inv_pow",
        ),
        lambda: TransferTrajPositionalEncode(hidden_size=64),
        _PROBE_X_HALVES,
    ),
    # Fourier shims: TemporalEncoding(embedding_dim) / FourierEncode(embed_size)
    "ctle_te_positional": (
        lambda: FourierEncode(32),
        lambda: CtleTemporalEncoding(32),
        _PROBE_X_FOURIER,
    ),
    "ctle_te_keyword": (
        lambda: FourierEncode(embed_size=32),
        lambda: CtleTemporalEncoding(embedding_dim=32),
        _PROBE_X_FOURIER,
    ),
    "trajmamba_fourier_positional": (
        lambda: FourierEncode(32),
        lambda: MambaFourierEncode(32),
        _PROBE_X_FOURIER,
    ),
    "trajmamba_fourier_keyword": (
        lambda: FourierEncode(embed_size=32),
        lambda: MambaFourierEncode(embed_size=32),
        _PROBE_X_FOURIER,
    ),
}
SHIM_PROBE_IDS = list(SHIM_PROBES)


@pytest.mark.parametrize("probe_id", SHIM_PROBE_IDS)
def test_shim_signature_probe(probe_id):
    """Legacy positional/keyword call shapes translate to bitwise parity."""
    new_factory, legacy_factory, x = SHIM_PROBES[probe_id]
    new = new_factory()
    legacy = legacy_factory()
    new_sd = new.state_dict()
    legacy_sd = legacy.state_dict()
    assert set(new_sd) == set(legacy_sd), probe_id
    for key in legacy_sd:
        assert torch.equal(new_sd[key], legacy_sd[key]), (probe_id, key)
    legacy.eval()
    new.eval()
    assert torch.equal(new(x), legacy(x)), probe_id


# --------------------------------------------------------------------------
# Combo validation: nonsense parameter combinations must raise at __init__
# --------------------------------------------------------------------------


INVALID_COMBOS = {
    "interleaved_requires_table_freq": dict(
        layout="interleaved", store="table", freq_variant="inv_pow"
    ),
    "halves_rejects_exp_neg_ratio": dict(
        layout="halves", store="inv_freq", freq_variant="exp_neg_ratio"
    ),
    "halves_rejects_exp_mul_div": dict(
        layout="halves", store="inv_freq", freq_variant="exp_mul_div"
    ),
    "halves_requires_inv_freq_store": dict(
        layout="halves", store="table", freq_variant="inv_pow"
    ),
    "inv_freq_store_requires_halves": dict(
        layout="interleaved", store="inv_freq", freq_variant="inv_pow"
    ),
    "table_requires_max_len": dict(store="table", max_len=None),
    "add_dropout_rejects_row_major": dict(
        store="table", table_shape="row_major", forward_mode="add_dropout"
    ),
    "add_dropout_rejects_raw": dict(
        store="table", table_shape="raw", forward_mode="add_dropout"
    ),
    "add_dropout_rejects_inv_freq": dict(
        layout="halves",
        store="inv_freq",
        freq_variant="inv_pow",
        forward_mode="add_dropout",
    ),
    "unknown_layout": dict(layout="rope", freq_variant="inv_pow"),
    "unknown_store": dict(store="hash"),
    "unknown_table_shape": dict(table_shape="fortran"),
    "unknown_forward_mode": dict(forward_mode="concat"),
    "unknown_freq_variant": dict(freq_variant="log_linear"),
}


@pytest.mark.parametrize("combo_id", list(INVALID_COMBOS))
def test_invalid_combo_raises_value_error(combo_id):
    kwargs = dict(INVALID_COMBOS[combo_id])
    kwargs.setdefault("max_len", 100)
    with pytest.raises(ValueError):
        SinusoidalPE(32, **kwargs)


def test_custom_omega_bias_names_rename_state_dict():
    """Renamed parameters land in state_dict under the constructor names."""
    enc = FourierEncode(16, omega_name="omega_legacy", bias_name="bias_legacy")
    assert set(enc.state_dict()) == {"omega_legacy", "bias_legacy"}
    assert torch.equal(enc.omega_legacy, FourierEncode(16).omega)
    assert torch.equal(enc.bias_legacy, FourierEncode(16).bias)
    enc(torch.randint(0, 10**9, (2, 9)))  # forward works through the rename
    # defaults unchanged
    assert set(FourierEncode(16).state_dict()) == {"omega", "bias"}


def test_freq_variants_reproduce_their_own_legacy_bit_patterns():
    """``exp_neg_ratio`` and ``exp_mul_div`` are per-family verbatim formulas.

    The plan forbids unifying the two operation orders, so each variant is
    pinned to its own legacy oracle bitwise -- equality across families is
    never assumed here.
    """
    dim, maxlen = 32, 100
    ctle_table = _ctle_pe_legacy(dim=dim, max_len=maxlen).state_dict()["pe"].squeeze(0)
    trajcl_table = (
        _trajcl_pe_legacy(dim=dim, dropout=0.0, maxlen=maxlen)
        .state_dict()["pos_embedding"]
        .squeeze(1)
    )
    new_ctle = SinusoidalPE(
        dim, maxlen, freq_variant="exp_neg_ratio", table_shape="raw"
    )
    new_trajcl = SinusoidalPE(
        dim,
        maxlen,
        buffer_name="pos_embedding",
        table_shape="raw",
        freq_variant="exp_mul_div",
    )
    assert torch.equal(new_ctle.state_dict()["pe"], ctle_table)
    assert torch.equal(new_trajcl.state_dict()["pos_embedding"], trajcl_table)
    # non-triviality: both tables really carry sin/cos values
    assert not torch.equal(ctle_table, torch.zeros_like(ctle_table))
    assert not torch.equal(trajcl_table, torch.zeros_like(trajcl_table))


# --------------------------------------------------------------------------
# Machine guard for the no-unified-math contract (M-3 frozen-inline-formula
# precedent): the legacy classes are shells now, so pinning the shared
# buffers against them alone would move BOTH sides together if position.py
# internals were ever "cleaned up" into one unified formula (tautology).
# The source expressions below are frozen verbatim copies of the pre-WS5
# originals (git 6869002: embeddings/ctle.py, trajcl/encoder.py,
# transfertraj/layers.py) -- the operation order IS the contract.
# dim=96 is deliberately non-power-of-2: the three float32 op orders then
# observably diverge (exact division makes power-of-2 dims coincide).
# --------------------------------------------------------------------------

_DIM96 = 96


def _frozen_legacy_exp_neg_ratio_table(dim, max_len):
    """ctle PositionalEncoding table, verbatim op order (git 6869002):
    ``div_term = torch.exp(torch.arange(0, embedding_dim, 2).float()
    * -(math.log(10000.0) / embedding_dim))`` -- divide-then-negate.
    """
    pe = torch.zeros(max_len, dim)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2).float() * -(math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def _frozen_legacy_exp_mul_div_table(dim, max_len):
    """trajcl PositionalEncoding table, verbatim op order (git 6869002):
    ``den = torch.exp(torch.arange(0, emb_size, 2) * (-math.log(10000.0))
    / emb_size)`` -- integer arange (no ``.float()``), multiply-then-divide.
    """
    den = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0)) / dim)
    pos = torch.arange(0, max_len).reshape(max_len, 1)
    pos_embedding = torch.zeros((max_len, dim))
    pos_embedding[:, 0::2] = torch.sin(pos * den)
    pos_embedding[:, 1::2] = torch.cos(pos * den)
    return pos_embedding


def _frozen_legacy_inv_pow_freq(dim):
    """transfertraj PositionalEncode inv_freq, verbatim (git 6869002):
    ``pair_steps = torch.arange(0.0, hidden_size, 2.0) / hidden_size`` /
    ``1.0 / (10000.0**pair_steps)``.
    """
    pair_steps = torch.arange(0.0, dim, 2.0) / dim
    return 1.0 / (10000.0**pair_steps)


def test_freq_variant_exp_neg_ratio_frozen_inline_dim96():
    """``exp_neg_ratio`` == frozen ctle formula at the divergence-observable dim."""
    shared = SinusoidalPE(_DIM96, _DIM96, table_shape="raw").state_dict()["pe"]
    assert torch.equal(shared, _frozen_legacy_exp_neg_ratio_table(_DIM96, _DIM96))


def test_freq_variant_exp_mul_div_frozen_inline_dim96():
    """``exp_mul_div`` == frozen trajcl formula at the divergence-observable dim."""
    shared = SinusoidalPE(
        _DIM96,
        _DIM96,
        buffer_name="pos_embedding",
        table_shape="raw",
        freq_variant="exp_mul_div",
    ).state_dict()["pos_embedding"]
    assert torch.equal(shared, _frozen_legacy_exp_mul_div_table(_DIM96, _DIM96))


def test_freq_variant_inv_pow_frozen_inline_dim96():
    """``inv_pow`` == frozen transfertraj formula at the divergence-observable dim."""
    shared = SinusoidalPE(
        _DIM96,
        layout="halves",
        store="inv_freq",
        buffer_name="inv_freq",
        freq_variant="inv_pow",
    ).state_dict()["inv_freq"]
    assert torch.equal(shared, _frozen_legacy_inv_pow_freq(_DIM96))


def test_exp_neg_ratio_and_exp_mul_div_buffers_diverge_at_dim96():
    """The two interleaved variants must stay bitwise distinct (互异) -- if a
    future "unified" formula ever made them coincide, this fails first.
    """
    ctle_buf = SinusoidalPE(_DIM96, _DIM96, table_shape="raw").state_dict()["pe"]
    trajcl_buf = SinusoidalPE(
        _DIM96,
        _DIM96,
        buffer_name="pos_embedding",
        table_shape="raw",
        freq_variant="exp_mul_div",
    ).state_dict()["pos_embedding"]
    assert not torch.equal(ctle_buf, trajcl_buf)
