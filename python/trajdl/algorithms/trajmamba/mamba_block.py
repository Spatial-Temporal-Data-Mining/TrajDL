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

# TrajDL rebuild of the two trajectory SSM blocks from the TrajMamba authors'
# public reference implementation (``TrajMamba/models/mamba2/traj_mambaBlock2.py``).
# ``TrajMamba2`` and ``Mamba2_fix`` are the reference author's own designs
# (not derived from state-spaces/mamba), so this module is a full TrajDL-style
# rewording: naming, comments and statement layout are ours. The tensor
# operation sequence and the RNG draw order are kept bit-for-bit identical to
# the reference -- the ``vendor_layers`` parity gate in the contributor test
# suite verifies this with torch.equal.

import math

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm import Mamba2
from mamba_ssm.distributed.distributed_utils import all_reduce, reduce_scatter
from mamba_ssm.distributed.tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from torch import nn

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:  # pragma: no cover - causal-conv1d is optional at import time
    causal_conv1d_fn = None

from ._vendor.ssd_combined import mamba_split_conv1d_scan_combined


def _validate_a_init_range(A_init_range):
    """Reject an ``A_init_range`` that cannot seed a positive log-space A."""
    low, high = A_init_range
    if low <= 0 or high < low:
        raise ValueError(
            f"A_init_range must satisfy A_init_range[0] > 0 and "
            f"A_init_range[1] >= A_init_range[0], got {A_init_range}"
        )


class TrajMamba2(nn.Module):
    """Dual-branch (GPS + Route) Mamba-2 mixer for trajectory tokens.

    One ``in_proj`` emits the gate/value pair for both branches and, when the
    block derives its SSM parameters from the input (``no_gen_bcdt``), the
    per-step B/C/dt streams as well. A GPS selective scan runs on the
    projected state and a Route scan runs on a SiLU-gated copy of the GPS
    output; the two results are gated, optionally merged with the MLP part,
    projected back to the model width and concatenated.
    """

    def __init__(
        self,
        d_model,
        *,
        d_state=128,
        d_conv=4,
        d_inner=0,
        conv_init=None,
        d_ssm=None,  # SSM width; the rest of the width falls to the gated MLP
        headdim=64,
        expand=2,
        ngroups=1,
        rmsnorm=True,
        D_has_hdim=False,
        A_init_range=(1, 16),
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        # Fused-kernel and sharding options
        chunk_size=256,
        use_mem_eff_path=True,
        layer_idx=None,  # absorbed for module-uniform call sites
        process_group=None,
        sequence_parallel=True,
        device=None,
        dtype=None,
        aux_feature_size=0,
        use_S4_bcdt=False,  # build B/C/dt in S4 form instead of from the input
        add_bcdt_item=True,
    ):
        place = {"device": device, "dtype": dtype}
        super().__init__()

        # Sharding context; world_size/local_rank fall back to 1/0 without a
        # process group. The SSM width is split across ranks too.
        self.process_group = process_group
        self.sequence_parallel = sequence_parallel
        self.world_size = 1 if process_group is None else process_group.size()
        self.local_rank = 0 if process_group is None else process_group.rank()
        # With an explicit d_inner it is split across ranks; otherwise the
        # SSM width is the expanded model width divided by the world size.
        if d_inner:
            if d_inner % self.world_size != 0:
                raise ValueError(
                    f"d_inner must be divisible by world_size, got "
                    f"d_inner={d_inner}, world_size={self.world_size}"
                )
            self.d_inner = d_inner // self.world_size
        else:
            self.d_inner = (expand * d_model) // self.world_size
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm // self.world_size
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.headdim = headdim
        if ngroups % self.world_size != 0:
            raise ValueError(
                f"ngroups must be divisible by world_size, got "
                f"ngroups={ngroups}, world_size={self.world_size}"
            )
        self.ngroups = ngroups // self.world_size
        self.activation = "silu"
        if self.d_ssm % self.headdim != 0:
            raise ValueError(
                f"d_ssm must be divisible by headdim, got "
                f"d_ssm={self.d_ssm}, headdim={self.headdim}"
            )
        self.nheads = self.d_ssm // self.headdim
        self.use_mem_eff_path = use_mem_eff_path
        self.layer_idx = layer_idx
        self.chunk_size = chunk_size
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.dt_limit = dt_limit

        # no_gen_bcdt: B/C/dt come from outside (or S4 form) instead of being
        # built from the input inside the block.
        self.use_S4_bcdt = use_S4_bcdt
        self.no_gen_bcdt = not (aux_feature_size == 0 and not self.use_S4_bcdt)
        self.add_bcdt_item = add_bcdt_item

        # Shared B/C/dt leaves; only materialised when a shared item or S4 form
        # is in play. One (4, ngroups*d_state) draw seeds both branches' B/C
        # streams; a separate (2, nheads) draw seeds their dt scalars. The
        # R_* mirrors serve the no-shared-item variant.
        self.B = None
        self.C = None
        self.dt = None
        self.R_B = None
        self.R_C = None
        self.R_dt = None
        if self.no_gen_bcdt and (self.use_S4_bcdt or self.add_bcdt_item):
            bc_seed = torch.randn(
                4, self.ngroups * self.d_state, dtype=torch.float32, device=device
            )
            dt_seed = torch.randn(2, self.nheads, dtype=torch.float32, device=device)
            self.B = nn.Parameter(bc_seed[0])
            self.C = nn.Parameter(bc_seed[1])
            self.dt = nn.Parameter(dt_seed[0])
            self.R_B = nn.Parameter(bc_seed[2])
            self.R_C = nn.Parameter(bc_seed[3])
            self.R_dt = nn.Parameter(dt_seed[1])
            for leaf in (self.B, self.C, self.dt, self.R_B, self.R_C, self.R_dt):
                leaf._no_weight_decay = True

        # in_proj layout: [z, x, (B, C, dt)] where z/x span d_inner each and
        # B/C span ngroups*d_state and dt spans nheads.
        if self.no_gen_bcdt:
            proj_out = 2 * self.d_inner
        else:
            proj_out = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        if self.process_group is None:
            self.in_proj = nn.Linear(self.d_model, proj_out, bias=bias, **place)
        else:
            self.in_proj = ColumnParallelLinear(
                self.d_model,
                proj_out * self.world_size,
                process_group=self.process_group,
                sequence_parallel=self.sequence_parallel,
                bias=bias,
                **place,
            )

        # Convolution width follows the SSM width plus (when present) the B/C
        # streams that travel through the same 1-D causal conv.
        conv_ch = self.d_ssm + (
            0 if self.no_gen_bcdt else 2 * self.ngroups * self.d_state
        )
        self.conv1d = nn.Conv1d(
            conv_ch,
            conv_ch,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=conv_ch,
            padding=d_conv - 1,
            **place,
        )
        if self.conv_init is not None:
            nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
        self.act = nn.SiLU()

        # --- GPS branch SSM parameters ---
        # Log-space dt bias chosen so F.softplus(dt_bias) lands in [dt_min, dt_max].
        gps_dt = torch.exp(
            torch.rand(self.nheads, **place) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        gps_dt = torch.clamp(gps_dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        self.dt_bias = nn.Parameter(gps_dt + torch.log(-torch.expm1(-gps_dt)))
        self.dt_bias._no_weight_decay = True

        _validate_a_init_range(A_init_range)
        gps_A = torch.empty(self.nheads, dtype=torch.float32, device=device)
        gps_A.uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(gps_A).to(dtype=dtype))
        self.A_log._no_weight_decay = True

        # "skip" parameter for the GPS branch.
        if self.D_has_hdim:
            self.D = nn.Parameter(torch.ones(self.d_ssm, device=device))
        else:
            self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True

        # --- Route branch SSM parameters ---
        self.R_bcdt_proj = nn.Linear(
            self.d_ssm,
            2 * self.ngroups * self.d_state + self.nheads,
            bias=bias,
            **place,
        )

        route_dt = torch.exp(
            torch.rand(self.nheads, **place) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        route_dt = torch.clamp(route_dt, min=dt_init_floor)
        self.R_dt_bias = nn.Parameter(route_dt + torch.log(-torch.expm1(-route_dt)))
        self.R_dt_bias._no_weight_decay = True

        _validate_a_init_range(A_init_range)
        route_A = torch.empty(self.nheads, dtype=torch.float32, device=device)
        route_A.uniform_(*A_init_range)
        self.R_A_log = nn.Parameter(torch.log(route_A).to(dtype=dtype))
        self.R_A_log._no_weight_decay = True

        # "skip" parameter for the Route branch.
        if self.D_has_hdim:
            self.R_D = nn.Parameter(torch.ones(self.d_ssm, device=device))
        else:
            self.R_D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.R_D._no_weight_decay = True

        if self.rmsnorm:
            if RMSNormGated is None:
                raise RuntimeError(
                    "RMSNormGated requires mamba-ssm with triton "
                    "layernorm_gated; pip install mamba-ssm"
                )
            self.norm = RMSNormGated(
                self.d_ssm,
                eps=1e-5,
                norm_before_gate=self.norm_before_gate,
                group_size=self.d_ssm // ngroups,
                **place,
            )

        if self.process_group is None:
            self.out_proj = nn.Linear(
                self.d_inner, self.d_model // 2, bias=bias, **place
            )
            self.R_out_proj = nn.Linear(
                self.d_inner, self.d_model // 2, bias=bias, **place
            )
        else:
            self.out_proj = RowParallelLinear(
                self.d_inner * self.world_size,
                self.d_model // 2,
                bias=bias,
                process_group=self.process_group,
                sequence_parallel=self.sequence_parallel,
                **place,
            )
            self.R_out_proj = RowParallelLinear(
                self.d_inner * self.world_size,
                self.d_model // 2,
                bias=bias,
                process_group=self.process_group,
                sequence_parallel=self.sequence_parallel,
                **place,
            )

    def forward(
        self,
        u,
        seqlen=None,
        seq_idx=None,
        cu_seqlens=None,
        inference_params=None,
        B=None,
        C=None,
        dt=None,
    ):
        """Run the dual-branch scan.

        ``u`` is ``(batch, seqlen, hidden)`` when ``seqlen`` is None, or
        ``(batch * seqlen, hidden)`` for the packed variable-length layout.
        Returns a tensor of the same shape as ``u``.
        """
        # A standalone block (no external B/C/dt) cannot run without S4 form.
        assert not (B is None and self.no_gen_bcdt and not self.use_S4_bcdt), (
            "block builds B/C/dt from input (no_gen_bcdt) without S4 form, so "
            "B/C/dt must be passed in; got B=None"
        )
        # The input-derived mode never consumes externally supplied B/C/dt.
        assert not (B is not None and not self.no_gen_bcdt), (
            "block derives B/C/dt from the input, so external B/C/dt must be "
            "None; got B not None"
        )

        proj = self.in_proj(u)

        in_seqlen = seqlen
        if seqlen is None:
            batch, seqlen, _ = u.shape
        else:
            batch_seqlen, _ = u.shape
            batch = batch_seqlen // seqlen
            proj = rearrange(proj, "(b l) d -> b l d", l=seqlen)

        # Cast to float32 first so a fp16 checkpoint cannot yield A = -inf.
        A_gps = -torch.exp(self.A_log.float())
        if self.dt_limit == (0.0, float("inf")):
            dt_limit_kw = {}
        else:
            dt_limit_kw = dict(dt_limit=self.dt_limit)

        if B is not None and self.add_bcdt_item:
            B = B + self.B
            C = C + self.C
            dt = dt + self.dt
        elif B is None and self.no_gen_bcdt:
            B = repeat(self.B, "N -> b l N", b=batch, l=seqlen).to(dtype=torch.float32)
            C = repeat(self.C, "N -> b l N", b=batch, l=seqlen).to(dtype=torch.float32)
            dt = repeat(self.dt, "h -> b l h", b=batch, l=seqlen).to(
                dtype=torch.float32
            )

        if self.no_gen_bcdt:
            mlp_w = (proj.shape[-1] - 2 * self.d_ssm) // 2
            gate0, val0, gate, xc = torch.split(
                proj, [mlp_w, mlp_w, self.d_ssm, self.d_ssm], dim=-1
            )
        else:
            mlp_w = (
                proj.shape[-1]
                - 2 * self.d_ssm
                - 2 * self.ngroups * self.d_state
                - self.nheads
            ) // 2
            gate0, val0, gate, xc, dt = torch.split(
                proj,
                [
                    mlp_w,
                    mlp_w,
                    self.d_ssm,
                    self.d_ssm + 2 * self.ngroups * self.d_state,
                    self.nheads,
                ],
                dim=-1,
            )

        assert self.activation in [
            "silu",
            "swish",
        ], "activation must be 'silu' or 'swish'"
        if causal_conv1d_fn is None or self.activation not in ["silu", "swish"]:
            if seq_idx is not None:
                raise RuntimeError(
                    "varlen conv1d requires the causal-conv1d package; "
                    "pip install causal-conv1d"
                )
            xc = self.act(
                self.conv1d(xc.transpose(1, 2)).transpose(1, 2)[:, : -(self.d_conv - 1)]
            )
        else:
            xc = causal_conv1d_fn(
                xc.transpose(1, 2),
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=seq_idx,
            ).transpose(1, 2)

        if self.no_gen_bcdt:
            xs = xc
        else:
            xs, B, C = torch.split(
                xc,
                [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
                dim=-1,
            )

        gps_y = mamba_chunk_scan_combined(
            rearrange(xs, "b l (h p) -> b l h p", p=self.headdim),
            dt,
            A_gps,
            rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
            chunk_size=self.chunk_size,
            D=(
                rearrange(self.D, "(h p) -> h p", p=self.headdim)
                if self.D_has_hdim
                else self.D
            ),
            z=None,
            dt_bias=self.dt_bias,
            dt_softplus=True,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens,
            **dt_limit_kw,
            return_final_states=False,
            return_varlen_states=False,
        )
        gps_y = rearrange(gps_y, "b l h p -> b l (h p)")

        # --- Route branch: SiLU-gate the GPS output and scan again ---
        route_in = self.act(gate)
        A_route = -torch.exp(self.R_A_log.float())

        route_bc = self.R_bcdt_proj(gps_y)
        rb, rc, rdt = torch.split(
            route_bc,
            [self.ngroups * self.d_state, self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )
        if self.add_bcdt_item:
            rb = rb + self.B
            rc = rc + self.C
            rdt = rdt + self.dt

        route_y = mamba_chunk_scan_combined(
            rearrange(route_in, "b l (h p) -> b l h p", p=self.headdim),
            rdt,
            A_route,
            rearrange(rb, "b l (g n) -> b l g n", g=self.ngroups),
            rearrange(rc, "b l (g n) -> b l g n", g=self.ngroups),
            chunk_size=self.chunk_size,
            D=(
                rearrange(self.R_D, "(h p) -> h p", p=self.headdim)
                if self.D_has_hdim
                else self.R_D
            ),
            z=None,
            dt_bias=self.R_dt_bias,
            dt_softplus=True,
            seq_idx=seq_idx,
            cu_seqlens=cu_seqlens,
            **dt_limit_kw,
            return_final_states=False,
            return_varlen_states=False,
        )
        route_y = rearrange(route_y, "b l h p -> b l (h p)")

        if self.rmsnorm:
            gps_y = self.norm(gps_y, gate)
        else:
            gps_y = gps_y * F.silu(gate)

        if mlp_w > 0:
            gps_y = torch.cat([F.silu(gate0) * val0, gps_y], dim=-1)
            route_y = torch.cat([F.silu(gate0) * val0, route_y], dim=-1)

        if in_seqlen is not None:
            gps_y = rearrange(gps_y, "b l d -> (b l) d")
            route_y = rearrange(route_y, "b l d -> (b l) d")

        gps_out = self.out_proj(gps_y)
        route_out = self.R_out_proj(route_y)

        return torch.cat([route_out, gps_out], dim=-1)


# ===== mamba-lineage BEGIN
# Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2024 Albert Gu,
# Tri Dao; source: mamba_ssm/modules/mamba2.py, class ``Mamba2`` (init
# signature pass-through and the ``Mamba2.forward`` structure).
# Apache-2.0 s4(b) changes: class renamed ``Mamba2_fix``; the
# memory-efficient path routes to the vendored, corrected
# ``mamba_split_conv1d_scan_combined`` in ``_vendor/ssd_combined.py`` (two
# ``.contiguous()`` inserts that keep the fused kernel from a misaligned
# address) instead of the buggy upstream one; local variables renamed, the
# unused batch-size derivation dropped, and the super().__init__ pass-through
# rebuilt as an explicit kwargs dict (identical bindings). The two guards in
# ``forward`` are also restated without changing their semantics: the
# activation-value ``assert`` carries a message and the missing
# ``causal_conv1d`` dependency raises ``RuntimeError`` with install guidance
# instead of an ``assert`` (the repo's message-carrying-validation and
# missing-dependency rules). The reference author's file transcribed this same
# mamba-official class; nothing here reproduces author-original logic.
class Mamba2_fix(Mamba2):
    # mamba_ssm包中，ssd_combined.py文件中的函数mamba_split_conv1d_scan_combined存在Bug，修正
    """Mamba2 whose memory-efficient forward uses the vendored, corrected
    ``mamba_split_conv1d_scan_combined`` (the two ``.contiguous()`` fixes that
    keep the fused kernel from hitting a misaligned address).

    The parameter set mirrors the upstream ``mamba_ssm`` Mamba2 block so that
    checkpoints interchange; only the fused-forward routing changes.
    """

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        chunk_size=256,
        use_mem_eff_path=True,
        layer_idx=None,
        process_group=None,
        sequence_parallel=True,
        device=None,
        dtype=None,
    ):
        # The upstream signature and defaults are mirrored exactly, so the
        # pass-through below forwards every value unchanged (bit-identical
        # parameter construction to a direct Mamba2 call).
        base_kwargs = {
            "d_state": d_state,
            "d_conv": d_conv,
            "conv_init": conv_init,
            "expand": expand,
            "headdim": headdim,
            "d_ssm": d_ssm,
            "ngroups": ngroups,
            "A_init_range": A_init_range,
            "D_has_hdim": D_has_hdim,
            "rmsnorm": rmsnorm,
            "norm_before_gate": norm_before_gate,
            "dt_min": dt_min,
            "dt_max": dt_max,
            "dt_init_floor": dt_init_floor,
            "dt_limit": dt_limit,
            "bias": bias,
            "conv_bias": conv_bias,
            "chunk_size": chunk_size,
            "use_mem_eff_path": use_mem_eff_path,
            "layer_idx": layer_idx,
            "process_group": process_group,
            "sequence_parallel": sequence_parallel,
            "device": device,
            "dtype": dtype,
        }
        super().__init__(d_model, **base_kwargs)

    def forward(
        self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None
    ):
        """Forward for the corrected Mamba2 block.

        ``u`` is ``(batch, seqlen, hidden)`` when ``seqlen`` is None, or
        ``(batch * seqlen, hidden)`` for the packed variable-length layout.
        Returns a tensor of the same shape as ``u``.
        """
        in_seqlen = seqlen
        if seqlen is None:
            # Packed layout only needs the sequence length for the reshape;
            # this block never uses the batch size downstream.
            seqlen = u.shape[1]

        proj = self.in_proj(u)
        if in_seqlen is not None:
            proj = rearrange(proj, "(b l) d -> b l d", l=seqlen)

        # Cast to float32 first so a fp16 checkpoint cannot yield A = -inf.
        A_mat = -torch.exp(self.A_log.float())
        if self.dt_limit == (0.0, float("inf")):
            dt_limit_kw = {}
        else:
            dt_limit_kw = dict(dt_limit=self.dt_limit)

        if self.use_mem_eff_path:
            res = mamba_split_conv1d_scan_combined(
                proj,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.dt_bias,
                A_mat,
                D=(
                    rearrange(self.D, "(h p) -> h p", p=self.headdim)
                    if self.D_has_hdim
                    else self.D
                ),
                chunk_size=self.chunk_size,
                seq_idx=seq_idx,
                activation=self.activation,
                rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
                rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
                outproj_weight=self.out_proj.weight,
                outproj_bias=self.out_proj.bias,
                headdim=None if self.D_has_hdim else self.headdim,
                ngroups=self.ngroups,
                norm_before_gate=self.norm_before_gate,
                **dt_limit_kw,
            )
            if in_seqlen is not None:
                res = rearrange(res, "b l d -> (b l) d")
            if self.process_group is not None:
                reduce_fn = reduce_scatter if self.sequence_parallel else all_reduce
                res = reduce_fn(res, self.process_group)
        else:
            mlp_w = (
                proj.shape[-1]
                - 2 * self.d_ssm
                - 2 * self.ngroups * self.d_state
                - self.nheads
            ) // 2
            gate0, val0, gate, xc, dt = torch.split(
                proj,
                [
                    mlp_w,
                    mlp_w,
                    self.d_ssm,
                    self.d_ssm + 2 * self.ngroups * self.d_state,
                    self.nheads,
                ],
                dim=-1,
            )

            assert self.activation in [
                "silu",
                "swish",
            ], "activation must be 'silu' or 'swish'"
            if causal_conv1d_fn is None or self.activation not in ["silu", "swish"]:
                if seq_idx is not None:
                    raise RuntimeError(
                        "varlen conv1d requires the causal-conv1d package; "
                        "pip install causal-conv1d"
                    )
                xc = self.act(
                    self.conv1d(xc.transpose(1, 2)).transpose(1, 2)[
                        :, : -(self.d_conv - 1)
                    ]
                )
            else:
                xc = causal_conv1d_fn(
                    xc.transpose(1, 2),
                    rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=seq_idx,
                ).transpose(1, 2)
            xs, B, C = torch.split(
                xc,
                [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
                dim=-1,
            )
            yy = mamba_chunk_scan_combined(
                rearrange(xs, "b l (h p) -> b l h p", p=self.headdim),
                dt,
                A_mat,
                rearrange(B, "b l (g n) -> b l g n", g=self.ngroups),
                rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
                chunk_size=self.chunk_size,
                D=(
                    rearrange(self.D, "(h p) -> h p", p=self.headdim)
                    if self.D_has_hdim
                    else self.D
                ),
                z=(
                    rearrange(gate, "b l (h p) -> b l h p", p=self.headdim)
                    if not self.rmsnorm
                    else None
                ),
                dt_bias=self.dt_bias,
                dt_softplus=True,
                seq_idx=seq_idx,
                cu_seqlens=cu_seqlens,
                **dt_limit_kw,
                return_final_states=False,
                return_varlen_states=cu_seqlens is not None,
            )
            yy = rearrange(yy, "b l h p -> b l (h p)")
            if self.rmsnorm:
                yy = self.norm(yy, gate)
            if mlp_w > 0:
                yy = torch.cat([F.silu(gate0) * val0, yy], dim=-1)
            if in_seqlen is not None:
                yy = rearrange(yy, "b l d -> (b l) d")
            res = self.out_proj(yy)
        return res


# ===== mamba-lineage END
