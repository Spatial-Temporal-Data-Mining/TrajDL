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

# TrajDL rebuild of the block-stack model ``TrajMixerModel2`` and its block
# factory ``create_block`` (reference: ``TrajMamba/models/mamba2/mamba2.py`` in
# the TrajMamba authors' public reference implementation).  The skeleton of this file is derived from
# state-spaces/mamba (``mamba_ssm/models/mixer_seq_simple.py``); every such
# derived span is kept verbatim and bracketed below with an
# ``===== mamba-lineage BEGIN/END`` marker plus the Apache-2.0 s4(b) change
# description.  The trajectory-specific parts (the block_type branching, the
# aux-feature -> SSM-parameter projection, the per-layer B/C/dt pass loop)
# are the reference author's own designs and are reworded here in TrajDL
# style.  Tensor-operation order and the RNG draw order of the construction
# are kept bit-for-bit identical to the reference -- the ``vendor_layers``
# parity gate in the contributor test suite verifies this with torch.equal.

import logging
from functools import partial

import torch
from mamba_ssm.models.mixer_seq_simple import _init_weights
from mamba_ssm.modules.block import Block
from mamba_ssm.modules.mlp import GatedMLP
from torch import nn

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

from .mamba_block import Mamba2_fix, TrajMamba2

logger = logging.getLogger(__name__)


# ===== mamba-lineage BEGIN
# Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023 Albert Gu,
# Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py, ``create_block``.
# Apache-2.0 s4(b) changes: the signature is extended with the
# trajectory-specific knobs (aux_feature_size, headdim, d_inner, use_S4_form,
# add_bcdt_item, block_type -- author additions) and the author's block_type
# check, which is restated as a ValueError (control flow, tensor-operation
# order and numerics unchanged); the mixer factory (the ``if`` header below,
# inside this bracket) builds the author's own TrajMamba2 / Mamba2_fix mixers
# instead of mamba's Mamba / Mamba2, and mamba's attention-layer branch is
# dropped.
def create_block(
    d_model,
    d_intermediate,
    aux_feature_size=0,
    d_state=128,
    headdim=64,
    d_inner=0,
    use_S4_form=False,
    add_bcdt_item=False,
    block_type="TrajMamba2",
    ssm_cfg=None,
    norm_epsilon=1e-5,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
):
    if block_type not in ["TrajMamba2", "Mamba2"]:
        raise ValueError(
            f"block_type must be one of ['TrajMamba2', 'Mamba2'], got "
            f"block_type={block_type!r}"
        )
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    if block_type == "TrajMamba2":
        # ===== mamba-lineage END
        # Mixer selection: the reference author's own block classes (see
        # mamba_block.py).  Bind order mirrors the reference: explicit kwargs,
        # then ssm_cfg overrides, then factory kwargs.
        mixer_cfg = dict(
            layer_idx=layer_idx,
            d_inner=d_inner,
            headdim=headdim,
            d_state=d_state,
            aux_feature_size=aux_feature_size,
            use_S4_bcdt=use_S4_form,
            add_bcdt_item=add_bcdt_item,
        )
        mixer_cls = partial(TrajMamba2, **mixer_cfg, **ssm_cfg, **factory_kwargs)
    else:
        mixer_cfg = dict(
            layer_idx=layer_idx,
            expand=d_inner // d_model,
            d_state=d_state,
            headdim=headdim,
        )
        mixer_cls = partial(Mamba2_fix, **mixer_cfg, **ssm_cfg, **factory_kwargs)

    # ===== mamba-lineage BEGIN
    # Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023
    # Albert Gu, Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py,
    # ``create_block`` (norm / mlp factories, Block assembly).
    # Apache-2.0 s4(b) changes: none (kept verbatim).
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    if d_intermediate == 0:
        mlp_cls = nn.Identity
    else:
        mlp_cls = partial(
            GatedMLP,
            hidden_features=d_intermediate,
            out_features=d_model,
            **factory_kwargs,
        )
    block = Block(
        d_model,
        mixer_cls,
        mlp_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block
    # ===== mamba-lineage END


# ===== mamba-lineage BEGIN
# Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023 Albert Gu,
# Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py, ``MixerModel``
# (class + __init__ skeleton: module list of create_block, fused add+norm
# guard, final norm, GPT-2-style weight-init apply).
# Apache-2.0 s4(b) changes: the __init__ signature is extended with the
# trajectory-specific parameters (aux_feature_size, headdim, d_inner,
# use_S4_form, add_bcdt_item, block_type, bias -- author additions); the
# author's block_type check is restated as a ValueError and its storage kept
# (control flow, tensor-operation order and numerics unchanged); the
# create_block call is extended with the trajectory-specific keyword
# arguments.  The author-original bcdt projection that follows the module list
# lives outside this bracket and is reworded.
class TrajMixerModel2(nn.Module):
    """Stack of mamba ``Block`` layers over packed variable-length trajectories.

    Each block is a ``create_block`` instance of the requested ``block_type``
    (the author's ``TrajMamba2`` dual-branch mixer or the corrected
    ``Mamba2_fix``).  When ``aux_feature_size`` is non-zero, one shared
    projection maps the per-step aux features onto every layer's (B, C, dt)
    SSM streams; otherwise the layers use their internal SSM parameters.
    """

    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_intermediate: int,
        aux_feature_size: int,
        d_state: int = 128,
        headdim: int = 64,
        d_inner: int = 0,
        use_S4_form: bool = False,
        add_bcdt_item: bool = False,
        block_type: str = "TrajMamba2",
        ssm_cfg=None,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = True,
        initializer_cfg=None,
        fused_add_norm=True,
        residual_in_fp32=True,
        device=None,
        dtype=None,
        bias=False,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32

        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        if block_type not in ["TrajMamba2", "Mamba2"]:
            raise ValueError(
                f"block_type must be one of ['TrajMamba2', 'Mamba2'], got "
                f"block_type={block_type!r}"
            )
        self.block_type = block_type
        self.layers = nn.ModuleList(
            [
                create_block(
                    d_model,
                    d_intermediate=d_intermediate,
                    aux_feature_size=aux_feature_size,
                    d_state=d_state,
                    headdim=headdim,
                    d_inner=d_inner,
                    use_S4_form=use_S4_form,
                    add_bcdt_item=add_bcdt_item,
                    block_type=block_type,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )
        # ===== mamba-lineage END

        # One shared projection emits every layer's (B, C, dt) streams from
        # the per-step aux features; the split widths per layer are recorded
        # so forward can hand each layer its own triple.  (author design,
        # reworded)
        if aux_feature_size > 0:
            logger.info("Deriving SSM params B/C/dt from the aux features.")
            total_width = 0
            split_widths = []
            for layer in self.layers:
                bc_w = layer.mixer.ngroups * layer.mixer.d_state
                dt_w = layer.mixer.nheads
                total_width += 2 * bc_w + dt_w
                split_widths.extend([bc_w, bc_w, dt_w])
            self.bcdt_dim_list = split_widths
            self.bcdt_proj = nn.Linear(
                aux_feature_size, total_width, bias=bias, **factory_kwargs
            )
            if self.layers[-1].mixer.add_bcdt_item:
                logger.info("Layers also keep an input-independent B/C/dt term.")
        else:
            self.bcdt_proj = None
            logger.info(
                "Constructing SSM params in "
                + ("S4" if use_S4_form else "S6")
                + " form."
            )

        # ===== mamba-lineage BEGIN
        # Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023
        # Albert Gu, Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py,
        # ``MixerModel.__init__`` tail (final norm + weight-init apply).
        # Apache-2.0 s4(b) changes: none (kept verbatim).
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
                n_residuals_per_layer=(
                    1 if d_intermediate == 0 else 2
                ),  # 2 if we have MLP
            )
        )

    # ===== mamba-lineage END

    # ===== mamba-lineage BEGIN
    # Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023
    # Albert Gu, Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py,
    # ``MixerModel.allocate_inference_cache``.
    # Apache-2.0 s4(b) changes: none (kept verbatim).
    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(
                batch_size, max_seqlen, dtype=dtype, **kwargs
            )
            for i, layer in enumerate(self.layers)
        }

    # ===== mamba-lineage END

    def forward(
        self,
        hidden_states,
        aux_features,
        seqlen=None,
        seq_idx=None,
        cu_seqlens=None,
        inference_params=None,
        **mixer_kwargs,
    ):
        """Run the block stack over a packed variable-length batch.

        Parameters
        ----------
        hidden_states : torch.Tensor
            Packed tokens (N, d_model) or (B, L, d_model).
        aux_features : torch.Tensor
            Per-step aux features (1, N, F), or None.
        seq_idx : torch.Tensor
            Packed sequence-index tensor for the varlen kernels.
        cu_seqlens : torch.Tensor
            Cumulative sequence lengths (B + 1,).

        Returns
        -------
        torch.Tensor
            Final hidden states, same layout as ``hidden_states``.
        """
        # Without aux features every layer falls back to its internal SSM
        # parameters; with them, one projection feeds each layer's triple.
        if self.bcdt_proj is None:
            layer_bcdt = [None] * len(self.layers)
        else:
            chunks = torch.split(
                self.bcdt_proj(aux_features), self.bcdt_dim_list, dim=-1
            )
            layer_bcdt = [
                (chunks[3 * i], chunks[3 * i + 1], chunks[3 * i + 2])
                for i in range(len(self.layers))
            ]
        residual = None
        for layer, bcdt in zip(self.layers, layer_bcdt):
            if bcdt is None:
                hidden_states, residual = layer(
                    hidden_states,
                    residual,
                    seqlen=seqlen,
                    seq_idx=seq_idx,
                    cu_seqlens=cu_seqlens,
                    inference_params=inference_params,
                )
            else:
                b, c, dt = bcdt
                hidden_states, residual = layer(
                    hidden_states,
                    residual,
                    seqlen=seqlen,
                    seq_idx=seq_idx,
                    cu_seqlens=cu_seqlens,
                    inference_params=inference_params,
                    B=b,
                    C=c,
                    dt=dt,
                )

        # ===== mamba-lineage BEGIN
        # Derived from state-spaces/mamba (Apache-2.0), Copyright (c) 2023
        # Albert Gu, Tri Dao; source: mamba_ssm/models/mixer_seq_simple.py,
        # ``MixerModel.forward`` (final-norm branch).
        # Apache-2.0 s4(b) changes: none (kept verbatim).
        if not self.fused_add_norm:
            residual = (
                (hidden_states + residual) if residual is not None else hidden_states
            )
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            # Set prenorm=False here since we don't need the residual
            hidden_states = layer_norm_fn(
                hidden_states,
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
                is_rms_norm=isinstance(self.norm_f, RMSNorm),
            )
        return hidden_states

    # ===== mamba-lineage END
