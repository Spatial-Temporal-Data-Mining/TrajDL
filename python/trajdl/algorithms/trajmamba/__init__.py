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

"""TrajMamba: two-stage distillation pretrain (TrajClip teacher -> Trajectory_Mamba student).

Heavy dependencies (mamba-ssm, causal-conv1d, triton kernels) are imported lazily
so that `import trajdl` never touches them; use `pip install trajdl[mamba]`.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embed import materialize_teacher_embeddings
    from .framework import (
        TrajClipPretrainFramework,
        TrajMambaDistillFramework,
        TrajMambaFinetuneFramework,
    )
    from .predictor import MlpPredictor
    from .search import embed_trajectory_arrays, pad_ragged_points, run_search_eval
    from .trajclip import TrajClip
    from .trajectory_mamba import MEC, GateMask, Trajectory_Mamba

__all__ = [
    "MEC",
    "GateMask",
    "MlpPredictor",
    "TrajClip",
    "TrajClipPretrainFramework",
    "TrajMambaDistillFramework",
    "TrajMambaFinetuneFramework",
    "Trajectory_Mamba",
    "embed_trajectory_arrays",
    "materialize_teacher_embeddings",
    "pad_ragged_points",
    "run_search_eval",
]


def _require_mamba_ssm():
    try:
        import mamba_ssm  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "trajdl.algorithms.trajmamba requires mamba-ssm and causal-conv1d "
            "(CUDA wheels matched to your torch/CUDA/Python ABI). "
            "Install with: pip install trajdl[mamba]"
        ) from e


def __getattr__(name: str):
    if name in __all__:
        _require_mamba_ssm()
        if name == "MlpPredictor":
            from .predictor import MlpPredictor

            return MlpPredictor
        if name == "Trajectory_Mamba":
            from .trajectory_mamba import Trajectory_Mamba

            return Trajectory_Mamba
        if name == "GateMask":
            from .trajectory_mamba import GateMask

            return GateMask
        if name == "MEC":
            from .trajectory_mamba import MEC

            return MEC
        if name == "TrajClip":
            from .trajclip import TrajClip

            return TrajClip
        if name == "TrajClipPretrainFramework":
            from .framework import TrajClipPretrainFramework

            return TrajClipPretrainFramework
        if name == "TrajMambaDistillFramework":
            from .framework import TrajMambaDistillFramework

            return TrajMambaDistillFramework
        if name == "TrajMambaFinetuneFramework":
            from .framework import TrajMambaFinetuneFramework

            return TrajMambaFinetuneFramework
        if name == "materialize_teacher_embeddings":
            from .embed import materialize_teacher_embeddings

            return materialize_teacher_embeddings
        if name == "run_search_eval":
            from .search import run_search_eval

            return run_search_eval
        if name == "embed_trajectory_arrays":
            from .search import embed_trajectory_arrays

            return embed_trajectory_arrays
        if name == "pad_ragged_points":
            from .search import pad_ragged_points

            return pad_ragged_points
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
