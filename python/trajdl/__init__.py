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

"""TrajDL: a Python toolbox for trajectory deep learning.

Product progress and information lines are emitted through the ``trajdl``
logger (configured here at import time with a message-only ``stdout``
handler), because cloud batch-job containers only capture the process'
standard output. The logger also propagates to the root logger, so a host
application with its own root handler may render a line twice.

Silence or re-level it with standard ``logging`` calls, for example::

    import logging

    logging.getLogger("trajdl").setLevel(logging.WARNING)  # keep warnings/errors

:func:`trajdl.logging_setup.configure` is an equivalent route.
``configure(level=...)`` always takes effect, but its ``stream`` argument is
honoured only on first attachment: after ``import trajdl`` the ``trajdl``
logger already owns the stdout handler, so a later ``configure(stream=...)``
silently keeps that handler and its stream. To send records elsewhere, attach
your own handler or use a fresh ``logger_name``.
"""

from importlib.metadata import version

__version__ = version("trajdl")

from .logging_setup import configure
from .trajdl_rust import (
    Coordinate,  # noqa: F401
    CoordinateSystem,  # noqa: F401
    GridCoord,  # noqa: F401
    LocSeq,  # noqa: F401
    LocSeqView,  # noqa: F401
    RectangleBoundary,  # noqa: F401
    SeqType,
    SimpleGridSystem,
    Trajectory,  # noqa: F401
    TrajectoryView,  # noqa: F401
    UniformDegreeGridSystem,
    collect_token_symbols_for_trajcl,
    convert_coords_to_locseq,
    convert_traj_to_locseq_with_coords,
    count_locations,
    count_locations_for_t2vec,
    distort,
    downsampling,
    generate_spatial_features,
    mask_trajectory,
    random_subsample,
    rdp,
    seed_augmentation_rng,
    subset_trajectory,
    traj_to_image,
    truncated_gaussian_distort,
    wgs84,
)

# Attach the message-only stdout handler once, at import time. Idempotent:
# re-imports and hosts that already configured the logger are left alone.
configure()
