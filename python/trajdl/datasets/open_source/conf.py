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

"""Thin re-export shim over the per-family dataset-config modules.

The dataset configurations that used to live in this single module were
split, release pre-rule, into one module per dataset family:
:mod:`~trajdl.datasets.open_source.conf_base` (the ``OpenSourceDataset``
ABC), :mod:`~trajdl.datasets.open_source.conf_gowalla`,
:mod:`~trajdl.datasets.open_source.conf_porto`,
:mod:`~trajdl.datasets.open_source.conf_foursquare`,
:mod:`~trajdl.datasets.open_source.conf_unite` and
:mod:`~trajdl.datasets.open_source.conf_worldtrace`.  This module re-exports the
public classes so every ``from trajdl.datasets.open_source.conf import X``
call site keeps working unchanged; new code should import the family
module (or the package) directly.

The private intermediate bases (``_TSMC2014Dataset``, ``_TIST2015Dataset``,
``_UniteHDataset``, ``_UniteEmbeddingDataset``) are deliberately not
re-exported here — single-underscore names are module-private and are
reached only from their own family modules.
"""

from .conf_base import OpenSourceDataset
from .conf_foursquare import (
    FoursquareISTDataset,
    FoursquareJKTDataset,
    FoursquareNYCDataset,
    FoursquareTKYDataset,
)
from .conf_gowalla import GowallaDataset
from .conf_porto import PortoDataset
from .conf_unite import (
    UniteChengduDataset,
    UniteChengduEmbeddingDataset,
    UniteXianDataset,
    UniteXianEmbeddingDataset,
)
from .conf_worldtrace import WorldTraceDataset

__all__ = [
    "FoursquareISTDataset",
    "FoursquareJKTDataset",
    "FoursquareNYCDataset",
    "FoursquareTKYDataset",
    "GowallaDataset",
    "OpenSourceDataset",
    "PortoDataset",
    "UniteChengduDataset",
    "UniteChengduEmbeddingDataset",
    "UniteXianDataset",
    "UniteXianEmbeddingDataset",
    "WorldTraceDataset",
]
