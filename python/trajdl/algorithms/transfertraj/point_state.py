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

"""Single source of the TransferTraj point-state space.

The TransferTraj port carries two kinds of integer constants that were
historically scattered across ``model.py`` / the data module:

``FEATURE_NULL`` and ``POSITION_PAD`` are **distinct names with the same
numeric value 0 on purpose**. ``FEATURE_NULL`` is the null marker written
into a *feature-value slot* of the (L, F, 2) tensors (the value channel of a
masked/padded point); ``POSITION_PAD`` is the padding value of the
*sequence-position tensor* (the ``positions`` argument). The two domains
never mix in one array, so the shared numeric 0 is a deliberate alias-by-
value, not a duplication: each call site names the domain it writes. Both
are numerically equal to ``PointState.KNOWN`` while meaning something
different — ``PointState`` values live in the *token channel*, these two in
the value channel and the positions tensor (Q6 ruling).

``PointState`` is the full six-member algorithm-local token category space
(the author-defined KNOWN/MASK/START/END/UNKNOWN/PAD ids, not tokenizer
ids), fixed at the historical numeric values. Model shapes derive from it:
the token embedding has ``len(PointState)`` rows with ``padding_idx =
PointState.PAD``, the token prediction head width is ``PointState.PAD``, and
the cross-entropy clamp upper bound is ``PointState.UNKNOWN``.

Not owned here: ``algorithms/trajmamba/feature_layout.py`` defines its own
``FEATURE_PAD = 0`` in the trajmamba feature domain — a same-name
collision owned by a different algorithm (to be named there under C2); this
module neither exports nor governs it.
"""

from enum import IntEnum

# Null marker of a feature-value slot (value channel of the (L, F, 2)
# tensors). Same numeric 0 as POSITION_PAD / PointState.KNOWN, different
# meaning — see the module docstring.
FEATURE_NULL = 0

# Padding value of the positions tensor. Distinct name, same deliberate
# numeric 0 as FEATURE_NULL — see the module docstring.
POSITION_PAD = 0


class PointState(IntEnum):
    """Algorithm-local token category ids (author-defined, not tokenizer ids)."""

    KNOWN = 0
    MASK = 1
    START = 2
    END = 3
    UNKNOWN = 4
    PAD = 5
