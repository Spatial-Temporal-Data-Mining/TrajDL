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

from ..embeddings.position import FourierEncode as _SharedFourierEncode


class FourierEncode(_SharedFourierEncode):
    """WS5 compat shim delegating to ``embeddings.position.FourierEncode``.

    Keeps the legacy ``FourierEncode(embed_size)`` call surface (positional
    and keyword) and the ``omega`` / ``bias`` state_dict keys plus the plain
    ``div_term`` float attribute; this is the trajmamba-Fourier row of the
    WS5 preset table -- the shared class already reproduces the legacy
    initialiser and ``forward`` bit-for-bit, so nothing is overridden here.
    The sibling ``PositionalEmbedding`` was dead code (no live consumer) and
    is deleted outright, the one WS5 exception to the keep-a-shim rule.
    """

    def __init__(self, embed_size):
        super().__init__(embed_size=embed_size)
