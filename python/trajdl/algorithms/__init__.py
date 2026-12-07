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

from .blue import BLUEClassifier, BLUESelfSupervised
from .ctle import CTLETrainingFramework
from .deepmove import DeepMoveTrainingFramework
from .gmvsae import GMVSAE
from .loc_pred.stlstm import STLSTMModule
from .t2vec import T2VEC
from .tale import TaleTrainingFramework
from .trajcl import TrajCL, TrajCLLightning
from .transfertraj import TransferTraj, TransferTrajLightning
from .trjsr import TrjSRLightning
from .tuler import TULER
from .unitraj import UnitrajLightning
from .w2v import W2VTrainingFramework

__all__ = [
    "GMVSAE",
    "T2VEC",
    "TULER",
    "BLUEClassifier",
    "BLUESelfSupervised",
    "CTLETrainingFramework",
    "DeepMoveTrainingFramework",
    "STLSTMModule",
    "TaleTrainingFramework",
    "TrajCL",
    "TrajCLLightning",
    "TransferTraj",
    "TransferTrajLightning",
    "TrjSRLightning",
    "UnitrajLightning",
    "W2VTrainingFramework",
]
