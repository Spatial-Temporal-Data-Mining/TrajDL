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

import importlib
import sys


def test_main_import_does_not_pull_mamba():
    # scripts.main must import without mamba_ssm (the lazy-import gate).
    # Pop framework first so the check is order-independent: an earlier test
    # (e.g. the CPU framework construction tests) may already have loaded it
    # into sys.modules; if scripts.main pulls it, the import re-registers it.
    sys.modules.pop("scripts.main", None)
    sys.modules.pop("trajdl.algorithms.trajmamba.framework", None)
    importlib.import_module("scripts.main")
    assert "trajdl.algorithms.trajmamba.framework" not in sys.modules


def test_lazy_exports_gated():
    import trajdl.algorithms.trajmamba as pkg

    for name in (
        "TrajClipPretrainFramework",
        "TrajMambaDistillFramework",
        "TrajMambaFinetuneFramework",
    ):
        assert name in pkg.__all__
    # in a non-mamba env, accessing raises ImportError; in mamba env, callable
    try:
        import mamba_ssm  # noqa: F401

        assert callable(pkg.TrajClipPretrainFramework)
    except ImportError:
        import pytest

        with pytest.raises(ImportError, match=r"trajdl\[mamba\]"):
            _ = pkg.TrajClipPretrainFramework
