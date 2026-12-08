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

"""Golden harvest for the tale/ctle base+overlay config conversion.

Dumps the *effective* parsed config of every tale/ctle matrix cell exactly as
the shell entries assemble it — i.e. through the same parser entry the shells
use (``scripts/main.py`` TrajDLCLI with ``fit --config configs/<cell>.yaml``)
and the same dump primitive LightningCLI itself uses for its ``--dump``
(``parser.dump(..., skip_link_targets=False, skip_none=False)``), stopping at
``before_instantiate_classes`` so nothing is instantiated and no traffic is
sent anywhere.

The fixtures under this directory are the frozen pre-conversion truth used by
``py_tests/benchmark/test_tale_ctle_overlay_equivalence.py``: after the matrix
collapses onto base+city+variant layers, re-assembling each cell through the
new shell assembly must reproduce these recorded effective configs — the lock
compares the parsed JSON dumps for deep equality (not raw text bytes).  They are a
snapshot, NOT a regeneration target — rerunning this harvester after the
conversion would overwrite the goldens with post-conversion output and silence
the lock, so only rerun it deliberately when the frozen truth is meant to move.

Run from the repo root:

    .venv/bin/python py_tests/benchmark/fixtures/p3_config_golden/harvest.py
"""

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_ROOT = REPO_ROOT / "scripts" / "benchmark"

FAMILIES = {
    "tale": CONFIG_ROOT / "tale" / "configs",
    "ctle": CONFIG_ROOT / "ctle" / "configs",
}

EXPECTED_COUNTS = {"tale": 32, "ctle": 10}


def load_main_module():
    spec = importlib.util.spec_from_file_location(
        "trajdl_main_cli", REPO_ROOT / "scripts" / "main.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trajdl_main_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


class HarvestInterrupt(Exception):
    """Raised at ``before_instantiate_classes`` with the parsed config attached."""

    def __init__(self, cli):
        super().__init__("harvest: stop before instantiation")
        self.cli = cli


def make_capturing_cli(mod):
    class Capturing(mod.TrajDLCLI):
        def before_instantiate_classes(self):
            raise HarvestInterrupt(self)

    return Capturing


def harvest_cell(capturing_cls, config_path: Path) -> str:
    try:
        capturing_cls(
            args=["fit", "--config", str(config_path)],
            save_config_kwargs={"overwrite": True},
        )
    except HarvestInterrupt as interrupt:
        # the exact same flags lightning's LightningCLI._dump_config uses
        dump_text = interrupt.cli.parser.dump(
            interrupt.cli.config,
            format="json_indented",
            skip_link_targets=False,
            skip_none=False,
        )
        json.loads(dump_text)  # sanity: parseable json
        return dump_text
    raise RuntimeError(
        f"harvest of {config_path} never reached before_instantiate_classes"
    )


def main() -> None:
    mod = load_main_module()
    capturing_cls = make_capturing_cli(mod)
    total = 0
    for family, cfgdir in FAMILIES.items():
        yamls = sorted(cfgdir.glob("*.yaml"))
        assert (
            len(yamls) == EXPECTED_COUNTS[family]
        ), f"{family}: expected {EXPECTED_COUNTS[family]} configs, found {len(yamls)}"
        outdir = HERE / family
        outdir.mkdir(parents=True, exist_ok=True)
        for path in yamls:
            dump_path = outdir / f"{path.stem}.json"
            dump_path.write_text(
                harvest_cell(capturing_cls, path).rstrip() + "\n", encoding="utf-8"
            )
            total += 1
            print(f"harvested {family}/{path.stem}")
    assert total == 42, total
    print(f"wrote {total} golden fixtures under {HERE}")


if __name__ == "__main__":
    main()
