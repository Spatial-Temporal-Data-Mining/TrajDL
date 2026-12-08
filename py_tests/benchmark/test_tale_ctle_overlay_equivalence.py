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

"""Equivalence lock for the tale/ctle base+overlay config conversion.

For each of the 42 matrix cells the golden fixture (harvested pre-conversion,
see fixtures/p3_config_golden/harvest.py) records the effective parsed config
of the old full-copy yaml.  This test re-assembles every cell through the NEW
stack the family shells use — the per-family ``config_layers.sh`` helper, the
single source of truth for the layer assembly — dumps it with the same
``parser.dump`` path as the harvester, and asserts deep equality with the
golden.  Because the test drives the very same shell helper that
``{run,pretrain,train}.sh`` source, it validates the exact ``--config``
lines production runs against, not a parallel re-implementation.

Teeth check (task brief step 2): ``test_harness_catches_corrupted_overlay``
perturbs one overlay key in a copied tree and asserts the comparison notices.

Fail-fast teeth (task 8 Scope C): the family shells load cell args through
``tale_cell_load`` / ``ctle_cell_load``, which relay the assembly exit status
through a temp file.  The previous ``mapfile < <(...)`` idiom dropped it, so a
bad variant left an EMPTY arg array and python still launched (fail-open).
A stub ``python`` on PATH pins that the failure paths abort before python runs.
"""

import importlib.util
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "scripts" / "benchmark"
GOLDEN_ROOT = Path(__file__).resolve().parent / "fixtures" / "p3_config_golden"

# Every test here parses run.sh cells or drives tale run.sh through a fresh
# child (CLI contract).
pytestmark = pytest.mark.subprocess


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    spec.loader.exec_module(mod := importlib.util.module_from_spec(spec))
    return mod


_harvest = _load_by_path("harvest_p3_config_golden", GOLDEN_ROOT / "harvest.py")

TALE_CITIES = ("foursquare_ist", "foursquare_jkt", "foursquare_nyc", "foursquare_tky")
TALE_VARIANTS = (
    "finetune",
    "finetune_author",
    "finetune_w2v_ns",
    "finetune_w2v_hs",
    "pretrain",
    "random",
    "w2v_ns_pretrain",
    "w2v_hs_pretrain",
)
CTLE_DATASETS = ("foursquare_jkt", "foursquare_nyc", "foursquare_tky", "gowalla", "pek")
CTLE_STAGES = ("pretrain", "finetune")


@pytest.fixture(scope="module")
def capturing_cli():
    mod = _harvest.load_main_module()
    return _harvest.make_capturing_cli(mod)


def _parse_cell(cell_id: str) -> tuple[str, str, str]:
    """cell id -> (family, dataset/city, variant-or-stage overlay filename)."""
    family, cell = cell_id.split("/", 1)
    if family == "tale":
        for city in TALE_CITIES:
            if cell.startswith(city + "_"):
                variant = cell[len(city) + 1 :]
                assert variant in TALE_VARIANTS, cell_id
                return family, city, f"{variant}.yaml"
    else:
        for ds in CTLE_DATASETS:
            for stage in CTLE_STAGES:
                if cell == f"{ds}_{stage}":
                    return family, ds, f"{stage}.yaml"
    raise AssertionError(f"unparsable cell id: {cell_id}")


def _all_cells() -> list[str]:
    cells = []
    for family in ("tale", "ctle"):
        for path in sorted((GOLDEN_ROOT / family).glob("*.json")):
            cells.append(f"{family}/{path.stem}")
    assert len(cells) == 42, cells
    return cells


def cell_args_from_shell(
    family: str, dataset: str, overlay: str, root: Path | None = None
) -> list[str]:
    """Assemble the cell's LightningCLI args via the family shell helper.

    The helper prints its args NUL-delimited on stdout; we hand back exactly
    that list (config paths kept cwd-relative, as the shells pass them).
    """
    root = root or BENCH
    family_dir = root / family
    helper = family_dir / "config_layers.sh"
    if not helper.is_file():
        raise AssertionError(f"missing shell assembly helper: {helper}")
    fn = "tale_cell_args" if family == "tale" else "ctle_cell_args"
    script = f"source {shlex.quote(str(helper))} && {fn} {shlex.quote(overlay)}"
    proc = subprocess.run(
        ["bash", "-c", script],
        cwd=family_dir,
        env={"DATASET": dataset, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"{fn} {overlay} (DATASET={dataset}) failed:\n{proc.stderr.decode()}"
    return [a.decode() for a in proc.stdout.split(b"\0") if a]


def assemble_dump(
    capturing_cli, family: str, dataset: str, overlay: str, root: Path | None = None
) -> dict:
    args = cell_args_from_shell(family, dataset, overlay, root=root)
    # Parse in-process for speed; --config paths resolve exactly like the
    # shell invocation (cwd-relative "configs/…" inside the family dir).
    abs_args = ["fit"]
    take_next = False
    for arg in args:
        abs_args.append(arg)
        if arg == "--config":
            take_next = True
        elif take_next:
            abs_args[-1] = str((root or BENCH) / family / arg)
            take_next = False
    try:
        capturing_cli(args=abs_args, save_config_kwargs={"overwrite": True})
    except _harvest.HarvestInterrupt as interrupt:
        dump = interrupt.cli.parser.dump(
            interrupt.cli.config,
            format="json_indented",
            skip_link_targets=False,
            skip_none=False,
        )
        return json.loads(dump)
    raise RuntimeError("assembly never reached before_instantiate_classes")


@pytest.mark.parametrize("cell_id", _all_cells())
def test_cell_assembly_matches_golden(cell_id, capturing_cli):
    family, dataset, overlay = _parse_cell(cell_id)
    golden = json.loads(
        (GOLDEN_ROOT / family / f"{Path(cell_id).stem}.json").read_text()
    )
    assembled = assemble_dump(capturing_cli, family, dataset, overlay)
    assert (
        assembled == golden
    ), f"cell {cell_id!r} assembly diverges from the harvested golden"


def test_harness_catches_corrupted_overlay(tmp_path, capturing_cli):
    """Step-2 teeth: a one-key overlay corruption must be noticed."""
    fake_root = tmp_path / "benchmark"
    for family in ("tale", "ctle"):
        shutil.copytree(BENCH / family / "configs", fake_root / family / "configs")
        shutil.copy(
            BENCH / family / "config_layers.sh", fake_root / family / "config_layers.sh"
        )
    base = fake_root / "tale" / "configs" / "base.yaml"
    text = base.read_text()
    assert (
        "\nseed_everything: 42\n" in text
    ), "tale base.yaml must carry the seed constant"
    base.write_text(
        text.replace("\nseed_everything: 42\n", "\nseed_everything: 43\n", 1)
    )
    golden = json.loads(
        (GOLDEN_ROOT / "tale" / "foursquare_nyc_finetune.json").read_text()
    )
    assembled = assemble_dump(
        capturing_cli, "tale", "foursquare_nyc", "finetune.yaml", root=fake_root
    )
    assert assembled != golden, "perturbation of base.yaml seed went unnoticed"
    assert assembled["fit"]["seed_everything"] == 43


def test_golden_is_stable(capturing_cli):
    """Re-assembling the same cell twice yields identical dumps."""
    a = assemble_dump(capturing_cli, "ctle", "gowalla", "finetune.yaml")
    b = assemble_dump(capturing_cli, "ctle", "gowalla", "finetune.yaml")
    assert a == b


# ---------------------------------------------------------------------------
# Fail-fast teeth (task 8 Scope C).  The shells must abort BEFORE launching
# python when cell assembly fails; the old ``mapfile < <(cell_args …)`` idiom
# swallowed the helper's exit status and ran python with an empty arg array.
# A stub ``python`` on PATH records argv only if it is actually invoked.
# ---------------------------------------------------------------------------


def _stub_python(tmp_path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do printf "%s\\n" "$a" >> "${PYTHON_STUB_ARGV}"; done\n'
        "exit 0\n"
    )
    stub.chmod(0o755)
    return bin_dir, tmp_path / "python_argv"


def _run_tale_train(tmp_path, finetune_config: str):
    bin_dir, argv_file = _stub_python(tmp_path)
    proc = subprocess.run(
        ["bash", "train.sh"],
        cwd=BENCH / "tale",
        env={
            "DATASET": "foursquare_nyc",
            "FINETUNE_CONFIG": finetune_config,
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "PYTHON_STUB_ARGV": str(argv_file),
            "TMPDIR": str(tmp_path),
        },
        capture_output=True,
        check=False,
    )
    return proc, argv_file


def test_bad_finetune_config_aborts_before_python(tmp_path):
    proc, argv_file = _run_tale_train(tmp_path, "nope.yaml")
    assert proc.returncode != 0, "bad FINETUNE_CONFIG slipped through the shell"
    assert b"unknown variant" in proc.stderr
    assert not argv_file.exists(), "python was launched with un-assembled args"


def test_legacy_fullname_finetune_config_warns_and_maps(tmp_path):
    """The legacy full-name form still works, but warns and maps to the overlay."""
    proc, argv_file = _run_tale_train(tmp_path, "foursquare_nyc_finetune_author.yaml")
    assert proc.returncode == 0, proc.stderr.decode()
    err = proc.stderr.decode().lower()
    assert "warning" in err and "legacy" in err, proc.stderr.decode()
    seen = argv_file.read_text().splitlines()
    assert "configs/base.yaml" in seen
    assert "configs/finetune_author.yaml" in seen
    assert "configs/foursquare_nyc_finetune_author.yaml" not in seen


@pytest.mark.parametrize(
    ("family", "loader", "overlay"),
    [
        ("tale", "tale_cell_load", "pretrain.yaml"),
        ("ctle", "ctle_cell_load", "finetune.yaml"),
    ],
)
def test_cell_load_without_dataset_fails_fast(family, loader, overlay, tmp_path):
    """Under set -e the loader must abort the script, not yield an empty array."""
    script = f"set -euo pipefail; source config_layers.sh && {loader} {overlay} && echo REACHED"
    proc = subprocess.run(
        ["bash", "-c", script],
        cwd=BENCH / family,
        env={"PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path)},
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    assert b"REACHED" not in proc.stdout
