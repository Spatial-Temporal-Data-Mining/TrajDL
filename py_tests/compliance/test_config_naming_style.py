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

"""Benchmark-config ``default_root_dir`` naming style.

Every ``scripts/benchmark/*/configs/*.yaml`` that sets ``trainer.default_root_dir``
must write the house form ``output/<dataset>[/<stage>]`` (an optional trailing
slash is tolerated — the trailing-slash pool is a separate open item, not this
gate).  The first segment after ``output/`` names the DATASET and may never be a
bare stage word: a bare-stage root (``output/pretrain``) files different datasets
on top of each other and is exactly the outlier the two owner rulings of
2026-12-04 (blue) and 2026-12-05 (unitraj) closed.  The stage-word set below is
the closed set of stage names this repo's configs use as second segments
(pretrain / train / classification / finetune / teacher / student); dataset names
that merely contain a stage-ish token (``gowalla_gru1``, ``gowalla_bilstm``) are
whole segments and pass as seg1.

Scan functions are root-parameterized (``scan_naming_violations(root)``) so the
teeth tests below (synthetic tmp_path trees) and the real-repo census share one
code path.  Repo root is derived from this file's location, overridable via
``TRAJDL_REPO_ROOT`` (house pattern of the sibling compliance guards).
"""

import os
from pathlib import Path

import yaml

REPO = Path(os.environ.get("TRAJDL_REPO_ROOT") or Path(__file__).resolve().parents[2])

CONFIGS_GLOB = "scripts/benchmark/*/configs/*.yaml"

#: Closed set of stage names; a bare-stage root like ``output/pretrain`` is the
#: red shape.  Second segments after a dataset name are unconstrained (the
#: real tree uses exactly these six, but the gate's job is the seg1 rule).
STAGE_WORDS = frozenset(
    {"pretrain", "train", "classification", "finetune", "teacher", "student"}
)


def iter_default_root_dirs(root: Path) -> list[tuple[str, str]]:
    """Every ``(relpath, value)`` string ``default_root_dir`` under *root*'s benchmark configs."""
    found: list[tuple[str, str]] = []
    for path in sorted(root.glob(CONFIGS_GLOB)):

        def _walk(node: object) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "default_root_dir" and isinstance(value, str):
                        found.append((path.relative_to(root).as_posix(), value))
                    _walk(value)
            elif isinstance(node, list):
                for value in node:
                    _walk(value)

        _walk(yaml.safe_load(path.read_text(encoding="utf-8")))
    return found


def naming_violation(value: str) -> str | None:
    """Reason string if *value* breaks the house form, else ``None``."""
    stripped = value.rstrip("/")
    if not stripped.startswith("output/"):
        return f"must start with 'output/' (got {value!r})"
    segments = stripped[len("output/") :].split("/")
    if not 1 <= len(segments) <= 2 or not all(segments):
        return (
            "must be output/<dataset> or output/<dataset>/<stage> with non-empty "
            f"segments (got {value!r}: {segments})"
        )
    if segments[0] in STAGE_WORDS:
        return (
            f"first segment {segments[0]!r} is a bare stage word — the form is "
            f"output/<dataset>[/<stage>], never output/<stage> (got {value!r})"
        )
    return None


def scan_naming_violations(root: Path) -> dict[str, str]:
    """Return {relpath: reason} for every house-form violation under *root*."""
    out: dict[str, str] = {}
    for relpath, value in iter_default_root_dirs(root):
        reason = naming_violation(value)
        if reason is not None:
            out[relpath] = reason
    return out


def _write_fixture(root: Path, dataset: str, value: str) -> Path:
    config = root / "scripts/benchmark" / dataset / "configs" / "cfg.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(f"trainer:\n  default_root_dir: {value}\n", encoding="utf-8")
    return config


# ---------------------------------------------------------------------------
# Real-repo census (positive witness)
# ---------------------------------------------------------------------------


def test_benchmark_configs_census():
    """The scan face is the full benchmark-config tree: exact file census.

    Pinning the count turns a config added/removed under
    ``scripts/benchmark/*/configs/`` into a visible census break, so the
    naming gate below can never silently shrink.
    """
    files = sorted(REPO.glob(CONFIGS_GLOB))
    assert len(files) == 63, (
        f"expected the 63-file benchmark-config census, scanned {len(files)}: "
        f"update this census deliberately if configs were added/removed"
    )


def test_all_default_root_dirs_follow_house_form():
    """Zero naming-style violations across every benchmark config (all-green)."""
    violations = scan_naming_violations(REPO)
    detail = "\n".join(
        f"  {path}: {reason}" for path, reason in sorted(violations.items())
    )
    assert not violations, (
        "trainer.default_root_dir values must follow config_yaml_standard §5.2 "
        f"house form output/<dataset>[/<stage>]:\n{detail}"
    )


def test_unitraj_config_is_the_closed_residual():
    """The two closed outliers stay closed (blue and unitraj owner-ruling pins)."""
    pinned = {
        "scripts/benchmark/blue/configs/porto_pretrain.yaml": "output/porto/pretrain",
        "scripts/benchmark/blue/configs/porto_classification.yaml": (
            "output/porto/classification"
        ),
        "scripts/benchmark/unitraj/configs/worldtrace_pretrain.yaml": (
            "output/worldtrace/pretrain"
        ),
    }
    values = dict(iter_default_root_dirs(REPO))
    for path, expected in pinned.items():
        assert values.get(path) == expected, (
            f"{path}: default_root_dir drifted to {values.get(path)!r}, "
            f"expected {expected!r}"
        )


# ---------------------------------------------------------------------------
# Teeth (negative + positive witnesses on synthetic trees)
# ---------------------------------------------------------------------------


def test_bare_stage_root_is_red(tmp_path):
    """``output/pretrain`` (no dataset layer) is the shape the rulings closed."""
    _write_fixture(tmp_path, "fake", "output/pretrain")
    violations = scan_naming_violations(tmp_path)
    assert "scripts/benchmark/fake/configs/cfg.yaml" in violations
    assert "bare stage word" in violations["scripts/benchmark/fake/configs/cfg.yaml"]


def test_output_root_alone_is_red(tmp_path):
    """``output/`` (no segment at all) fails the census."""
    _write_fixture(tmp_path, "fake", "output/")
    assert scan_naming_violations(tmp_path)


def test_foreign_prefix_is_red(tmp_path):
    """A root outside ``output/`` (``foo/porto``) fails the census."""
    _write_fixture(tmp_path, "fake", "foo/porto")
    assert scan_naming_violations(tmp_path)


def test_house_forms_are_green(tmp_path):
    """Dataset-only, dataset/stage, trailing slash, and stage-substring dataset
    names (``gowalla_gru1``) all pass.
    """
    _write_fixture(tmp_path, "a", "output/porto")
    _write_fixture(tmp_path, "b", "output/porto/pretrain")
    _write_fixture(tmp_path, "c", "output/gowalla/")
    _write_fixture(tmp_path, "d", "output/gowalla_gru1/")
    assert scan_naming_violations(tmp_path) == {}
