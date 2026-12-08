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

"""Teeth for the TrjSR best-checkpoint picker (pre-0.2.0 batch).

The bug this pins: the old inline pattern ``val.?vec_loss=([0-9eE.+-]+)`` in
``scripts/benchmark/trjsr/run.sh`` had no ``.ckpt`` anchor, so on the real
Lightning filename ``trjsr-epoch=04-val_vec_loss=0.0560.ckpt`` it captured
``0.0560.`` (trailing dot) — ``float()`` then failed for EVERY file and the
selection fell back to ``last.ckpt`` silently. Invariants locked here:

1. a capture is only ever a complete float anchored right before ``.ckpt``
   (float() on a capture cannot fail);
2. the val-loss-best file wins over ``last.ckpt`` across run dirs;
3. a fallback to ``last.ckpt`` still works but is LOUD (the picker reports the
   source so the caller warns; nothing parses silently).
"""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PICKER = REPO_ROOT / "scripts" / "benchmark" / "trjsr" / "scripts" / "pick_best_ckpt.py"


def _load_picker():
    spec = importlib.util.spec_from_file_location("trjsr_pick_best_ckpt", PICKER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_picker_script_exists():
    assert PICKER.is_file(), f"missing {PICKER}"


def test_trailing_dot_filename_parses_and_wins(tmp_path):
    """The exact golden-probe failure shape: 0.0560.ckpt must parse to 0.0560."""
    mod = _load_picker()
    run = tmp_path / "version_0" / "checkpoints"
    run.mkdir(parents=True)
    best = run / "trjsr-epoch=04-val_vec_loss=0.0560.ckpt"
    worse = run / "trjsr-epoch=09-val_vec_loss=0.0812.ckpt"
    last = run / "last.ckpt"
    for f in (best, worse, last):
        f.write_bytes(b"x")

    path, source = mod.pick_best(str(tmp_path))
    assert path == str(best)
    assert source == "best"


def test_integer_and_scientific_notations_parse(tmp_path):
    mod = _load_picker()
    run = tmp_path / "version_0" / "checkpoints"
    run.mkdir(parents=True)
    tiny = run / "trjsr-epoch=02-val_vec_loss=1.5e-05.ckpt"
    plain = run / "trjsr-epoch=03-val_vec_loss=12.5.ckpt"
    whole = run / "trjsr-epoch=04-val_vec_loss=7.ckpt"
    for f in (tiny, plain, whole):
        f.write_bytes(b"x")

    path, source = mod.pick_best(str(tmp_path))
    assert path == str(tiny)
    assert source == "best"


def test_best_across_run_dirs_beats_last(tmp_path):
    mod = _load_picker()
    v0 = tmp_path / "version_0" / "checkpoints"
    v1 = tmp_path / "version_1" / "checkpoints"
    v0.mkdir(parents=True)
    v1.mkdir(parents=True)
    a = v0 / "trjsr-epoch=01-val_vec_loss=0.5000.ckpt"
    b = v1 / "trjsr-epoch=02-val_vec_loss=0.2500.ckpt"
    a.write_bytes(b"x")
    b.write_bytes(b"x")

    path, source = mod.pick_best(str(tmp_path))
    assert path == str(b)
    assert source == "best"


def test_unparseable_names_fall_back_to_last_loudly(tmp_path):
    """Fallback survives but is reported via source='last' (caller must warn)."""
    mod = _load_picker()
    run = tmp_path / "version_0" / "checkpoints"
    run.mkdir(parents=True)
    weird = run / "trjsr-epoch=04-some_other_metric=0.1.ckpt"
    last = run / "last.ckpt"
    weird.write_bytes(b"x")
    last.write_bytes(b"x")

    path, source = mod.pick_best(str(tmp_path))
    assert path == str(last)
    assert source == "last"


def test_no_ckpt_at_all_is_an_error(tmp_path):
    """Nothing checkpoint-like must be an error, never an empty stdout."""
    mod = _load_picker()
    (tmp_path / "version_0").mkdir()
    with pytest.raises(RuntimeError):
        mod.pick_best(str(tmp_path))


def test_missing_dir_is_file_not_found(tmp_path):
    mod = _load_picker()
    with pytest.raises(FileNotFoundError):
        mod.pick_best(str(tmp_path / "does-not-exist"))


def test_run_sh_wires_the_picker_and_bans_the_old_inline_pattern():
    text = (REPO_ROOT / "scripts" / "benchmark" / "trjsr" / "run.sh").read_text(
        encoding="utf-8"
    )
    assert "pick_best_ckpt.py" in text
    # the unanchored trailing-dot class must not come back
    assert 'r"val.?vec_loss=([0-9eE.+-]+)"' not in text
