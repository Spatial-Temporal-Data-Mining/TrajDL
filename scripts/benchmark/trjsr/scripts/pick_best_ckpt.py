#!/usr/bin/env python3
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

"""Pick the val-loss-best TrjSR checkpoint from a lightning_logs tree.

Selection logic lives in ``trajdl.utils.find_best_checkpoint`` (called with
``metric_key="val_vec_loss"`` and ``recursive=True``): its pattern is
anchored at both ends and only ever captures a complete float, so a real
Lightning filename such as ``trjsr-epoch=04-val_vec_loss=0.0560.ckpt`` parses
instead of the old unanchored ``val.?vec_loss=([0-9eE.+-]+)`` capture that
took the trailing dot of ``0.0560.`` and made ``float()`` fail for EVERY
file, silently falling back to ``last.ckpt``.

This script is only the CLI face plus the ``last.ckpt`` fallback; invariants:

* a fallback to ``last.ckpt`` still works but is reported (source ``last``)
  and warned on stderr — never silent;
* a directory without any ``.ckpt`` at all is an error (non-zero exit), not
  an empty stdout.

Usage::

    python pick_best_ckpt.py CKPT_DIR   # chosen checkpoint path on stdout
"""

from __future__ import annotations

import os
import sys

from trajdl.utils import find_best_checkpoint


def pick_best(ckpt_dir: str) -> tuple[str, str]:
    """Return ``(path, source)`` with source ``"best"`` (lowest val_vec_loss)
    or ``"last"`` (explicit fallback to ``last.ckpt``).

    Raises ``FileNotFoundError`` when *ckpt_dir* does not exist and
    ``RuntimeError`` when it contains no ``.ckpt`` file at all.
    """
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(ckpt_dir)
    try:
        return (
            find_best_checkpoint(ckpt_dir, metric_key="val_vec_loss", recursive=True),
            "best",
        )
    except ValueError:
        pass

    total = 0
    last_candidates: list[str] = []
    for root, _dirs, files in os.walk(ckpt_dir):
        for name in sorted(files):
            if not name.endswith(".ckpt"):
                continue
            path = os.path.join(root, name)
            if name == "last.ckpt":
                # Lightning nests it in version_X/checkpoints/ — collect every
                # copy; the highest version dir (lexicographic last) wins.
                last_candidates.append(path)
                continue
            # Reached only when no name matched best-regex; every non-last
            # checkpoint file is therefore unparsable for selection purposes.
            total += 1

    if last_candidates:
        if total:
            print(
                f"WARNING: {total} checkpoint file name(s) carried no parsable "
                f"val_vec_loss=<float>; verify the ModelCheckpoint filename "
                f"template — falling back to last.ckpt",
                file=sys.stderr,
            )
        return sorted(last_candidates)[-1], "last"

    raise RuntimeError(f"no .ckpt files under {ckpt_dir}")


def main() -> int:
    argv = sys.argv
    if len(argv) != 2:
        print(f"usage: {argv[0]} CKPT_DIR", file=sys.stderr)
        return 2
    try:
        path, _source = pick_best(argv[1])
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
