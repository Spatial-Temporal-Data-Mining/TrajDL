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

"""One-shot conversion boundary: authors' ``foursquare.pk`` -> open artifacts.

L3 reproduction path (DeepMove, WWW'18):

1. download the authors' released ``foursquare.pk`` from their public
   reference implementation (``vonfeng/DeepMove``, ``data/foursquare.pk``);
2. run this converter ONCE — it is the only place in the deepmove suite
   that ever touches a pickle;
3. run train/eval on the emitted open artifacts (same ``STAGES`` recipe as
   the hub branch, see the suite README).

The pipeline proper (``samples.py`` / ``run.sh``) stays pickle-free: the
converter emits exactly the artifacts the hub branch produces —
``train_ds`` / ``test_ds`` (LocSeqDataset, ``ts_seq`` encoding per the
samples.py module docstring) + one ``*_meta.parquet`` per split +
``tokenizer.json`` — by reusing ``samples.emit_locseqdataset`` and
``samples.fit_tokenizer``, so the two branches are byte-comparable by
construction.

Guards (house P1 converter pattern: registration + integrity pin +
convert-to-open-format):

* **SHA-256 pin** — the released artifact is pinned by digest
  (:data:`AUTHOR_PK_SHA256`); a mismatch is refused BEFORE any unpickle.
* **Default-refusal trust flag** — unpickling executes arbitrary code from
  the file, so the read is refused without ``--i_trust_this_pickle``;
  granted, a :class:`RuntimeWarning` is emitted (P1/P6 door semantics).
* **Payload sanity** — the authors' recorded shape (886 users / 10,497 locs
  / 6,745 train + 2,126 test sessions) is checked after load; a wrong shape
  refuses with a descriptive error.

Usage:

    python scripts/benchmark/deepmove/scripts/convert.py \
        --pk_path /path/to/foursquare.pk --output_folder <DIR> \
        --i_trust_this_pickle
"""

import argparse
import hashlib
import os
import pickle
import sys
import warnings
from pathlib import Path

# Sibling-module import: this CLI runs by path (no package), so put the
# scripts directory on sys.path before importing samples.  samples.py itself
# is pickle-free — this file is the suite's only pickle read.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import samples  # noqa: E402

#: SHA-256 of the authors' released ``foursquare.pk`` (13,690,551 bytes).
#: Provenance: the file as distributed in ``vonfeng/DeepMove``
#: ``data/foursquare.pk``; the digest below was computed with ``sha256sum``
#: from one local copy of that release — a single-source pin (one copy
#: digested once, not a cross-copy agreement).
AUTHOR_PK_SHA256 = "aa07adf4647e5f652e92c458010ef11a3d9ed4cf7f05ed2a2f38c013ae211c90"

#: The authors' recorded payload shape (``data_neural`` users, ``vid_list``
#: locations, train/test session counts; verified against the pinned release).
AUTHOR_USERS = 886
AUTHOR_LOCS = 10497
AUTHOR_TRAIN_SESSIONS = 6745
AUTHOR_TEST_SESSIONS = 2126


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert(
    pk_path: str | Path, output_folder: Path, trust_pickle: bool = False
) -> None:
    """Convert the authors' released ``foursquare.pk`` to the open artifacts.

    Refusal order: trust gate first (no byte of the file is even opened),
    then the SHA-256 integrity pin (hashed read-only, nothing deserialized),
    and only then the unpickle — followed by the payload-shape check before
    any artifact is written.
    """
    pk_path = Path(pk_path)
    if not trust_pickle:
        raise ValueError(
            f"{pk_path}: the authors' foursquare.pk is a pickle; unpickling it "
            "executes arbitrary code embedded in the file (and encoding="
            "'latin1' additionally decodes the python-2 str/bytes mix silently). "
            "Pass --i_trust_this_pickle only for a file taken verbatim from the "
            "DeepMove authors' release"
        )
    digest = _sha256(pk_path)
    if digest != AUTHOR_PK_SHA256:
        raise ValueError(
            f"{pk_path}: sha256 {digest} does not match the pin for the "
            f"authors' released foursquare.pk ({AUTHOR_PK_SHA256}); refusing "
            "to unpickle an artifact that is not the recorded release — "
            "re-download it from vonfeng/DeepMove data/foursquare.pk"
        )
    warnings.warn(
        f"unpickling {pk_path} executes arbitrary code embedded in the file "
        "(--i_trust_this_pickle granted)",
        RuntimeWarning,
        stacklevel=2,
    )
    with open(pk_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    users = data["data_neural"]
    n_train = sum(len(rec["train"]) for rec in users.values())
    n_test = sum(len(rec["test"]) for rec in users.values())
    shape = {
        "users": (len(users), AUTHOR_USERS),
        "locs": (len(data["vid_list"]), AUTHOR_LOCS),
        "train sessions": (n_train, AUTHOR_TRAIN_SESSIONS),
        "test sessions": (n_test, AUTHOR_TEST_SESSIONS),
    }
    wrong = {k: v for k, v in shape.items() if v[0] != v[1]}
    if wrong:
        raise ValueError(
            f"{pk_path}: payload shape does not match the authors' release — "
            + ", ".join(
                f"{k}: got {got}, expected {want}" for k, (got, want) in wrong.items()
            )
            + "; the pinned digest matched but the content does not carry the "
            "recorded data_neural/vid_list shape"
        )
    print(
        f"author pk: users={len(users)}, "
        f"locs={len(data['vid_list'])}, parameters={data['parameters']}"
    )

    train_records = {"sessions": [], "user_ids": []}
    test_records = {"sessions": [], "user_ids": []}
    for uid_index, rec in users.items():
        for sid in rec["train"]:
            train_records["sessions"].append(rec["sessions"][sid])
            train_records["user_ids"].append(uid_index)
        for sid in rec["test"]:
            test_records["sessions"].append(rec["sessions"][sid])
            test_records["user_ids"].append(uid_index)

    samples.emit_locseqdataset(
        {"train_ds": train_records, "test_ds": test_records}, output_folder
    )
    samples.fit_tokenizer(train_records, test_records, output_folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pk_path",
        type=Path,
        required=True,
        help="path to the authors' released foursquare.pk (sha256-pinned; "
        "download from vonfeng/DeepMove data/foursquare.pk)",
    )
    parser.add_argument(
        "--output_folder",
        type=Path,
        default=Path("output/deepmove"),
        help="output folder for train_ds / test_ds / *_meta.parquet / tokenizer.json",
    )
    parser.add_argument(
        "--i_trust_this_pickle",
        action="store_true",
        help="allow unpickling --pk_path (executes arbitrary code from the "
        "file); refused without this flag",
    )
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    convert(args.pk_path, args.output_folder, trust_pickle=args.i_trust_this_pickle)


if __name__ == "__main__":
    main()
