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

import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, Optional, Union

import numpy as np
import torch

from ...common.samples import TULERSample
from ..arrow import LocSeqDataset
from ..arrow.convert import primitive_to_numpy, varlen_to_padded
from .abstract import BaseLocSeqDataModule

#: Content tag of the open user-map JSON document written by
#: :func:`save_user_map`.
USER_MAP_FORMAT = "trajdl_user_map"

#: Schema version of that document.
USER_MAP_SCHEMA_VERSION = 1


def _validate_user_map(user_map: object, origin: str) -> Dict[str, int]:
    """Type-validate a decoded user map: ``Dict[str, int]`` of row indexes."""
    if not isinstance(user_map, dict):
        raise ValueError(
            f"{origin}: user map must be a mapping of user ids to indexes "
            f"(got {type(user_map).__name__})"
        )
    for user, idx in user_map.items():
        if not isinstance(user, str):
            raise ValueError(
                f"{origin}: user map keys must be user id strings, got "
                f"{type(user).__name__} ({user!r})"
            )
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(
                f"{origin}: user map values must be non-negative int "
                f"indexes, got {idx!r} for user {user!r}"
            )
    return user_map  # type: ignore[return-value]


def save_user_map(user_map: Dict[str, int], path: Union[str, Path]) -> None:
    """Persist a TULER user map as an open JSON document.

    The document is the ``trajdl_user_map`` envelope (``format`` tag,
    ``schema_version``, and the ``user_map`` object mapping user ids to
    row indexes); it is plain JSON — inspectable and free of pickle's
    code-execution exposure.
    """
    _validate_user_map(user_map, "user_map")
    document = {
        "format": USER_MAP_FORMAT,
        "schema_version": USER_MAP_SCHEMA_VERSION,
        "user_map": dict(user_map),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f, ensure_ascii=False, allow_nan=False)


def load_user_map(
    path: Union[str, Path], allow_legacy_pickle_user_map: bool = False
) -> Dict[str, int]:
    """Load a user map persisted by :func:`save_user_map`.

    Content sniffing routes by the leading byte: ``{`` is parsed as the
    ``trajdl_user_map`` JSON document (format tag, schema version and the
    ``Dict[str, int]`` payload are validated); anything else is a legacy
    pickle user map: refused by default, because unpickling executes
    arbitrary code from the file. ``allow_legacy_pickle_user_map=True``
    opts in explicitly for a user map from a trusted source (emits
    :class:`DeprecationWarning`, and the unpickled payload is type-checked).
    """
    origin = str(path)
    with open(path, "rb") as f:
        data = f.read()
    if not data.strip():
        raise ValueError(f"{origin}: empty user map file")
    if data.lstrip().startswith(b"{"):
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{origin}: looks like a trajdl user-map JSON file but is "
                f"not valid JSON: {exc}"
            ) from exc
        if not isinstance(doc, dict) or doc.get("format") != USER_MAP_FORMAT:
            raise ValueError(
                f"{origin}: not a trajdl user-map document (format tag "
                f"{doc.get('format')!r} if dict, expected "
                f"{USER_MAP_FORMAT!r})"
            )
        version = doc.get("schema_version")
        if version != USER_MAP_SCHEMA_VERSION:
            raise ValueError(
                f"{origin}: unsupported user-map schema version {version!r}, "
                f"this trajdl version reads {USER_MAP_SCHEMA_VERSION!r}"
            )
        if set(doc) != {"format", "schema_version", "user_map"}:
            expected_members = {"format", "schema_version", "user_map"}
            raise ValueError(
                f"{origin}: user-map document top-level members must be "
                f"exactly {sorted(expected_members)} (got {sorted(doc)})"
            )
        return _validate_user_map(doc["user_map"], origin)

    if not allow_legacy_pickle_user_map:
        raise ValueError(
            f"{origin}: not a trajdl user-map JSON file; loading a legacy "
            "pickle user map is refused by default because unpickling "
            "executes arbitrary code embedded in the file (remote code "
            "execution risk). Re-save the user map with save_user_map() to "
            "produce the open JSON format, or pass "
            "allow_legacy_pickle_user_map=True only for user maps from a "
            "trusted source"
        )
    warnings.warn(
        f"loading {origin} via the legacy pickle format executes arbitrary "
        "code from the file and is deprecated; re-save the user map with "
        "save_user_map() to produce the open JSON format",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        user_map = pickle.loads(data)
    except Exception as exc:  # noqa: BLE001 - re-raised as a clear ValueError
        raise ValueError(
            f"{origin}: neither a trajdl user-map JSON file nor a readable "
            f"legacy pickle file: {exc}"
        ) from exc
    return _validate_user_map(user_map, origin)


@dataclass
class TULERDataModule(BaseLocSeqDataModule):
    user_map: Optional[Union[str, Dict[str, int]]] = None
    allow_legacy_pickle_user_map: bool = False
    path_params: ClassVar[tuple[str, ...]] = ("user_map",)

    def __post_init__(self):
        super().__post_init__()

    def setup(self, stage: str):
        super().setup(stage=stage)

        if isinstance(self.user_map, str):
            # key是user_id, idx是从0开始的下标
            self.user_map: Dict[str, int] = load_user_map(
                self.user_map,
                allow_legacy_pickle_user_map=self.allow_legacy_pickle_user_map,
            )
        elif not isinstance(self.user_map, dict):
            raise ValueError(
                "user_map should be path of user_map or the user_map instance"
            )

    def collate_function(self, ds: LocSeqDataset):
        # 批量编码 + 向量化 padding / 排序 / 标签映射，替代逐行
        # ListScalar 迭代 + 标量 as_py
        loc_flat, offsets = self.tokenizer.encode_locseq_batch(ds.seq)
        lens = np.diff(offsets)
        idx_sorted = np.argsort(lens)[::-1]

        src = torch.from_numpy(
            varlen_to_padded(loc_flat, offsets, pad_value=self.tokenizer.pad)[
                idx_sorted
            ]
        )
        seq_len = [int(lens[i]) for i in idx_sorted]
        id_vals = primitive_to_numpy(ds.entity_id)
        labels = torch.LongTensor([self.user_map[v] for v in id_vals[idx_sorted]])

        return TULERSample(
            src=src,
            seq_len=seq_len,
            labels=labels,
        )
