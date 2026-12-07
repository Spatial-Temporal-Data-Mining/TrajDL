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

"""DeepMove data module.

Session-level sample assembly (the authors' main.py / train.py semantics; see the
per-method docstrings for the batching):

- long-history models (``attn_avg_long_user`` / ``attn_local_long``): a sample =
  (flattened history, current session); train starts at the user's 2nd train
  session (c=0 has no history, the authors skip it with continue); test covers
  all test sessions, history = all of that user's train sessions + the earlier
  test sessions.
- simple models: a sample = the current session, no history.
- history is flattened in session order (not re-sorted by time); adjacent points
  with the same tim48 are merged into a mean-pool group (``history_count``
  semantics).

``*_meta.parquet`` (produced by samples.py, row order aligned with the
LocSeqDataset) provides the ``user_id`` of each row — long-history assembly
across rows/splits depends on it.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from ...common.samples import DeepMoveSample
from ..arrow.convert import flat_values_offsets
from .abstract import BaseLocSeqDataModule

# ts_seq 编码模数（samples.py：ts = position * 100 + tim48）
TIM_MODULUS = 100

LONG_HISTORY_MODES = frozenset({"attn_avg_long_user", "attn_local_long"})


class _RowStore:
    """Pre-encoded view over all dataset rows (built once in setup).

    Both loc ids and tim48 are stored as flat + offsets; ``__getitem__`` takes a
    per-row numpy view by slicing, replacing per-row tokenizer encoding and Arrow
    scalar as_py on every epoch.
    """

    def __init__(self, ds, tokenizer):
        self.loc_flat, self.loc_offsets = tokenizer.encode_locseq_batch(ds.seq)
        ts_values, ts_offsets = flat_values_offsets(ds.ts_seq)
        self.tim_flat = ts_values.astype(np.int64, copy=False) % TIM_MODULUS
        self.tim_offsets = ts_offsets

    def loc(self, row: int) -> np.ndarray:
        return self.loc_flat[self.loc_offsets[row] : self.loc_offsets[row + 1]]

    def tim(self, row: int) -> np.ndarray:
        return self.tim_flat[self.tim_offsets[row] : self.tim_offsets[row + 1]]


class _DeepMoveSampleDataset(Dataset):
    """Lightweight wrapper fetching data by sample index.

    Sample ≠ session row: in attn mode train skips c=0 and test includes all
    sessions; simple_long concatenates the whole split of each user into a single
    stream and a single sample (the authors' generate_input_long_history2).

    An index element = (sess_rows, hist_other_rows, hist_own_rows, uid):
    sess_rows / hist_own_rows index own_ds (this split), hist_other_rows index
    other_ds (test samples' history references rows of the train split).
    """

    def __init__(
        self,
        index: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]],
        own_store: _RowStore,
        other_store: _RowStore,
        long_history: bool,
    ):
        self.index = index
        self.own_store = own_store
        self.other_store = other_store
        self.long_history = long_history

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        sess_rows, hist_other, hist_own, uid = self.index[i]
        loc_parts, tim_parts = zip(
            *((self.own_store.loc(r), self.own_store.tim(r)) for r in sess_rows)
        )
        loc_ids = np.concatenate(loc_parts)
        tim48 = np.concatenate(tim_parts)
        sample = {
            "sess_loc": loc_ids[:-1],
            "sess_tim": tim48[:-1],
            "target": loc_ids[1:],
            "uid": uid,
            "hist_loc": np.empty(0, dtype=np.int64),
            "hist_tim": np.empty(0, dtype=np.int64),
        }
        if self.long_history:
            # 作者语义：history 按会话序展平（train 会话在前、之前的 test 会话
            # 在后），不按时间重排；mean-pool 组 = 相邻同 tim48（原始顺序）
            parts = [
                (self.other_store.loc(r), self.other_store.tim(r)) for r in hist_other
            ]
            parts += [(self.own_store.loc(r), self.own_store.tim(r)) for r in hist_own]
            sample["hist_loc"] = np.concatenate([p[0] for p in parts])
            sample["hist_tim"] = np.concatenate([p[1] for p in parts])
        return sample


@dataclass
class DeepMoveDataModule(BaseLocSeqDataModule):
    """Session-level DataModule for DeepMove (the authors' protocol, no val: the authors select with test acc).

    Extra convention: next to ``train_ds_path`` / ``test_ds_path`` there must be a
    ``<name>_meta.parquet`` produced by samples.py (a ``user_id`` column, row order
    aligned with the dataset).
    ``uid_size`` is available after ``setup()`` (the framework reads it after its own
    ``setup()`` to build the uid embedding).
    """

    model_mode: str = "attn_avg_long_user"

    def __post_init__(self):
        super().__post_init__()
        if self.model_mode not in LONG_HISTORY_MODES | {"simple", "simple_long"}:
            raise ValueError(f"unknown model_mode: {self.model_mode}")
        self.long_history = self.model_mode in LONG_HISTORY_MODES
        self.uid_size = 0

    # ----- sample index -----

    @staticmethod
    def _rows_by_user(user_ids: Sequence[object]) -> Dict[object, List[int]]:
        rows: Dict[object, List[int]] = {}
        for row, user in enumerate(user_ids):
            rows.setdefault(user, []).append(row)
        return rows

    def _build_index(
        self,
        own_user_ids: Sequence[object],
        other_rows: Dict[object, List[int]],
        mode: str,
        user2idx: Dict[object, int],
    ) -> List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]]:
        index: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]] = []
        simple_long = self.model_mode == "simple_long"
        for user, rows in self._rows_by_user(own_user_ids).items():
            uid = user2idx[user]
            if simple_long:
                # 作者 simple_long：整个 split 的会话拼成单流，一个样本；
                # train 流 = 全部 train 会话，test 流 = 全部 test 会话
                index.append((tuple(rows), (), (), uid))
                continue
            prefix: List[int] = []
            for c, row in enumerate(rows):
                if mode == "train" and c == 0:
                    prefix.append(row)
                    continue
                if mode == "test":
                    hist_other = tuple(other_rows.get(user, []))
                    hist_own = tuple(prefix)
                else:
                    hist_other = ()
                    hist_own = tuple(prefix)
                index.append(((row,), hist_other, hist_own, uid))
                prefix.append(row)
        return index

    def setup(self, stage: str):
        super().setup(stage)
        # pyarrow read of the samples.py meta sidecars (no dataframe engine at
        # setup time; row order is the parquet order, identical iteration to
        # the retired polars read).  to_numpy(zero_copy_only=False) rather than
        # to_pylist: the DC-24 banned-API face of this file.
        train_users = pq.read_table(f"{self.train_ds_path}_meta.parquet")[
            "user_id"
        ].to_numpy(zero_copy_only=False)
        test_users = pq.read_table(f"{self.test_ds_path}_meta.parquet")[
            "user_id"
        ].to_numpy(zero_copy_only=False)
        users = sorted(set(train_users) | set(test_users))
        user2idx = {u: i for i, u in enumerate(users)}
        self.uid_size = len(users)

        train_rows = self._rows_by_user(train_users)
        test_rows = self._rows_by_user(test_users)
        self._train_index = self._build_index(train_users, test_rows, "train", user2idx)
        self._test_index = self._build_index(test_users, train_rows, "test", user2idx)

        # 全行预编码（每个 split 一次），__getitem__ 只做 numpy 视图拼接
        train_store = _RowStore(self.train_ds, self.tokenizer)
        test_store = _RowStore(self.test_ds, self.tokenizer)
        self._train_sample_ds = _DeepMoveSampleDataset(
            self._train_index,
            own_store=train_store,
            other_store=test_store,
            long_history=self.long_history,
        )
        self._test_sample_ds = _DeepMoveSampleDataset(
            self._test_index,
            own_store=test_store,
            other_store=train_store,
            long_history=self.long_history,
        )

    # ----- collate -----

    @staticmethod
    def _pad_grouped_history(sample: dict) -> dict:
        """Flattened history (session order) → mean-pool groups, replicating the authors' ``history_count`` semantics.

        The counting loop in the authors' train.py misses the final flush: the last
        tim48 run contributes only its first record (count=1) and the remaining
        tail records never take part in the mean-pool (the authors' pooling loop
        slices by counts in order, silently dropping records beyond sum(counts)).
        Here those tail records land in an extra dummy group (hist_group_len=0),
        masked out in collate by ``mask = len>0`` — bit-for-bit equivalent to the
        authors' group set.
        """
        flat_tim = sample["hist_tim"]
        n = len(flat_tim)
        if n == 0:
            sample["hist_group"] = np.zeros(0, dtype=np.int64)
            sample["hist_group_len"] = np.zeros(0, dtype=np.int64)
            sample["hist_tim_group"] = np.zeros(0, dtype=np.int64)
            return sample

        # 作者计数循环（train.py generate_input_long_history 逐行等价，无末次 flush）
        counts = [1]
        last_t = flat_tim[0]
        count = 1
        for t in flat_tim[1:]:
            if t == last_t:
                count += 1
            else:
                counts[-1] = count
                counts.append(1)
                last_t = t
                count = 1

        total = sum(counts)
        group = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        if total < n:
            # 尾部记录（最后 run 的第 2..k 条）→ dummy 组
            group = np.concatenate(
                [group, np.full(n - total, len(counts), dtype=np.int64)]
            )
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        sample["hist_group"] = group
        group_len = np.array(counts + [0] if total < n else counts, dtype=np.int64)
        sample["hist_group_len"] = group_len
        tim_group = flat_tim[np.asarray(starts, dtype=np.int64)]
        if total < n:
            tim_group = np.concatenate([tim_group, np.zeros(1, dtype=tim_group.dtype)])
        sample["hist_tim_group"] = tim_group
        return sample

    def collate_function(self, samples: List[dict]) -> DeepMoveSample:
        """Right padding within the batch. In simple mode the hist fields are empty placeholders (src_hist_len=0)."""
        batch = len(samples)
        pad = self.tokenizer.pad

        src_parts, src_tim_parts, src_mask_parts, hist_lens = [], [], [], []
        for s in samples:
            hist_loc, hist_tim = s["hist_loc"], s["hist_tim"]
            sess_loc, sess_tim = s["sess_loc"], s["sess_tim"]
            if self.long_history:
                src_loc = np.concatenate([hist_loc, sess_loc])
                src_t = np.concatenate([hist_tim, sess_tim])
                hist_lens.append(len(hist_loc))
            else:
                src_loc, src_t = sess_loc, sess_tim
                hist_lens.append(0)
            src_parts.append(src_loc)
            src_tim_parts.append(src_t)
            src_mask_parts.append(np.ones(len(src_loc), dtype=bool))

        def pad_2d(rows, fill):
            width = max(len(r) for r in rows)
            out = np.full((batch, width), fill)
            mask = np.zeros((batch, width), dtype=bool)
            for i, r in enumerate(rows):
                out[i, : len(r)] = r
                mask[i, : len(r)] = True
            return out, mask

        src, src_mask = pad_2d(src_parts, pad)
        src_tim, _ = pad_2d(src_tim_parts, 0)
        target, target_mask = pad_2d([s["target"] for s in samples], pad)

        hist_loc_rows = [s["hist_loc"] for s in samples]
        if self.long_history:
            hist_loc, hist_mask = pad_2d(hist_loc_rows, pad)
            for s in samples:
                self._pad_grouped_history(s)
            g_width = max(len(s["hist_group_len"]) for s in samples)
            h_width = hist_loc.shape[1]
            hist_group = np.zeros((batch, h_width), dtype=np.int64)
            hist_group_len = np.zeros((batch, g_width), dtype=np.int64)
            hist_group_mask = np.zeros((batch, g_width), dtype=bool)
            hist_tim_group = np.zeros((batch, g_width), dtype=np.int64)
            for i, s in enumerate(samples):
                ng = len(s["hist_group_len"])
                hist_group[i, : len(s["hist_group"])] = s["hist_group"]
                hist_group_len[i, :ng] = s["hist_group_len"]
                hist_group_mask[i, :ng] = np.asarray(s["hist_group_len"]) > 0
                hist_tim_group[i, :ng] = s["hist_tim_group"]
        else:
            hist_loc, hist_mask = np.zeros((batch, 1), dtype=np.int64), np.zeros(
                (batch, 1), dtype=bool
            )
            hist_group = np.zeros((batch, 1), dtype=np.int64)
            hist_group_len = np.zeros((batch, 1), dtype=np.int64)
            hist_group_mask = np.zeros((batch, 1), dtype=bool)
            hist_tim_group = np.zeros((batch, 1), dtype=np.int64)

        return DeepMoveSample(
            src=torch.from_numpy(src).long(),
            src_tim=torch.from_numpy(src_tim).long(),
            src_mask=torch.from_numpy(src_mask),
            src_hist_len=torch.tensor(hist_lens, dtype=torch.long),
            target=torch.from_numpy(target).long(),
            target_mask=torch.from_numpy(target_mask),
            hist_loc=torch.from_numpy(np.ascontiguousarray(hist_loc)).long(),
            hist_mask=torch.from_numpy(hist_mask),
            hist_group=torch.from_numpy(hist_group).long(),
            hist_group_len=torch.from_numpy(hist_group_len).long(),
            hist_group_mask=torch.from_numpy(hist_group_mask),
            hist_tim_group=torch.from_numpy(hist_tim_group).long(),
            uid=torch.tensor([s["uid"] for s in samples], dtype=torch.long),
        )

    # ----- dataloaders（样本级，覆写基类的会话行级 loader） -----

    def _sample_loader(
        self, sample_ds: Dataset, batch_size: int, shuffle: bool
    ) -> DataLoader:
        return DataLoader(
            sample_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_function,
            num_workers=self.num_cpus,
            pin_memory=True,
        )

    def train_dataloader(self) -> DataLoader:
        return self._sample_loader(
            self._train_sample_ds, self.train_batch_size, shuffle=True
        )

    def val_dataloader(self):
        # 作者协议：无独立 val，用 test 集做每 epoch 评估与模型选择（Style B）
        return self._sample_loader(
            self._test_sample_ds, self.val_batch_size, shuffle=False
        )

    def test_dataloader(self) -> DataLoader:
        return self._sample_loader(
            self._test_sample_ds, self.val_batch_size, shuffle=False
        )
