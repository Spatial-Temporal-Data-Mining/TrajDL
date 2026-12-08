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

"""C2 raw fast-path closed registry (data-boundary contract C2, tooth ②).

Contract statement (C2 tooth ②):
「C2 快路文件清单 = 登记表（多一个文件用 ndarray 算术即红）」。

Scan face = the three zones where the typed/raw boundary is contract-regulated:
``python/trajdl/datasets/**``, ``python/trajdl/tokenizers/**`` and
``scripts/benchmark/**``. A face file that imports numpy must carry a row in
FASTPATH_REGISTRY naming its contract admission (keep/migrate rows
R1-R4/R6/R9/R11, plus the role tags NUM/ING/EVAL/RUN
for in-layer numeric support, ingestion segments, the C10 eval-side face and
run-entry asset loading). One more file reaching for numpy without a row is
red; a row whose file stopped importing numpy (or vanished) is red too —
the registry is exact-match in both directions, and growing it requires a
contract revision.

NAMED_ARMS writes down the named boundary arms that live OUTSIDE the numpy
detector's reach: the EmbeddingBatch key dispatch (evaluation/ is not on the
scan face) and the three str-tokenizer lazy arms (they hold no numpy).
Each arm is pinned by its marker comment.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: Contract-regulated scan zones (this gate's census face).
SCAN_ZONES = ("python/trajdl/datasets", "python/trajdl/tokenizers", "scripts/benchmark")

_NUMPY_IMPORT = re.compile(
    r"^\s*(import numpy\b|from numpy\b|import .* import numpy\b)", re.M
)


#: Closed registry: every numpy-importing face file -> contract admission.
FASTPATH_REGISTRY = {
    "python/trajdl/datasets/arrow/abstract.py": "R1: Arrow↔numpy 零拷贝列视图（matrix/flat 快路管道）",
    "python/trajdl/datasets/arrow/convert.py": "R1/R2: 零拷贝列视图 + varlen_to_padded 唯一具名 pad 源",
    "python/trajdl/datasets/arrow/ext/t2vec.py": "R1: 具名 ext 矩阵访问",
    "python/trajdl/datasets/arrow/ext/trjsr.py": "R1: 具名 ext 矩阵访问",
    "python/trajdl/datasets/arrow/ext/unitraj.py": "R1: 具名 ext 矩阵访问",
    "python/trajdl/datasets/arrow/traj.py": "R6: Trajectory.from_numpy 构造期全量复制",
    "python/trajdl/datasets/modules/blue.py": "R3: collate (N,k) 矩阵快路; R9-deed: 自建 .arrow/index.npy 作者缓存豁免注记",
    "python/trajdl/datasets/modules/deepmove.py": "R3: collate (N,k) 矩阵快路",
    "python/trajdl/datasets/modules/gmvsae.py": "R3: collate (N,k) 矩阵快路",
    "python/trajdl/datasets/modules/loc_pred.py": "R3: collate (N,k) 矩阵快路",
    "python/trajdl/datasets/modules/stlstm.py": "R3: collate (N,k) 矩阵快路",
    "python/trajdl/datasets/modules/t2vec.py": "R3: collate/pair 采样数值快路",
    "python/trajdl/datasets/modules/tale.py": "R3: collate/配对表列式快路（flat+offsets 消费面）",
    "python/trajdl/datasets/modules/trajmamba.py": "R3: collate (N,k) 矩阵快路（R5 copy=True 已删除; R7 访问器化已完成）",
    "python/trajdl/datasets/modules/trajsimi.py": "NUM: simi-dict 开放 npz 容器读写数值支持（P5 open-format 契约修订 2026-12：np.savez / np.load(allow_pickle=False) 持久化面）",
    "python/trajdl/datasets/modules/transfertraj.py": "R3/R4: collate 矩阵 + 历史窗口物化快路",
    "python/trajdl/datasets/modules/trjsr.py": "R3/R4: collate 矩阵 + patch 窗口物化快路",
    "python/trajdl/datasets/modules/tuler.py": "R3: collate (N,k) 矩阵快路",
    "python/trajdl/datasets/modules/unitraj_convert.py": "R9: 作者 pickle 单元摄取 → schema-pinned polars 列（C12 棘轮 C2-R9 行同源）",
    "python/trajdl/datasets/modules/unitraj_legacy.py": "R9: 作者复刻管线（polars-free-runtime 改造后为纯 numpy 复刻，Kahan 核逐位锁等价）",
    "python/trajdl/datasets/modules/w2v.py": "R3: 负采样/批构造数值快路",
    "python/trajdl/datasets/open_source/conf_unite.py": "ING: 开源数据集资产下载/校验数值支持（conf.py 按数据集族拆分后 numpy 仅存于 embedding npy 转换段; 2026-12 拆分随行）",
    "python/trajdl/datasets/open_source/conf_worldtrace.py": "PENDING-LEDGER #8 快缓存引擎: 轨迹表 list 形态装配的成块 numpy 热路径（坐标展平/偏移生成/逐成员行数计数），2026-12 契约修订随行",
    "python/trajdl/datasets/open_source/h5_frame.py": "R11 上游: h5 定帧读取合规面（numpy 为 h5 固有交换格式）",
    "python/trajdl/datasets/open_source/tale_reproduction.py": "R9: 作者格式摄取",
    "python/trajdl/datasets/open_source/transfertraj_assets.py": "ING: 资产摄取数值支持",
    "python/trajdl/datasets/sampler/bucket.py": "NUM: 采样器层内数值支持（不跨越 typed 边界）",
    "python/trajdl/datasets/sampler/t2vec.py": "NUM: 采样器层内数值支持（不跨越 typed 边界）",
    "python/trajdl/tokenizers/abstract.py": "NUM: tokenizer 层内数值支持（encode_locseq_batch flat 扫描面）",
    "python/trajdl/tokenizers/t2vec.py": "NUM: tokenizer 层内数值支持（词表/KDTree 数值）",
    "python/trajdl/tokenizers/trajcl.py": "NUM: tokenizer 层内数值支持（node2vec 权重数值）",
    "scripts/benchmark/blue/build_porto_from_kaggle.py": "R9-deed 同源: Kaggle→traj.parquet 作者格式摄取端（登记在 benchmark 面上的缓期准入）",
    "scripts/benchmark/blue/scripts/convert_to_arrow.py": "ING: benchmark 摄取/预处理段",
    "scripts/benchmark/blue/scripts/similarity_eval.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/common/scripts/evaluate.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/common/scripts/samples.py": "ING: benchmark 摄取/样本构造段",
    "scripts/benchmark/common/scripts/t2vec_samples.py": "ING: benchmark 摄取/样本构造段",
    "scripts/benchmark/common/scripts/trajcl_samples.py": "ING: benchmark 摄取/样本构造段",
    "scripts/benchmark/ctle/scripts/eval.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/deepmove/scripts/samples.py": "ING: benchmark 摄取/样本构造段",
    "scripts/benchmark/gmvsae/scripts/evaluate.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/gmvsae/scripts/pretrain.py": "RUN: 训练入口脚本资产装载数值支持",
    "scripts/benchmark/gmvsae/scripts/samples.py": "ING: benchmark 摄取/样本构造段",
    "scripts/benchmark/t2vec/scripts/evaluate.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/t2vec/scripts/samples.py": "ING: benchmark 摄取/样本构造段（具名 FEATURE_COL_* 访问）",
    "scripts/benchmark/t2vec/scripts/split_traj.py": "ING: benchmark 摄取/预处理段",
    "scripts/benchmark/tale/scripts/eval.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/trajcl/scripts/evaluate.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/trajcl/scripts/generate_embeddings.py": "EVAL: 嵌入导出/评测侧数值面（C10 注）",
    "scripts/benchmark/trajcl/scripts/generate_test_data.py": "ING: benchmark 摄取/预处理段",
    "scripts/benchmark/trajcl/scripts/train_node2vec.py": "RUN: 训练入口脚本数值支持",
    "scripts/benchmark/trajmamba/scripts/convert_to_arrow.py": "R11 已迁移: h5→typed 中段 numpy、末端 from_numpy/ListArray 直构（C12 棘轮 R11 行同源）",
    "scripts/benchmark/trajmamba/scripts/eval.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/trajmamba/scripts/preprocessing.py": "ING: benchmark 摄取/预处理段（trips 作者协议预处理）",
    "scripts/benchmark/trajmamba/scripts/search_meta.py": "ING: benchmark 摄取段（search meta 作者协议再生，numpy 采样/堆叠）",
    "scripts/benchmark/trjsr/scripts/evaluate.py": "EVAL: 评测侧数值面（C10 注）",
    "scripts/benchmark/trjsr/scripts/generate_embeddings.py": "EVAL: 嵌入导出/评测侧数值面（C10 注）",
    "scripts/benchmark/trjsr/scripts/generate_eval_data.py": "EVAL: 评测数据导出数值支持",
    "scripts/benchmark/unitraj/scripts/gen_dataset_parity_fixtures.py": "ING: parity fixture 生成摄取段",
}

#: Named boundary arms outside the numpy detector (written down here).
NAMED_ARMS = (
    (
        "python/trajdl/evaluation/downstream.py",
        "class EmbeddingBatch",
        "R3 写面: EmbeddingBatch 键分派/_take 列取（evaluation/ 不在扫描面上, 于此登记）",
    ),
    (
        "python/trajdl/datasets/modules/abstract.py",
        "str-tokenizer lazy arm",
        "具名臂: setup 期 str→tokenizer 路径一次性解析",
    ),
    (
        "python/trajdl/datasets/modules/t2vec.py",
        "str-tokenizer lazy arm",
        "具名臂: 构造期 str→tokenizer 路径一次性解析",
    ),
    (
        "python/trajdl/datasets/modules/trajsimi.py",
        "str-tokenizer lazy arm",
        "具名臂: 构造期 str→tokenizer 路径一次性解析",
    ),
)


def scan_numpy_face(root: Path) -> set:
    """Face files that import numpy (the detector behind the closed set)."""
    hits = set()
    for zone in SCAN_ZONES:
        for path in sorted(root.glob(zone + "/**/*.py")):
            if _NUMPY_IMPORT.search(path.read_text(encoding="utf-8")):
                hits.add(str(path.relative_to(root)))
    return hits


def test_fastpath_registry_is_exact():
    """New numpy face file without a registry row is red; a stale row is red."""
    live = scan_numpy_face(REPO)
    registered = set(FASTPATH_REGISTRY)
    grown = sorted(live - registered)
    if grown:
        raise AssertionError(
            "numpy-importing face files outside the C2 closed registry — one "
            "more file doing ndarray arithmetic is exactly what C2 tooth ② "
            "flags; the registry only grows with a contract revision:\n"
            + "\n".join(grown)
        )
    stale = sorted(registered - live)
    if stale:
        raise AssertionError(
            "C2 registry rows whose file no longer imports numpy (or vanished) "
            "— shrink the registry in the same commit:\n" + "\n".join(stale)
        )


def test_named_arms_are_present():
    """The written-down boundary arms keep their marker comments."""
    for rel, marker, note in NAMED_ARMS:
        path = REPO / rel
        assert path.is_file(), rel
        text = path.read_text(encoding="utf-8")
        assert marker in text, f"named arm marker lost in {rel}: {marker} ({note})"


def test_registry_is_not_vacuous():
    assert len(FASTPATH_REGISTRY) >= 50, "registry shrank past sanity"
    assert scan_numpy_face(REPO), "scan face produced no hits — face broken"


# ---------------------------------------------------------------------------
# Reverse teeth (house pattern): planted violations are caught by the same
# scan + diff logic guarding the real repo.
# ---------------------------------------------------------------------------


def _plant(root: Path) -> None:
    face = root / "python/trajdl/datasets"
    face.mkdir(parents=True, exist_ok=True)
    (face / "hot_new.py").write_text("import numpy as np\n\nx = np.zeros(2)\n")
    other = root / "python/trajdl/algorithms"
    other.mkdir(parents=True, exist_ok=True)
    (other / "offface.py").write_text("import numpy as np\n")


def test_teeth_planted_violations(tmp_path):
    _plant(tmp_path)
    live = scan_numpy_face(tmp_path)
    assert "python/trajdl/datasets/hot_new.py" in live, "planted face file missed"
    assert (
        "python/trajdl/algorithms/offface.py" not in live
    ), "detector leaked outside the contract zones"
    grown = live - set(FASTPATH_REGISTRY)
    assert "python/trajdl/datasets/hot_new.py" in grown, "planted growth not flagged"


# ---------------------------------------------------------------------------
# C2 tooth ② (COL* positional protocol): the bare ``COL`` + underscore prefix
# was the positional column protocol of the pre-contract layout code.  Named
# column access is what the contract admits (``FEATURE_COL_*`` schema names are
# named access and compliant), so a bare-prefixed identifier anywhere on the
# shipped or benchmark faces means the positional protocol came back.
#
# Split-pattern immunity (test_public_language.py precedent): the token below
# is assembled by concatenation and every mention splits at the match
# boundary, so this guard file contains no matchable literal and can never
# enter its own face.
# ---------------------------------------------------------------------------

_BARE_COL = re.compile(r"(?<![A-Za-z0-9_])" + "COL" + "_")
_COL_FACE_DIRS = ("python", "scripts", "py_tests")


def scan_bare_col_face(root: Path) -> list:
    """``rel:lineno`` for every bare-COL-prefixed occurrence on the face."""
    hits = []
    for zone in _COL_FACE_DIRS:
        base = root / zone
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            ):
                if _BARE_COL.search(line):
                    hits.append(f"{path.relative_to(root)}:{lineno}")
    return hits


def test_bare_col_prefixed_protocol_is_zero_tree_wide():
    """C2: the bare-COL positional protocol is retired; zero hits stay zero.

    The single violator (a bare ``COL``_I column map) was renamed to the
    named ``FEATURE_COL_GROUPS``; the exemption list is empty — the only
    admitted revision path is a contract amendment.
    """
    hits = scan_bare_col_face(REPO)
    assert not hits, "bare COL-prefixed identifiers resurrected:\n" + "\n".join(hits)


def test_teeth_planted_bare_col_goes_red(tmp_path):
    face = tmp_path / "python/trajdl/datasets"
    face.mkdir(parents=True)
    (face / "layout_new.py").write_text("COL" + "_I = {0: 1}\n")
    (tmp_path / "py_tests").mkdir()
    (tmp_path / "py_tests" / "t_col.py").write_text("from x import COL" + "_POS\n")
    hits = scan_bare_col_face(tmp_path)
    assert len(hits) == 2, f"planted bare-COL hits missed: {hits}"
    (face / "layout_new.py").write_text("FEATURE_COL_GROUPS = {0: 1}\n")
    hits = scan_bare_col_face(tmp_path)
    assert len(hits) == 1, f"FEATURE_COL_* named access falsely flagged: {hits}"
