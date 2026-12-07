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

"""SimilarityRetrievalEvaluator 单元测试。"""

import numpy as np
import pytest
import torch
from trajdl.evaluation import (
    DistanceMetric,
    SimilarityRetrievalEvaluator,
    compute_gt_indices_from_labels,
)


class TestDistanceMetric:
    """DistanceMetric 枚举测试。"""

    def test_values(self):
        assert DistanceMetric.L1.value == "l1"
        assert DistanceMetric.L2.value == "l2"


class TestComputeGtIndicesFromLabels:
    """compute_gt_indices_from_labels 辅助函数测试。"""

    def test_basic_matching(self):
        query_labels = np.array(["a", "b", "c"])
        db_labels = np.array(["c", "a", "b", "d"])
        gt_indices = compute_gt_indices_from_labels(query_labels, db_labels)
        # a→1, b→2, c→0
        np.testing.assert_array_equal(gt_indices, [1, 2, 0])

    def test_integer_labels(self):
        query_labels = np.array([10, 20, 30])
        db_labels = np.array([30, 20, 10])
        gt_indices = compute_gt_indices_from_labels(query_labels, db_labels)
        # 10→2, 20→1, 30→0
        np.testing.assert_array_equal(gt_indices, [2, 1, 0])

    def test_missing_label_raises(self):
        query_labels = np.array(["a", "x"])
        db_labels = np.array(["a", "b", "c"])
        with pytest.raises(ValueError, match="not found in db_labels"):
            compute_gt_indices_from_labels(query_labels, db_labels)

    def test_single_element(self):
        query_labels = np.array(["only"])
        db_labels = np.array(["only"])
        gt_indices = compute_gt_indices_from_labels(query_labels, db_labels)
        np.testing.assert_array_equal(gt_indices, [0])


class TestSimilarityRetrievalEvaluator:
    """SimilarityRetrievalEvaluator 核心逻辑测试。"""

    def test_perfect_retrieval_l1_zero_indexed(self):
        """GT embedding 和 query embedding 完全一致时，rank=0。"""
        num_query = 5
        dim = 8
        rng = np.random.default_rng(42)

        query_emb = rng.standard_normal((num_query, dim)).astype(np.float32)
        # db 前 num_query 个就是 query 的 GT（完全一致）
        db_emb = np.concatenate(
            [query_emb, rng.standard_normal((20, dim)).astype(np.float32)],
            axis=0,
        )
        gt_indices = np.arange(num_query)

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)

        assert len(results) == 1
        result = results[0]
        assert result.mean_rank == 0.0
        assert result.db_size == 25
        assert result.num_query == 5
        assert result.ranks is not None
        np.testing.assert_array_equal(result.ranks, [0, 0, 0, 0, 0])

    def test_perfect_retrieval_l2_one_indexed(self):
        """zero_indexed=False 时，完美检索 rank=1。"""
        num_query = 3
        dim = 4
        rng = np.random.default_rng(123)

        query_emb = rng.standard_normal((num_query, dim)).astype(np.float32)
        db_emb = np.concatenate(
            [query_emb, rng.standard_normal((10, dim)).astype(np.float32)],
            axis=0,
        )
        gt_indices = np.arange(num_query)

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L2,
            zero_indexed=False,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)

        result = results[0]
        assert result.mean_rank == 1.0
        np.testing.assert_array_equal(result.ranks, [1, 1, 1])

    def test_rank_ordering(self):
        """手动构造已知 rank 的场景。"""
        # 1D embedding 方便手动计算
        # query[0] = [0.0], GT = db[2] = [0.5]
        # db = [[-10], [1.0], [0.5], [100]]
        # L1 距离: |0 - (-10)| = 10, |0 - 1| = 1, |0 - 0.5| = 0.5, |0 - 100| = 100
        # GT dist = 0.5, strictly less: count(dist < 0.5) = 0 → rank=0
        query_emb = np.array([[0.0]], dtype=np.float32)
        db_emb = np.array([[-10.0], [1.0], [0.5], [100.0]], dtype=np.float32)
        gt_indices = np.array([2])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].ranks[0] == 0

    def test_rank_not_best(self):
        """GT 不是最近邻时，rank > 0。"""
        # query[0] = [5.0], GT = db[0] = [0.0]
        # db = [[0.0], [4.9], [5.1]]
        # L1 距离: |5-0|=5, |5-4.9|=0.1, |5-5.1|=0.1
        # GT dist = 5.0, strictly less: count(dist < 5) = 2 → rank=2
        query_emb = np.array([[5.0]], dtype=np.float32)
        db_emb = np.array([[0.0], [4.9], [5.1]], dtype=np.float32)
        gt_indices = np.array([0])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].ranks[0] == 2

    def test_db_sizes_slicing(self):
        """测试 db_sizes 切片功能。"""
        rng = np.random.default_rng(7)
        query_emb = rng.standard_normal((10, 4)).astype(np.float32)
        db_emb = np.concatenate(
            [query_emb, rng.standard_normal((90, 4)).astype(np.float32)],
            axis=0,
        )
        gt_indices = np.arange(10)

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(
            query_emb, db_emb, gt_indices, db_sizes=[10, 50, 100]
        )

        assert len(results) == 3
        assert results[0].db_size == 10
        assert results[1].db_size == 50
        assert results[2].db_size == 100
        # 所有结果都应该是 rank=0（因为 GT 就是自身）
        for result in results:
            assert result.mean_rank == 0.0
            assert result.num_query == 10

    def test_db_size_gt_overflow(self):
        """GT index 超出 db_size 时，对应 query 被自动跳过。"""
        query_emb = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        db_emb = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        # query[0]→db[0], query[1]→db[2]
        gt_indices = np.array([0, 2])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        # db_size=2: 只有 db[0], db[1]，所以 query[1] 的 GT=db[2] 越界
        results = evaluator.evaluate(query_emb, db_emb, gt_indices, db_sizes=[2])

        assert results[0].num_query == 1  # 只有 query[0] 有效
        assert results[0].mean_rank == 0.0
        assert results[0].db_size == 2

    def test_all_gt_overflow_returns_nan(self):
        """所有 GT 都越界时，mean_rank 为 NaN。"""
        query_emb = np.array([[1.0, 2.0]], dtype=np.float32)
        db_emb = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        gt_indices = np.array([5])  # 越界

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices, db_sizes=[2])

        assert results[0].num_query == 0
        assert np.isnan(results[0].mean_rank)

    def test_return_ranks_false(self):
        """return_ranks=False 时 ranks 字段为 None。"""
        query_emb = np.array([[0.0]], dtype=np.float32)
        db_emb = np.array([[0.0], [1.0]], dtype=np.float32)
        gt_indices = np.array([0])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices, return_ranks=False)
        assert results[0].ranks is None
        assert results[0].mean_rank == 0.0

    def test_torch_tensor_input(self):
        """支持直接传入 torch.Tensor。"""
        query_emb = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
        db_emb = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=torch.float32)
        gt_indices = np.array([0])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].mean_rank == 0.0

    def test_l2_distance(self):
        """验证 L2 距离计算的正确性。"""
        # query = [3, 4], db = [[0,0], [3,4], [6,8]]
        # L2 dists: sqrt(9+16)=5, 0, sqrt(9+16)=5
        # GT = db[1], dist = 0, rank = count(dist < 0) = 0
        query_emb = np.array([[3.0, 4.0]], dtype=np.float32)
        db_emb = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]], dtype=np.float32)
        gt_indices = np.array([1])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L2,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].mean_rank == 0.0

    def test_db_size_clamp_warning(self, caplog):
        """db_size 超过实际 DB 大小时，自动 clamp 并 warning。"""
        query_emb = np.array([[1.0]], dtype=np.float32)
        db_emb = np.array([[1.0], [2.0]], dtype=np.float32)
        gt_indices = np.array([0])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )

        import logging

        with caplog.at_level(logging.WARNING):
            results = evaluator.evaluate(query_emb, db_emb, gt_indices, db_sizes=[999])

        assert results[0].db_size == 2
        assert "clamping" in caplog.text.lower() or "exceeds" in caplog.text.lower()

    def test_multiple_queries_mean_rank(self):
        """多 query 的 mean_rank 计算。"""
        # query[0]=[0], query[1]=[10]
        # db = [[0], [1], [9], [10], [20]]
        # query[0] GT=db[0], dist=0, rank=0
        # query[1] GT=db[3], dist=0, rank=0
        query_emb = np.array([[0.0], [10.0]], dtype=np.float32)
        db_emb = np.array([[0.0], [1.0], [9.0], [10.0], [20.0]], dtype=np.float32)
        gt_indices = np.array([0, 3])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].mean_rank == 0.0

    def test_mean_rank_nonzero(self):
        """验证非零 mean_rank。"""
        # query[0]=[5], query[1]=[5]
        # db = [[0], [4], [6], [10]]
        # query[0] GT=db[0], L1 dist to db: 5, 1, 1, 5
        #   GT dist = 5, rank = count(<5) = 2
        # query[1] GT=db[3], L1 dist to db: 5, 1, 1, 5
        #   GT dist = 5, rank = count(<5) = 2
        # mean_rank = (2+2)/2 = 2.0
        query_emb = np.array([[5.0], [5.0]], dtype=np.float32)
        db_emb = np.array([[0.0], [4.0], [6.0], [10.0]], dtype=np.float32)
        gt_indices = np.array([0, 3])

        evaluator = SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=True,
            device="cpu",
        )
        results = evaluator.evaluate(query_emb, db_emb, gt_indices)
        assert results[0].mean_rank == 2.0
        np.testing.assert_array_equal(results[0].ranks, [2, 2])


class TestComputeRanksTieMode:
    """Contract tests for the tie_mode tiers of _compute_ranks.

    In the main fixture every row of the distance matrix and every GT
    distance is hand-computable (1-D small-integer grid; torch.cdist is
    bitwise identical to the numpy float32 difference, so no rounding
    direction is relied upon). The rows cover:

    - row0 q=5  gt=db[3] -> dists [5,5,4,3,3] gt=3: GT inside the
      last-rank tie block
    - row1 q=0  gt=db[0] -> dists [0,0,1,2,2] gt=0: GT inside the
      first-rank tie block
    - row2 q=0  gt=db[2] -> dists [0,0,1,2,2] gt=1: GT untied (the row
      has ties elsewhere, irrelevant to the GT distance)
    - row3 q=0  gt=db[1] -> dists [0,0,1,2,2] gt=0: GT at the last
      slot of the first-rank tied pair
    - row4 q=0  gt=db[4] -> dists [0,0,1,2,2] gt=2: GT at the last slot
      of the last-rank tied pair

    Extra fixtures: an all-ties matrix (every db at equal distance from
    its query row) and a single-db matrix (rank floor).
    """

    QUERY = np.array([[5.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
    DB = np.array([[0.0], [0.0], [1.0], [2.0], [2.0]], dtype=np.float32)
    GT = np.array([3, 0, 2, 1, 4])
    GT_DISTS = torch.tensor([3.0, 0.0, 1.0, 0.0, 2.0])
    # hand-computed: strictly_less = count(d < gt)
    STRICTLY_LESS_0 = torch.tensor([0, 0, 2, 0, 3])
    STRICTLY_LESS_1 = STRICTLY_LESS_0 + 1
    # hand-computed: last_among_ties (0-indexed) = count(d < gt) + count(d == gt) - 1
    LAST_TIES_0 = torch.tensor([1, 1, 2, 1, 4])
    # hand-computed: last_among_ties (1-indexed) = count(d < gt) + count(d == gt)
    LAST_TIES_1 = torch.tensor([2, 2, 3, 2, 5])

    # All-ties fixture: q=0 sits at distance 1 from all four db entries
    # with GT=db[2]; q=3 sits at distance 2 from all four with GT=db[3]
    # (all-ties again, GT in the last slot).
    ALL_TIES_QUERY = np.array([[0.0], [3.0]], dtype=np.float32)
    ALL_TIES_DB = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    ALL_TIES_GT = np.array([2, 3])
    ALL_TIES_GT_DISTS = torch.tensor([1.0, 2.0])
    ALL_TIES_STRICTLY_0 = torch.tensor([0, 0])
    ALL_TIES_LAST_0 = torch.tensor([3, 3])
    ALL_TIES_LAST_1 = torch.tensor([4, 4])

    @staticmethod
    def _evaluator(zero_indexed: bool = True) -> SimilarityRetrievalEvaluator:
        return SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=zero_indexed,
            device="cpu",
        )

    @staticmethod
    def _dist(query: np.ndarray, db: np.ndarray) -> torch.Tensor:
        return torch.cdist(torch.from_numpy(query), torch.from_numpy(db), p=1)

    # -- (1) default invariance: default path bitwise equals explicit
    #        strictly_less --

    @pytest.mark.parametrize("zero_indexed", [True, False])
    def test_default_matches_explicit_strictly_less(self, zero_indexed):
        """Default call and explicit tie_mode='strictly_less' agree bitwise."""
        evaluator = self._evaluator(zero_indexed)

        # main tie fixture plus a deduplicated sibling variant
        dist = self._dist(self.QUERY, self.DB)
        assert np.array_equal(
            evaluator._compute_ranks(dist, self.GT_DISTS).numpy(),
            evaluator._compute_ranks(
                dist, self.GT_DISTS, tie_mode="strictly_less"
            ).numpy(),
        )
        db_unique = np.array([[0.0], [1.0], [3.0], [7.0]], dtype=np.float32)
        dist_unique = self._dist(self.QUERY[:4], db_unique)
        gt_unique = torch.tensor([3.0, 0.0, 1.0, 2.0])
        assert np.array_equal(
            evaluator._compute_ranks(dist_unique, gt_unique).numpy(),
            evaluator._compute_ranks(
                dist_unique, gt_unique, tie_mode="strictly_less"
            ).numpy(),
        )

        # single db: rank floor is always 0 (or 1 when one-indexed)
        dist_single = self._dist(self.QUERY[:1], self.DB[:1])
        assert np.array_equal(
            evaluator._compute_ranks(dist_single, torch.tensor([0.0])).numpy(),
            evaluator._compute_ranks(
                dist_single, torch.tensor([0.0]), tie_mode="strictly_less"
            ).numpy(),
        )

        # randomized dense samples as a backstop
        rng = np.random.default_rng(2026)
        for _ in range(3):
            q = rng.standard_normal((16, 6)).astype(np.float32)
            b = rng.standard_normal((40, 6)).astype(np.float32)
            g = rng.integers(0, 40, size=16)
            d = self._dist(q, b)
            gt_d = d[torch.arange(16), torch.from_numpy(g)]
            assert np.array_equal(
                evaluator._compute_ranks(d, gt_d).numpy(),
                evaluator._compute_ranks(d, gt_d, tie_mode="strictly_less").numpy(),
            )

    @pytest.mark.parametrize(
        ("zero_indexed", "expected"),
        [(True, STRICTLY_LESS_0), (False, STRICTLY_LESS_1)],
    )
    def test_strictly_less_hand_pinned_values(self, zero_indexed, expected):
        """strictly_less (default tier) is pinned to hand values on the fixture."""
        evaluator = self._evaluator(zero_indexed)
        ranks = evaluator._compute_ranks(self._dist(self.QUERY, self.DB), self.GT_DISTS)
        assert torch.equal(ranks.cpu(), expected)

    # -- (2) last_among_ties boundaries: all ties / first- and last-rank
    #        ties / no ties --

    @pytest.mark.parametrize(
        ("zero_indexed", "expected"),
        [(True, LAST_TIES_0), (False, LAST_TIES_1)],
    )
    def test_last_among_ties_hand_pinned_values(self, zero_indexed, expected):
        """last_among_ties is pinned to hand values across first/last/no-tie rows."""
        evaluator = self._evaluator(zero_indexed)
        ranks = evaluator._compute_ranks(
            self._dist(self.QUERY, self.DB),
            self.GT_DISTS,
            tie_mode="last_among_ties",
        )
        assert torch.equal(ranks.cpu(), expected)

    @pytest.mark.parametrize(
        ("zero_indexed", "expected"),
        [(True, ALL_TIES_LAST_0), (False, ALL_TIES_LAST_1)],
    )
    def test_last_among_ties_all_ties(self, zero_indexed, expected):
        """All-ties fixture: GT takes the last slot M-1 (M when 1-indexed)."""
        evaluator = self._evaluator(zero_indexed)
        dist = self._dist(self.ALL_TIES_QUERY, self.ALL_TIES_DB)
        strict = evaluator._compute_ranks(dist, self.ALL_TIES_GT_DISTS)
        expected_strict = self.ALL_TIES_STRICTLY_0 + (0 if zero_indexed else 1)
        assert torch.equal(strict.cpu(), expected_strict)
        ranks = evaluator._compute_ranks(
            dist,
            self.ALL_TIES_GT_DISTS,
            tie_mode="last_among_ties",
        )
        assert torch.equal(ranks.cpu(), expected)

    def test_last_among_ties_gt_last_of_tied_pair_at_first_rank(self):
        """Single-row edge: dist=[1,1], GT=db[1] -> strictly=0 but last=1."""
        evaluator = self._evaluator()
        query = np.array([[0.0]], dtype=np.float32)
        db = np.array([[1.0], [1.0]], dtype=np.float32)
        dist = self._dist(query, db)
        gt_dist = torch.tensor([1.0])
        assert evaluator._compute_ranks(dist, gt_dist).item() == 0
        assert (
            evaluator._compute_ranks(dist, gt_dist, tie_mode="last_among_ties").item()
            == 1
        )

    def test_tie_modes_coincide_without_gt_ties(self):
        """When the GT distance is unique (row2), both tiers agree exactly."""
        evaluator = self._evaluator()
        dist = self._dist(self.QUERY, self.DB)
        row2 = dist[[2]]
        gt2 = self.GT_DISTS[[2]]
        assert torch.equal(
            evaluator._compute_ranks(row2, gt2),
            evaluator._compute_ranks(row2, gt2, tie_mode="last_among_ties"),
        )

    # -- (3) invalid tie_mode must raise ValueError --

    @pytest.mark.parametrize(
        "bad_mode",
        ["le", "first_among_ties", "STRICTLY_LESS", "", None],
    )
    def test_invalid_tie_mode_raises_value_error(self, bad_mode):
        evaluator = self._evaluator()
        dist = self._dist(self.QUERY, self.DB)
        with pytest.raises(ValueError, match="tie_mode"):
            evaluator._compute_ranks(dist, self.GT_DISTS, tie_mode=bad_mode)

    # -- extra: evaluate() default path is unaffected by the new tier --

    def test_evaluate_level_bitwise_invariance(self):
        """evaluate() default path bitwise matches an explicit strictly_less run."""
        evaluator = self._evaluator()
        result = evaluator.evaluate(self.QUERY, self.DB, self.GT)[0]
        explicit = evaluator._compute_ranks(
            self._dist(self.QUERY, self.DB), self.GT_DISTS, tie_mode="strictly_less"
        )
        np.testing.assert_array_equal(result.ranks, explicit.cpu().numpy())
        np.testing.assert_array_equal(result.ranks, self.STRICTLY_LESS_0.numpy())
        assert result.mean_rank == 1.0


class TestEvaluateTieModePassthrough:
    """Contract tests for the tie_mode passthrough of the public evaluate().

    Main fixture is a 1-D small-integer grid with deliberate distance ties
    (torch.cdist L1 is bitwise identical to the numpy float32 difference,
    so no rounding direction is relied upon). Rows:

    - row0 q=5 gt=db[3] -> dists [5,5,4,3,3] gt=3: GT in the last-rank
      tie block (modes differ)
    - row1 q=0 gt=db[0] -> dists [0,0,1,2,2] gt=0: GT in the first-rank
      tie block (modes differ)
    - row2 q=0 gt=db[2] -> dists [0,0,1,2,2] gt=1: GT distance is unique
      (modes coincide)
    - row3 q=0 gt=db[1] -> dists [0,0,1,2,2] gt=0: GT on the twin slot
      of row1's tied pair (modes differ)
    """

    QUERY = np.array([[5.0], [0.0], [0.0], [0.0]], dtype=np.float32)
    DB = np.array([[0.0], [0.0], [1.0], [2.0], [2.0]], dtype=np.float32)
    GT = np.array([3, 0, 2, 1])
    # hand-computed: strictly_less (0-idx) = count(d < gt)
    STRICTLY_0 = np.array([0, 0, 2, 0])
    # hand-computed: strictly_less (1-idx) = count(d < gt) + 1
    STRICTLY_1 = np.array([1, 1, 3, 1])
    # hand-computed: last_among_ties (0-idx) = count(d < gt) + count(d == gt) - 1
    LAST_TIES_0 = np.array([1, 1, 2, 1])
    # hand-computed: last_among_ties (1-idx) = count(d < gt) + count(d == gt)
    LAST_TIES_1 = np.array([2, 2, 3, 2])
    # db_sizes=[3,5] slice: with db[:3]=[[0],[0],[1]] the rows with
    # gt<3 are rows 1..3 (gt 0,2,1), dists [0,0,1] each:
    # strictly = [0,2,0], last_among_ties = [1,2,1] (0-idx)
    SLICE_STRICTLY_0 = np.array([0, 2, 0])
    SLICE_LAST_TIES_0 = np.array([1, 2, 1])

    @staticmethod
    def _evaluator(zero_indexed: bool = True) -> SimilarityRetrievalEvaluator:
        return SimilarityRetrievalEvaluator(
            distance_metric=DistanceMetric.L1,
            zero_indexed=zero_indexed,
            device="cpu",
        )

    @staticmethod
    def _assert_bitwise_identical(left, right):
        """Two RetrievalResult lists must agree field-by-field bitwise."""
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert a.db_size == b.db_size
            assert a.num_query == b.num_query
            assert a.mean_rank == b.mean_rank
            if a.ranks is None or b.ranks is None:
                assert a.ranks is b.ranks or (a.ranks is None and b.ranks is None)
            else:
                assert np.array_equal(a.ranks, b.ranks)

    # -- (a) default invariance: omitted kwarg == explicit default, bitwise --

    @pytest.mark.parametrize("zero_indexed", [True, False])
    @pytest.mark.parametrize("db_sizes", [None, [3, 5]])
    def test_default_invariance_omitted_vs_explicit(self, zero_indexed, db_sizes):
        """evaluate() without the kwarg is bitwise identical to the explicit
        tie_mode='strictly_less' call (the default locks current behaviour).
        """
        evaluator = self._evaluator(zero_indexed)

        # main tie fixture
        self._assert_bitwise_identical(
            evaluator.evaluate(self.QUERY, self.DB, self.GT, db_sizes=db_sizes),
            evaluator.evaluate(
                self.QUERY,
                self.DB,
                self.GT,
                db_sizes=db_sizes,
                tie_mode="strictly_less",
            ),
        )

        # tie-free sibling variant
        db_unique = np.array([[0.0], [1.0], [3.0], [7.0]], dtype=np.float32)
        gt_unique = np.array([0, 0, 2, 1])
        self._assert_bitwise_identical(
            evaluator.evaluate(self.QUERY[:4], db_unique, gt_unique),
            evaluator.evaluate(
                self.QUERY[:4], db_unique, gt_unique, tie_mode="strictly_less"
            ),
        )

        # randomized dense backstop
        rng = np.random.default_rng(2026)
        for _ in range(3):
            q = rng.standard_normal((16, 6)).astype(np.float32)
            b = rng.standard_normal((40, 6)).astype(np.float32)
            g = rng.integers(0, 40, size=16)
            self._assert_bitwise_identical(
                evaluator.evaluate(q, b, g),
                evaluator.evaluate(q, b, g, tie_mode="strictly_less"),
            )

    @pytest.mark.parametrize(
        ("zero_indexed", "expected"),
        [(True, STRICTLY_0), (False, STRICTLY_1)],
    )
    def test_default_golden_values_unchanged(self, zero_indexed, expected):
        """Default-path ranks/mean_rank stay pinned to the pre-passthrough values."""
        evaluator = self._evaluator(zero_indexed)
        result = evaluator.evaluate(self.QUERY, self.DB, self.GT)[0]
        np.testing.assert_array_equal(result.ranks, expected)
        assert result.mean_rank == float(expected.mean())

    # -- (b) last_among_ties reachable through the public entry --

    @pytest.mark.parametrize(
        ("zero_indexed", "expected"),
        [(True, LAST_TIES_0), (False, LAST_TIES_1)],
    )
    def test_last_among_ties_hand_pinned_via_public_entry(self, zero_indexed, expected):
        """last_among_ties selected at evaluate() produces the hand values."""
        evaluator = self._evaluator(zero_indexed)
        result = evaluator.evaluate(
            self.QUERY, self.DB, self.GT, tie_mode="last_among_ties"
        )[0]
        np.testing.assert_array_equal(result.ranks, expected)
        assert result.mean_rank == float(expected.mean())

    def test_modes_differ_only_on_gt_tie_rows(self):
        """The two tiers differ exactly on the tie-containing GT rows (0,1,3)
        and coincide bitwise on the unique-GT row (2).
        """
        evaluator = self._evaluator()
        strict = evaluator.evaluate(self.QUERY, self.DB, self.GT)[0]
        last = evaluator.evaluate(
            self.QUERY, self.DB, self.GT, tie_mode="last_among_ties"
        )[0]
        assert not np.array_equal(strict.ranks, last.ranks)
        np.testing.assert_array_equal(strict.ranks, self.STRICTLY_0)
        np.testing.assert_array_equal(last.ranks, self.LAST_TIES_0)
        # unique-GT row: same rank under both tiers
        assert strict.ranks[2] == last.ranks[2] == self.STRICTLY_0[2]
        # tie rows: last_among_ties is strictly greater
        for row in (0, 1, 3):
            assert last.ranks[row] == strict.ranks[row] + 1

    def test_last_among_ties_through_db_size_slice(self):
        """Passthrough holds inside the per-db_size loop (db_sizes=[3,5])."""
        evaluator = self._evaluator()
        strict = evaluator.evaluate(self.QUERY, self.DB, self.GT, db_sizes=[3, 5])
        last = evaluator.evaluate(
            self.QUERY, self.DB, self.GT, db_sizes=[3, 5], tie_mode="last_among_ties"
        )
        assert [r.num_query for r in strict] == [3, 4]
        np.testing.assert_array_equal(strict[0].ranks, self.SLICE_STRICTLY_0)
        np.testing.assert_array_equal(strict[1].ranks, self.STRICTLY_0)
        np.testing.assert_array_equal(last[0].ranks, self.SLICE_LAST_TIES_0)
        np.testing.assert_array_equal(last[1].ranks, self.LAST_TIES_0)

    # -- (c) invalid tie_mode rejected at the public entry --

    @pytest.mark.parametrize(
        "bad_mode",
        ["le", "first_among_ties", "pessimistic_le", "STRICTLY_LESS", "", None],
    )
    def test_invalid_tie_mode_raises_value_error(self, bad_mode):
        evaluator = self._evaluator()
        with pytest.raises(ValueError, match="tie_mode"):
            evaluator.evaluate(self.QUERY, self.DB, self.GT, tie_mode=bad_mode)

    def test_invalid_tie_mode_fails_fast_before_any_work(self):
        """Validation precedes the db_size loop: even a run that would skip
        every query (all GT out of range) still raises, never returns NaN.
        """
        evaluator = self._evaluator()
        with pytest.raises(ValueError, match="tie_mode"):
            evaluator.evaluate(
                self.QUERY, self.DB, self.GT, db_sizes=[0], tie_mode="strictly_lower"
            )
