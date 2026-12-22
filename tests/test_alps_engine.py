"""ALPS / DTW 加速后的等价性测试。

向量化路径必须与纯 Python 回退、以及原先逐对计算的参考实现给出同样的特征与路径。
"""
import math
import random

import pytest

import alps_lite


def _frame(t: int):
    lm = [[0.5, 0.5, 0.0] for _ in range(33)]
    lm[11] = [0.5, 0.30, 0.0]
    lm[13] = [0.5 + 0.02 * t, 0.45, 0.0]
    lm[15] = [0.5 + 0.05 * t, 0.60, 0.0]
    lm[12] = [0.5, 0.30, 0.05]
    lm[14] = [0.55, 0.45, 0.02]
    lm[16] = [0.50 + 0.03 * t, 0.62, 0.0]
    lm[23] = [0.45, 0.55, 0.0]
    lm[25] = [0.45 + 0.01 * t, 0.75, 0.0]
    lm[27] = [0.45 + 0.02 * t, 0.95, 0.0]
    return lm


def _direct_matrix(vecs):
    """原先 compute_alps_matrix 的逐对参考写法（只用于测试）。"""
    return [[round(sum(vecs[i][k] * vecs[j][k] for k in range(3)), 6) for j in range(len(vecs))]
            for i in range(len(vecs))]


def _direct_vectors(landmarks, edges):
    out = []
    for a, b in edges:
        v = tuple(landmarks[b][k] - landmarks[a][k] for k in range(3))
        n = math.sqrt(sum(x * x for x in v))
        out.append((0.0, 0.0, 0.0) if n == 0 else tuple(x / n for x in v))
    return out


def test_compute_alps_feature_matches_direct_reference():
    rng = random.Random(11)
    for trial in range(200):
        lm = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(33)]
        if trial % 3 == 0:
            lm[15] = lm[13]          # 零长度边 → 零向量，检查对角退化行为
            lm[27] = lm[25]
        feat = alps_lite.compute_alps_feature(lm)
        expected_feature = []
        for name in ("full", "left", "right"):
            expected = _direct_matrix(_direct_vectors(lm, alps_lite._EDGES[name]))
            assert feat[name] == expected, (trial, name)
            for row in expected:
                expected_feature.extend(row)
        assert feat["feature"] == expected_feature


def test_vectorized_and_pure_python_dtw_agree(monkeypatch):
    if alps_lite._np is None:
        pytest.skip("当前环境没有 numpy，仅验证纯 Python 路径")
    ref = alps_lite.sequence_features([_frame(i) for i in range(24)])
    pat = alps_lite.sequence_features([_frame(i * 1.3) for i in range(19)])

    fast = alps_lite.evaluate_segment(ref, pat, penalty=0.2, top_percent=0.3)
    fast_path, fast_costs, fast_dtw_sim = alps_lite.dtw_align(ref, pat, penalty=0.2)
    with monkeypatch.context() as m:
        m.setattr(alps_lite, "_np", None)
        slow = alps_lite.evaluate_segment(ref, pat, penalty=0.2, top_percent=0.3)
        slow_path, slow_costs, slow_dtw_sim = alps_lite.dtw_align(ref, pat, penalty=0.2)

    assert fast["path"] == slow["path"] == fast_path == slow_path
    assert fast["similarity"] == slow["similarity"] == fast_dtw_sim == slow_dtw_sim
    assert fast["top_similarity"] == pytest.approx(slow["top_similarity"], abs=1e-4)
    worst = max(abs(fast_costs[i][j] - slow_costs[i][j])
                for i in range(len(fast_costs)) for j in range(len(fast_costs[0])))
    assert worst < 1e-9


def test_zero_vectors_are_finite_in_both_paths(monkeypatch):
    zero = [[0.0] * 6 for _ in range(3)]
    for use_numpy in (True, False):
        if use_numpy and alps_lite._np is None:
            continue
        with monkeypatch.context() as m:
            if not use_numpy:
                m.setattr(alps_lite, "_np", None)
            path, _, sim = alps_lite.dtw_align(zero, zero)
            assert path[0] == (0, 0) and path[-1] == (2, 2)
            assert sim == 0.0
            assert alps_lite.similarity(zero, zero, 0.3) == 0.0
