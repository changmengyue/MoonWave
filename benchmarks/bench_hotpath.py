"""MoonWave 热路径微基准（可复现，不依赖 MySQL / 摄像头 / pytest）。

用法（在任意目录执行都可以）:
    python benchmarks/bench_hotpath.py
    python benchmarks/bench_hotpath.py --repeat 50 --json

测的是 CPU 时间（time.perf_counter）而不是墙钟 HTTP 延迟；同机前后对比时请保持
Python / numpy / 机器负载一致。ALPS/DTW 的输入是合成的 33 点骨骼序列。
"""
import argparse
import inspect
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import alps_lite  # noqa: E402


def _frame(seed):
    """生成一帧有微小随机抖动、右肘随 seed 弯曲的 33 点骨骼。"""
    rng = random.Random(seed)
    lm = [[0.5, 0.5, 0.0] for _ in range(33)]
    base = {
        11: (.30, .30, 0), 12: (.70, .30, 0), 13: (.30, .50, 0), 14: (.70, .50, 0),
        15: (.30, .70, 0), 16: (.70, .70, 0), 23: (.40, .60, 0), 24: (.60, .60, 0),
        25: (.40, .85, 0), 26: (.60, .85, 0), 27: (.40, 1.00, 0), 28: (.60, 1.00, 0),
        29: (.40, 1.02, 0), 30: (.60, 1.02, 0), 31: (.41, 1.05, 0), 32: (.59, 1.05, 0),
    }
    for i, point in base.items():
        lm[i] = list(point)
    ang = seed / 40.0 * math.pi
    sx, sy = lm[12][0], lm[12][1]
    lm[16] = [sx + 0.30 * math.cos(ang), sy + 0.30 * math.sin(ang) * 0.5, 0.0]
    lm[14] = [sx + 0.15 * math.cos(ang) + 0.1, sy + 0.15 * math.sin(ang) * 0.5, 0.0]
    for row in lm:
        for d in range(3):
            row[d] += rng.uniform(-0.001, 0.001)
    return [tuple(p) for p in lm]


def _measure(fn, repeat):
    fn()  # warm-up
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3)}


def run(repeat=30):
    frames = [_frame(i) for i in range(120)]
    seq_frames = [_frame(i) for i in range(40)]
    ref_seq = alps_lite.sequence_features(seq_frames)
    pat_seq = alps_lite.sequence_features([_frame(i * 2) for i in range(40)])
    rolling = [alps_lite.compute_alps_feature(f)["feature"] for f in frames]

    out = {
        "environment": {"python": sys.version.split()[0],
                        "numpy_acceleration": getattr(alps_lite, "_np", None) is not None,
                        "feature_dim": len(ref_seq[0])},
        "results": {},
    }
    cases = {
        "compute_alps_feature_1_frame": lambda: alps_lite.compute_alps_feature(frames[0]),
        "sequence_features_40_frames": lambda: alps_lite.sequence_features(seq_frames),
        "dtw_align_40x40": lambda: alps_lite.dtw_align(ref_seq, pat_seq),
        "evaluate_segment_40x40": lambda: alps_lite.evaluate_segment(ref_seq, pat_seq, 0.2, 0.3),
    }
    for name, fn in cases.items():
        out["results"][name] = _measure(fn, repeat)

    # 后端辅助函数：只有在导入成功后才会 import fastapi 等主依赖
    try:
        import zitaishibie as zt
        out["results"]["trim_idle_frames_120x294"] = _measure(lambda: zt._trim_idle_frames(rolling), repeat)
        out["results"]["trim_and_downsample_rolling"] = _measure(
            lambda: zt._downsample_seq(zt._trim_idle_frames(rolling)), repeat)

        action = "benchmark_action"
        standard = {"joint_angles": {"elbow_flexion": [30, 150]}, "keypoints": {}}
        error = {"flexion_insufficient": {"angle": "<30", "tip": "屈肘不足"}}
        rec = {"times_per_set": 10, "sets": 3, "rhythm": "慢", "breath": "均匀"}
        zt._eval_std_cache[action] = (
            action, json.dumps(standard, ensure_ascii=False),
            json.dumps(error, ensure_ascii=False), json.dumps(rec, ensure_ascii=False))
        zt._ACTION_STD[action] = {"elbow_flexion": 90.0}
        zt._ACTION_STD_BUILT = True
        session = "benchmark-session"
        supports_sessions = "session_id" in inspect.signature(zt._update_alps).parameters
        if supports_sessions:
            for f in frames:
                zt._update_alps([zt._LMK(*p) for p in f], session)
            _, seq = zt._alps_snapshot(session)
        else:  # 兼容优化前的版本做前后对比
            for f in frames:
                zt._update_alps([zt._LMK(*p) for p in f])
            seq = list(zt.latest_alps_seq)
        zt._REF_STORE[zt._ref_key("bench-user", action)] = zt._downsample_seq(zt._trim_idle_frames(seq))
        angles = {"angle_right_elbow": 88.8}
        eval_supports_session = "session_id" in inspect.signature(zt.evaluate_action_internal).parameters
        if eval_supports_session:
            eval_hot = lambda: zt.evaluate_action_internal(action, angles, "bench-user", None, session)  # noqa: E731
        else:
            eval_hot = lambda: zt.evaluate_action_internal(action, angles, "bench-user", None)  # noqa: E731
        out["results"]["evaluate_action_internal_hot_path"] = _measure(
            eval_hot, repeat)
    except Exception as exc:  # 基准不因缺少可选运行依赖而整体失败
        out["backend_skipped"] = f"{type(exc).__name__}: {exc}"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=30, help="每个用例的计时次数（默认 30）")
    parser.add_argument("--json", action="store_true", help="输出 JSON，便于前后对比")
    args = parser.parse_args()
    out = run(max(3, args.repeat))
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    env = out["environment"]
    print(f"Python {env['python']} | numpy acceleration: {env['numpy_acceleration']} | feature dim: {env['feature_dim']}")
    print(f"{'case':42s} {'median ms':>10s} {'min ms':>10s}")
    for name, stat in out["results"].items():
        print(f"{name:42s} {stat['median_ms']:10.3f} {stat['min_ms']:10.3f}")
    if "backend_skipped" in out:
        print("backend skipped:", out["backend_skipped"])


if __name__ == "__main__":
    main()
