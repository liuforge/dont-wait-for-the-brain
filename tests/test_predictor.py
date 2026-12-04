import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from s15.predictor import LookupBaseline, offline_prefetch  # noqa: E402


def _segment(ep, k, dur, stride=2):
    g = [(0, k, el) for el in range(0, dur, stride)]
    y = np.array([dur - el for _, _, el in g], np.float32)
    return g, y, [ep] * len(g)


def test_perfect_predictor_saves_all_wait():
    g, y, e = _segment(0, 0, 200)
    pred = np.stack([y, y, y], 1)  # 完美预测
    r = offline_prefetch(pred, y, g, np.array(e), latencies=(60,), qcol=0)[60]
    assert r["mean_wait"] <= 2 and r["saved_frac"] > 0.95  # 只差 stride 的采样误差
    assert r["median_early"] <= 2


def test_never_firing_predictor_equals_reactive():
    g, y, e = _segment(0, 0, 200)
    pred = np.full((len(y), 3), 1e9)
    r = offline_prefetch(pred, y, g, np.array(e), latencies=(60,), qcol=0)[60]
    assert r["mean_wait"] == 60 and r["saved_frac"] == 0


def test_lookup_baseline():
    g1, y1, _ = _segment(0, 0, 100)
    g2, y2, _ = _segment(1, 0, 300)
    b = LookupBaseline().fit(g1 + g2, np.concatenate([y1, y2]))
    p = b.predict([(0, 0, 50)])
    assert p.shape == (1, 3) and p[0, 0] <= p[0, 1] <= p[0, 2]


def test_detector_segments_use_request_times_for_delayed_switch_traces():
    from s15.detector import POS_WINDOW, segments
    sw = [(0, 0), (40, 1), (100, 2)]
    # 旧轨迹：起点 = 真值切换，窗口 = e + POS_WINDOW
    assert segments(sw) == [(0, 0, 40, 40 + POS_WINDOW), (1, 40, 100, 100 + POS_WINDOW)]
    # 延迟切换：子任务 1 在第 40 步完成，但第 52 步才换；子任务 2 在第 100 步完成、第 130 步才换
    req = [0, 52, 130]
    assert segments(sw, req) == [(0, 0, 40, 52), (1, 52, 100, 130)]
