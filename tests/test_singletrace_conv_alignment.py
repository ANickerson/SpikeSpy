"""Tests for aligned template cross-correlation and lollipop markers in SingleTracePGView."""

from __future__ import annotations

import numpy as np
import quantities as pq
import neo

from spikespy.dsp.templates import correlate_template_aligned, extract_conv_peaks
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.ViewerState import ViewerState
from spikespy.viewer_worker import ViewerWorker, ViewerTask, TaskType, TaskPriority


def _make_asymmetric_spike(pre: int, post: int) -> np.ndarray:
    """Create a realistic asymmetric biphasic spike whose positive peak is at index ``pre``."""
    length = pre + post
    t = np.arange(length, dtype=np.float32) - float(pre)
    # Sharp positive peak at t=0, slower negative afterhyperpolarization at t>0
    pos = np.exp(-0.5 * (t / 3.0) ** 2)
    ahp = -0.45 * np.exp(-0.5 * ((t - 18.0) / 10.0) ** 2)
    return (pos + ahp).astype(np.float32)


def test_correlate_template_aligned_asymmetric_even_and_odd():
    """Peak of aligned cross-correlation lands on the exact spike maximum for asymmetric templates."""
    for pre, post in [(100, 200), (100, 201), (150, 150), (200, 100)]:
        tpl = _make_asymmetric_spike(pre, post)
        assert int(np.argmax(tpl)) == pre

        n = 2000
        sweep = np.zeros(n, dtype=np.float32)
        true_peak = 735
        sweep[true_peak - pre : true_peak + post] = tpl

        corr = correlate_template_aligned(sweep, tpl, anchor_idx=pre)
        assert corr.shape == (n,)
        assert int(np.argmax(corr)) == true_peak


def test_worker_compute_convolution_aligns_to_signal_maxima_and_returns_scores():
    """ViewerWorker._compute_convolution aligns peaks to true maxima and returns scores."""
    sr = 10_000.0
    pre = int(0.010 * sr)   # 100 samples
    post = int(0.020 * sr)  # 200 samples
    tpl = _make_asymmetric_spike(pre, post)

    n = 3000
    sweep = np.zeros(n, dtype=np.float32)
    strong_peak = 900
    weak_peak = 1900
    sweep[strong_peak - pre : strong_peak + post] += 2.0 * tpl
    sweep[weak_peak - pre : weak_peak + post] += 0.8 * tpl

    worker = ViewerWorker(None)
    result = worker._compute_convolution(
        {
            "templates": {"ch0": tpl},
            "conv_sweeps": {"ch0": sweep},
            "sampling_rate": sr,
        }
    )
    assert result is not None
    peaks = result["peaks"]
    scores = result["scores"]
    assert len(peaks) == len(scores)
    assert strong_peak in peaks
    assert weak_peak in peaks

    strong_idx = int(np.where(peaks == strong_peak)[0][0])
    weak_idx = int(np.where(peaks == weak_peak)[0][0])
    assert scores[strong_idx] > scores[weak_idx] > 0


def test_worker_template_update_respects_pre_offset_s():
    """_process_template_update anchors the template at pre_samples when pre_offset_s > 0."""
    sr = 10_000.0
    pre = int(0.010 * sr)
    post = int(0.020 * sr)
    pre_offset_s = 0.050  # 500 samples
    erp_pre = int(round(pre_offset_s * sr))

    tpl_true = _make_asymmetric_spike(pre, post)
    n_sweeps = 3
    n_samples = 2000
    erp = np.zeros((n_sweeps, n_samples), dtype=np.float32)
    spike_lat_s = 0.060  # 60 ms post-stim -> sample 500 + 600 = 1100
    spike_sample = erp_pre + int(round(spike_lat_s * sr))
    for i in range(n_sweeps):
        erp[i, spike_sample - pre : spike_sample + post] = tpl_true

    ev_times = np.array([1.0, 2.0, 3.0]) * pq.s
    event_signal = neo.Event(times=ev_times)
    spike_times = (np.array([1.0, 2.0, 3.0]) + spike_lat_s) * pq.s

    class _DummyUnit:
        event = neo.Event(times=spike_times)

        def get_latencies(self, ev):
            return (self.event.times - ev.times).rescale(pq.s)

    worker = ViewerWorker(None)
    task = ViewerTask(
        task_id=1,
        viewer_id="test",
        task_type=TaskType.TEMPLATE_UPDATE,
        priority=TaskPriority.NORMAL,
        payload={
            "spike_group": _DummyUnit(),
            "event_signal": event_signal,
            "sampling_rate": sr,
            "pre_offset_s": pre_offset_s,
            "channels": ["ch0"],
            "channel_erps": {"ch0": erp},
        },
    )
    templates = worker._process_template_update(task)
    assert "ch0" in templates
    extracted = templates["ch0"]
    assert extracted.size == pre + post
    assert int(np.argmax(extracted)) == pre


def test_singletrace_lollipop_markers_scale_with_scores(qtbot):
    """SingleTracePGView renders score-scaled lollipop stems and heads on top_plot."""
    sr = 10_000.0
    n_samples = 2000
    t = np.arange(n_samples) / sr
    data = np.zeros((2, n_samples), dtype=np.float32)
    state = ViewerState()
    state.analog_signal = neo.AnalogSignal(
        data[0][:, None], units="uV", sampling_rate=sr * pq.Hz, name="ch0"
    )
    state.event_signal = neo.Event(times=np.array([0.0, 1.0]) * pq.s)
    state.erp_signal = data * pq.uV
    state.channel_erps = {"ch0": state.erp_signal}
    state.pre_offset_s = 0.020  # 200 samples

    view = SingleTracePGView(state=state)
    qtbot.addWidget(view)

    peaks = np.array([500, 1200], dtype=np.int64)
    scores = np.array([10.0, 5.0], dtype=np.float32)
    view._apply_conv_peaks(peaks, scores)

    assert view.conv_curve.isVisible()
    assert view.conv_heads is not None
    assert view.conv_heads.isVisible()

    xs, ys = view.conv_curve.getData()
    expected_times = (peaks - 200) / sr
    np.testing.assert_allclose(xs, np.repeat(expected_times, 2))
    # Stem starts at 0 and rises to score-scaled height; strongest reaches 0.90
    np.testing.assert_allclose(ys[0::2], [0.0, 0.0])
    np.testing.assert_allclose(ys[1::2], [0.90, 0.525], atol=1e-6)

    head_x, head_y = view.conv_heads.getData()
    np.testing.assert_allclose(head_x, expected_times)
    np.testing.assert_allclose(head_y, [0.90, 0.525], atol=1e-6)

    # Empty peaks hides both stems and heads
    view._apply_conv_peaks(np.array([], dtype=np.int64))
    assert not view.conv_curve.isVisible()
    assert not view.conv_heads.isVisible()
