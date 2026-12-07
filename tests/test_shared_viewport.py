import numpy as np
import pytest
import quantities as pq

from spikespy.ChannelGroupContainer import ChannelGroupContainerView
from spikespy.MultiTraceFixedPGView import MultiTraceFixedPGView
from spikespy.MultiTracePGView import MultiTracePGView
from spikespy.SharedChannelPanel import SharedChannelPanel
from spikespy.SingleTracePGView import SingleTracePGView
from spikespy.UnitPGView import UnitPGView
from spikespy.shared_viewport import (
    compute_stim_window,
    default_viewport_sync,
    get_sampling_rate_hz,
    resolve_unit_viewport_ranges,
)


def test_compute_stim_window_modes():
    assert compute_stim_window(
        focal_stimno=10, n_stims=4, window_mode="centered", total_stims=30
    ) == (6, 14)
    assert compute_stim_window(
        focal_stimno=10, n_stims=4, window_mode="trailing", total_stims=30
    ) == (6, 10)
    assert compute_stim_window(
        focal_stimno=10, n_stims=4, window_mode="leading", total_stims=30
    ) == (10, 14)
    assert compute_stim_window(
        focal_stimno=10, n_stims=4, window_mode="all", total_stims=30
    ) == (0, 29)
    assert compute_stim_window(
        focal_stimno=10, n_stims=0, window_mode="centered", total_stims=30
    ) == (0, 29)
    # Clamping at edges
    assert compute_stim_window(
        focal_stimno=1, n_stims=5, window_mode="centered", total_stims=10
    ) == (0, 6)
    assert compute_stim_window(
        focal_stimno=8, n_stims=5, window_mode="leading", total_stims=10
    ) == (8, 9)


def test_resolve_unit_viewport_ranges_window_directions(synthetic_state):
    """Verify unit-referenced X (ms), Y (amp), and stim range across configurable window modes."""
    sr = get_sampling_rate_hz(synthetic_state)
    sg = synthetic_state.spike_groups[0]
    n_sweeps = len(synthetic_state.event_signal)

    # Place deterministic spikes on sweeps 0..n_sweeps-1 with increasing latency
    # sweep i -> sample 100 + i * 10
    sg._idx_arr = [(100 + i * 10, 0) for i in range(n_sweeps)]

    # Centered ±2 around stim 5 -> sweeps 3..7 -> samples 130..170
    spec_centered = default_viewport_sync()
    spec_centered.update(
        {
            "unit_ref_locked": True,
            "unit_ref": 0,
            "unit_window_mode": "centered",
            "unit_n_stims": 2,
            "unit_x_pad_ms": 2.0,
            "unit_y_pad_frac": 0.1,
        }
    )
    res_c = resolve_unit_viewport_ranges(synthetic_state, spec_centered, focal_stimno=5)
    assert res_c["stim_range"] == (3.0, 7.0)
    assert res_c["n_stims_pre"] == 2
    assert res_c["n_stims_post"] == 2
    expected_lo_ms = (130.0 / sr) * 1000.0 - 2.0
    expected_hi_ms = (170.0 / sr) * 1000.0 + 2.0
    assert np.isclose(res_c["x_range_ms"][0], expected_lo_ms, atol=1e-3)
    assert np.isclose(res_c["x_range_ms"][1], expected_hi_ms, atol=1e-3)
    assert res_c["y_range"] is not None
    assert res_c["y_range"][0] < res_c["y_range"][1]

    # Trailing 3 ending at stim 5 -> sweeps 2..5 -> samples 120..150
    spec_trailing = dict(spec_centered, unit_window_mode="trailing", unit_n_stims=3)
    res_t = resolve_unit_viewport_ranges(synthetic_state, spec_trailing, focal_stimno=5)
    assert res_t["stim_range"] == (2.0, 5.0)
    assert res_t["n_stims_pre"] == 3
    assert res_t["n_stims_post"] == 0
    assert np.isclose(res_t["x_range_ms"][0], (120.0 / sr) * 1000.0 - 2.0, atol=1e-3)
    assert np.isclose(res_t["x_range_ms"][1], (150.0 / sr) * 1000.0 + 2.0, atol=1e-3)

    # Leading 2 starting at stim 5 -> sweeps 5..7 -> samples 150..170
    spec_leading = dict(spec_centered, unit_window_mode="leading", unit_n_stims=2)
    res_l = resolve_unit_viewport_ranges(synthetic_state, spec_leading, focal_stimno=5)
    assert res_l["stim_range"] == (5.0, 7.0)
    assert res_l["n_stims_pre"] == 0
    assert res_l["n_stims_post"] == 2
    assert np.isclose(res_l["x_range_ms"][0], (150.0 / sr) * 1000.0 - 2.0, atol=1e-3)
    assert np.isclose(res_l["x_range_ms"][1], (170.0 / sr) * 1000.0 + 2.0, atol=1e-3)


def test_container_shared_viewport_sync_across_views(qtbot, synthetic_state):
    """
    Manual pan/zoom on X (canonical ms), Y (amplitude), and Stims should sync across
    MultiTracePGView, SingleTracePGView, MultiTraceFixedPGView, and UnitPGView
    hosted in a ChannelGroupContainerView.
    """
    container = ChannelGroupContainerView(state=synthetic_state)
    qtbot.addWidget(container)
    container.show()

    mt = container.add_view_by_key("MultiTracePG")
    st = container.add_view_by_key("SingleTracePG")
    mtf = container.add_view_by_key("MultiTraceFixedPG")
    uv = container.add_view_by_key("UnitPG")
    assert isinstance(mt, MultiTracePGView)
    assert isinstance(st, SingleTracePGView)
    assert isinstance(mtf, MultiTraceFixedPGView)
    assert isinstance(uv, UnitPGView)

    container.view_state.setStimNo(5, user_set=False)
    container.view_state.update_viewport_sync(sync_x=True, sync_y=True, sync_stims=True)

    # 1. Manual X zoom in SingleTracePGView (in seconds: 0.010..0.030 s => 10..30 ms)
    st.main_plot.setXRange(0.010, 0.030, padding=0)
    st.main_plot.vb.sigRangeChangedManually.emit([True, False])

    mt_x_ms = mt._viewport_get_x_range_ms()
    mtf_x_ms = mtf._viewport_get_x_range_ms()
    assert np.allclose(mt_x_ms, (10.0, 30.0), atol=0.5)
    assert np.allclose(mtf_x_ms, (10.0, 30.0), atol=0.5)

    # 2. Manual Y (amplitude) zoom in SingleTracePGView syncs to UnitPGView
    st.main_plot.setYRange(-2.5, 3.5, padding=0)
    st.main_plot.vb.sigRangeChangedManually.emit([False, True])
    uv_y = uv._viewport_get_y_range_amp()
    assert np.allclose(uv_y, (-2.5, 3.5), atol=0.05)

    # 3. Manual Stims (Y axis) zoom in MultiTracePGView syncs to MultiTraceFixedPGView pre/post
    mt.main_plot.setYRange(2.0, 9.0, padding=0)
    mt.main_plot.vb.sigRangeChangedManually.emit([False, True])
    assert mtf.settings["n_lines_pre"] == 3  # focal 5 - 2
    assert mtf.settings["n_lines_post"] == 4  # 9 - focal 5

    # 4. Persistence via get_settings / set_settings
    saved = container.get_settings()
    assert saved["viewport_sync"]["sync_x"] is True
    assert saved["viewport_sync"]["sync_y"] is True
    assert saved["viewport_sync"]["sync_stims"] is True

    container2 = ChannelGroupContainerView(state=synthetic_state)
    qtbot.addWidget(container2)
    container2.set_settings({"viewport_sync": saved["viewport_sync"]})
    vp2 = container2.view_state.get_viewport_sync()
    assert vp2["sync_x"] is True
    assert vp2["sync_y"] is True
    assert vp2["sync_stims"] is True


def test_unit_locked_viewport_enforces_lock_and_easy_unlock(qtbot, synthetic_state):
    """
    When locked to a unit:
    - All views snap to the unit's X/Y/Stim bounds over N stims from the focal point.
    - Changing stimno updates the bounds automatically.
    - Manual pan/zoom snaps back (stays locked).
    - Clicking the 1-click unlock button immediately unlocks manual pan/zoom.
    """
    sr = get_sampling_rate_hz(synthetic_state)
    sg = synthetic_state.spike_groups[0]
    n_sweeps = len(synthetic_state.event_signal)
    sg._idx_arr = [(100 + i * 10, 0) for i in range(n_sweeps)]

    container = ChannelGroupContainerView(state=synthetic_state)
    qtbot.addWidget(container)
    container.show()

    mt = container.add_view_by_key("MultiTracePG")
    st = container.add_view_by_key("SingleTracePG")

    container.view_state.setStimNo(5, user_set=False)
    container.view_state.update_viewport_sync(
        sync_x=True,
        sync_y=True,
        sync_stims=True,
        unit_ref_locked=True,
        unit_ref=0,
        unit_window_mode="centered",
        unit_n_stims=2,
        unit_x_pad_ms=2.0,
    )

    assert container.btn_unit_lock.isChecked()
    expected_x5 = ((130.0 / sr) * 1000.0 - 2.0, (170.0 / sr) * 1000.0 + 2.0)
    assert np.allclose(st._viewport_get_x_range_ms(), expected_x5, atol=0.5)
    assert np.allclose(mt._viewport_get_x_range_ms(), expected_x5, atol=0.5)
    assert np.allclose(mt._viewport_get_stim_range(), (3.0, 7.0), atol=0.2)

    # Manual drag/zoom while locked must snap back to the unit bounds
    st.main_plot.setXRange(0.001, 0.002, padding=0)
    st.main_plot.vb.sigRangeChangedManually.emit([True, False])
    assert np.allclose(st._viewport_get_x_range_ms(), expected_x5, atol=0.5)

    # Advancing stimno re-computes the locked unit window automatically
    container.view_state.setStimNo(6, user_set=False)
    expected_x6 = ((140.0 / sr) * 1000.0 - 2.0, (180.0 / sr) * 1000.0 + 2.0)
    assert np.allclose(st._viewport_get_x_range_ms(), expected_x6, atol=0.5)
    assert np.allclose(mt._viewport_get_stim_range(), (4.0, 8.0), atol=0.2)

    # 1-click unlock on container toolbar allows manual pan/zoom to stick and sync
    container.btn_unit_lock.click()
    assert not container.btn_unit_lock.isChecked()
    assert container.view_state.get_viewport_sync()["unit_ref_locked"] is False

    st.main_plot.setXRange(0.005, 0.015, padding=0)
    st.main_plot.vb.sigRangeChangedManually.emit([True, False])
    assert np.allclose(st._viewport_get_x_range_ms(), (5.0, 15.0), atol=0.5)
    assert np.allclose(mt._viewport_get_x_range_ms(), (5.0, 15.0), atol=0.5)


def test_shared_channel_set_viewport_sync(qtbot, synthetic_state):
    """Views bound to the same Shared Channel Set share X/Y/Stims via SharedChannelPanel."""
    panel = SharedChannelPanel(state=synthetic_state)
    qtbot.addWidget(panel)
    panel.show()

    st = SingleTracePGView(state=synthetic_state)
    mt = MultiTracePGView(state=synthetic_state)
    qtbot.addWidget(st)
    qtbot.addWidget(mt)
    st.show()
    mt.show()

    st.channel_bar.bind_to_shared_set("Shared Group A")
    mt.channel_bar.bind_to_shared_set("Shared Group A")

    # Toggle Sync X in SharedChannelPanel's viewport control
    panel.viewport_control.chk_sync_x.setChecked(True)
    assert synthetic_state.get_shared_viewport_sync("Shared Group A")["sync_x"] is True

    st.main_plot.setXRange(0.012, 0.028, padding=0)
    st.main_plot.vb.sigRangeChangedManually.emit([True, False])
    assert np.allclose(mt._viewport_get_x_range_ms(), (12.0, 28.0), atol=0.5)
