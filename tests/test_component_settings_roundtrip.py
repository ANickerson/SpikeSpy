"""Settings serialization round-trip tests for all components in window_options.

Verifies that every registered component implementing get_settings() / set_settings():
1. Can serialize its settings, be destroyed, recreated, and restored via set_settings().
2. Gracefully tolerates empty dicts ({}) and unknown/legacy keys without raising.
"""

from __future__ import annotations

import gc
import os
import sys
from contextlib import contextmanager
from typing import List, Tuple

import neo
import numpy as np
import pytest
import quantities as pq
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.SpikeSpy import MdiView, window_options
from spikespy.ViewerState import ViewerState, tracked_neuron_unit


SETTINGS_WINDOW_KEYS: List[str] = [
    k
    for k, cls in window_options.items()
    if hasattr(cls, "get_settings") and hasattr(cls, "set_settings")
]


@contextmanager
def capture_qt_slot_exceptions():
    errors: List[Tuple[type, BaseException]] = []
    prev_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        errors.append((exc_type, exc_value))
        prev_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook
    try:
        yield errors
    finally:
        sys.excepthook = prev_hook


def _build_state() -> ViewerState:
    state = ViewerState()
    sr = 10000.0 * pq.Hz
    n_sweeps = 5
    n_samples = 500
    stim_times = np.arange(n_sweeps) * 0.05 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg = neo.Segment("SettingsRoundtripSeg")
    seg.events.append(event_sig)
    for ch in range(3):
        wave = np.ones((n_sweeps, n_samples), dtype=np.float32) * (ch + 1)
        seg.analogsignals.append(
            neo.AnalogSignal(wave.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        )
    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    u0 = tracked_neuron_unit(event=evt0, channel="CH0", neighbor_channels=["CH1"])
    state.window_size = 50 * pq.ms
    state.segment = seg
    state.set_data(analog_signal=seg.analogsignals[0], event_signal=event_sig, spike_groups=[u0])
    return state


@pytest.fixture(scope="module")
def settings_mdi(qapp):
    state = _build_state()
    mdi = MdiView(state=state, check_updates=False)
    mdi.show()
    qapp.processEvents()
    yield mdi, state
    mdi.close()
    qapp.processEvents()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()
    gc.collect()


@pytest.mark.parametrize("window_key", SETTINGS_WINDOW_KEYS)
def test_component_settings_roundtrip_and_resilience(qapp, settings_mdi, window_key):
    """Every component with get_settings/set_settings round-trips cleanly and tolerates empty/legacy dicts."""
    mdi, _state = settings_mdi

    with capture_qt_slot_exceptions() as errors:
        w1 = mdi.newWindow(window_key, wrap_in_channel_group=False)
        qapp.processEvents()
        saved = w1.get_settings()
        assert isinstance(saved, dict)

        # Close first instance
        dock1 = next(dw for dw in mdi.dock_manager.dockWidgets() if dw.widget() is w1)
        dock1.closeDockWidget()
        qapp.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()

        # Recreate and restore settings
        w2 = mdi.newWindow(window_key, wrap_in_channel_group=False)
        qapp.processEvents()
        w2.set_settings(saved)
        qapp.processEvents()
        restored = w2.get_settings()
        assert isinstance(restored, dict)

        # Resilience: empty dict and unknown/legacy keys must not crash
        w2.set_settings({})
        w2.set_settings({"__legacy_unknown_key__": 42, "__extra_none__": None})
        qapp.processEvents()

        dock2 = next(dw for dw in mdi.dock_manager.dockWidgets() if dw.widget() is w2)
        dock2.closeDockWidget()
        qapp.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()

    assert not errors, f"Slot exceptions during settings round-trip for {window_key}: {errors}"
