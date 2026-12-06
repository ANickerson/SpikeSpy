"""Component creation, deletion, and post-deletion signal safety tests.

Verifies every component registered in ``spikespy.SpikeSpy.window_options``:
1. Can be created and cleanly deleted via ``MdiView.newWindow`` in both empty and populated states.
2. Does not crash or raise unhandled Qt slot exceptions when ``ViewerState`` emits a storm of
   signals after the component has been closed/deleted (catches dangling lambdas/slots).
3. Survives repeated create -> delete -> recreate cycles.
4. Works cleanly when wrapped in ``ChannelGroupContainerView`` (including adding/removing child views).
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
import shiboken6
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from spikespy.ChannelGroupContainer import ChannelGroupContainerView
from spikespy.SpikeSpy import MdiView, _has_pg, window_options
from spikespy.ViewerState import ViewerState, tracked_neuron_unit
from spikespy.open_ephys_addin.oe_live_view import OpenEphysLiveView


ALL_WINDOW_KEYS: List[str] = list(window_options.keys())

CHANNEL_SPECIFIC_KEYS: List[str] = [
    k
    for k in (
        "MultiTrace",
        "MultiTraceFixedView",
        "UnitView",
        "UnitFootprintView",
        "SingleTraceView",
        "MultiTrace (PyQtGraph)",
        "MultiTraceFixed (PyQtGraph)",
        "SingleTrace (PyQtGraph)",
        "UnitView (PyQtGraph)",
        "UnitFootprint (PyQtGraph)",
    )
    if k in window_options
]


@contextmanager
def capture_qt_slot_exceptions():
    """Intercept uncaught exceptions raised inside PySide6 Qt slots.

    Qt catches Python exceptions in slots and forwards them to ``sys.excepthook``
    without propagating them back to pytest. Capturing them here guarantees that
    dangling-object ``RuntimeError``s fail the test.
    """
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


def _build_populated_state() -> ViewerState:
    state = ViewerState()
    seg = neo.Segment(name="LifecycleSeg")
    sr = 10000.0 * pq.Hz
    n_sweeps = 6
    n_samples = 500
    stim_times = np.arange(n_sweeps) * 0.2 * pq.s
    event_sig = neo.Event(stim_times, name="stim", units=pq.s)
    seg.events.append(event_sig)

    for ch in range(3):
        t = np.linspace(0, 1, n_samples, dtype=np.float32)
        wave = np.tile(np.sin(2 * np.pi * (ch + 1) * t) * (10.0 * (ch + 1)), (n_sweeps, 1))
        sig = neo.AnalogSignal(wave.flatten(), units=pq.uV, sampling_rate=sr, name=f"CH{ch}")
        seg.analogsignals.append(sig)

    u0_times = np.array([float(st.magnitude) + 0.012 for st in stim_times]) * pq.s
    evt0 = neo.Event(u0_times, name="unit_0", units=pq.s)
    evt0.annotations["channel"] = "CH0"
    evt0.annotations["neighbor_channels"] = ["CH1"]
    u0 = tracked_neuron_unit(event=evt0, channel="CH0", neighbor_channels=["CH1"])

    u1_times = np.array([float(st.magnitude) + 0.025 for st in stim_times]) * pq.s
    evt1 = neo.Event(u1_times, name="unit_1", units=pq.s)
    evt1.annotations["channel"] = "CH1"
    evt1.annotations["neighbor_channels"] = ["CH0", "CH2"]
    u1 = tracked_neuron_unit(event=evt1, channel="CH1", neighbor_channels=["CH0", "CH2"])

    state.segment = seg
    state.set_data(
        analog_signal=seg.analogsignals[0],
        event_signal=event_sig,
        spike_groups=[u0, u1],
    )
    return state


def _emit_state_signal_storm(state: ViewerState) -> None:
    """Emit all major ViewerState signals to expose any dangling connections."""
    app = QApplication.instance()
    state.setStimNo(min(2, max(0, len(state.event_signal) - 1)) if state.event_signal is not None else 0)
    if state.segment is not None and len(state.segment.analogsignals) > 1:
        state.set_active_channel(state.segment.analogsignals[1].name)
        state.set_active_channel(state.segment.analogsignals[0].name)
    state.onLoadNewFile.emit()
    state.onUnitChange.emit(0)
    state.onUnitGroupChange.emit()
    state.onActiveUnitChanged.emit(0)
    state.onUnitListChanged.emit()
    state.onUnitParamsChanged.emit(0)
    state.onUnitSpikeChanged.emit(0, 0)
    state.onStimNoChange.emit(1)
    state.onNewSweep.emit(1)
    state.onNewSpikeEvents.emit(0)
    state.onStreamStateChanged.emit(True)
    state.onStreamStateChanged.emit(False)
    state.onEventsUpdated.emit()
    state.onChannelGroupsChanged.emit()
    state.onSharedChannelSetChanged.emit("Shared Group A")
    state.onFollowLiveChanged.emit(False)
    state.onFollowLiveChanged.emit(True)
    state.onCandidatesChanged.emit()
    state.onProtocolMarkersChanged.emit()
    state.onLiveConfigChanged.emit()
    state.onChannelRolesChanged.emit()
    state.onLiveTelemetryChanged.emit({"sweeps_per_sec": 5.0, "dropped_sweeps": 0})
    if app is not None:
        app.processEvents()


def _find_dock_for_widget(mdi: MdiView, widget):
    for dw in mdi.dock_manager.dockWidgets():
        if dw.widget() is widget:
            return dw
    return None


def _flush_deferred_deletes(app: QApplication) -> None:
    app.processEvents()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()


@pytest.fixture(scope="module")
def empty_mdi(qapp):
    state = ViewerState()
    mdi = MdiView(state=state, check_updates=False)
    mdi.show()
    qapp.processEvents()
    yield mdi, state
    mdi.close()
    _flush_deferred_deletes(qapp)


@pytest.fixture(scope="module")
def populated_mdi(qapp):
    state = _build_populated_state()
    mdi = MdiView(state=state, check_updates=False)
    mdi.show()
    qapp.processEvents()
    yield mdi, state
    mdi.close()
    _flush_deferred_deletes(qapp)


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_create_and_delete_empty_state(qapp, empty_mdi, window_key):
    """Every registered component can be created and deleted cleanly with an empty ViewerState."""
    mdi, _state = empty_mdi

    with capture_qt_slot_exceptions() as errors:
        widget = mdi.newWindow(window_key, wrap_in_channel_group=False)
        qapp.processEvents()

        assert widget is not None
        assert isinstance(widget, window_options[window_key])

        # Settings serialization should work even on empty state if implemented
        if hasattr(widget, "get_settings"):
            settings = widget.get_settings()
            assert isinstance(settings, dict)

        dock = _find_dock_for_widget(mdi, widget)
        assert dock is not None

        dock.closeDockWidget()
        _flush_deferred_deletes(qapp)

        if window_key == "OpenEphysLive":
            # Singleton dock stays alive, just hidden/closed
            assert dock.isClosed()
            assert shiboken6.isValid(widget)
            reopened = mdi.newWindow(window_key)
            qapp.processEvents()
            assert reopened is widget
            assert not dock.isClosed()
            dock.closeDockWidget()
            _flush_deferred_deletes(qapp)
        else:
            assert dock not in mdi.dock_manager.dockWidgets()
            assert not shiboken6.isValid(widget)

    assert not errors, f"Slot exceptions during empty create/delete of {window_key}: {errors}"


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_create_delete_and_post_delete_signal_storm(qapp, populated_mdi, window_key):
    """Closing a component must not leave dangling signal connections that crash later."""
    mdi, state = populated_mdi

    with capture_qt_slot_exceptions() as errors:
        widget = mdi.newWindow(window_key, wrap_in_channel_group=False)
        qapp.processEvents()
        assert isinstance(widget, window_options[window_key])

        dock = _find_dock_for_widget(mdi, widget)
        assert dock is not None

        dock.closeDockWidget()
        _flush_deferred_deletes(qapp)

        if window_key != "OpenEphysLive":
            assert dock not in mdi.dock_manager.dockWidgets()
            assert not shiboken6.isValid(widget)

        # Now emit every major state signal to catch any dangling slots/lambdas
        _emit_state_signal_storm(state)
        qapp.processEvents()

    assert not errors, (
        f"Dangling slot exceptions after deleting {window_key}: "
        + "; ".join(f"{t.__name__}: {e}" for t, e in errors)
    )


@pytest.mark.parametrize("window_key", ALL_WINDOW_KEYS)
def test_component_repeated_create_delete_cycles(qapp, populated_mdi, window_key):
    """Repeatedly creating and deleting a component must not leak or corrupt state."""
    mdi, state = populated_mdi

    with capture_qt_slot_exceptions() as errors:
        first_instance = None
        for _cycle in range(3):
            w = mdi.newWindow(window_key, wrap_in_channel_group=False)
            qapp.processEvents()
            assert isinstance(w, window_options[window_key])
            if window_key == "OpenEphysLive":
                if first_instance is None:
                    first_instance = w
                else:
                    assert w is first_instance

            dock = _find_dock_for_widget(mdi, w)
            assert dock is not None
            dock.closeDockWidget()
            _flush_deferred_deletes(qapp)

            if window_key != "OpenEphysLive":
                assert not shiboken6.isValid(w)

        _emit_state_signal_storm(state)

    assert not errors, f"Slot exceptions during repeated cycles of {window_key}: {errors}"


@pytest.mark.parametrize("window_key", CHANNEL_SPECIFIC_KEYS)
def test_channel_group_container_wrap_add_remove_delete(qapp, populated_mdi, window_key):
    """Channel-specific views wrapped in ChannelGroupContainer create, remove children, and delete cleanly."""
    mdi, state = populated_mdi

    with capture_qt_slot_exceptions() as errors:
        container = mdi.newWindow(window_key, target_unit=0, wrap_in_channel_group=True)
        qapp.processEvents()
        assert isinstance(container, ChannelGroupContainerView)
        children = container.get_child_views()
        assert len(children) == 1
        assert isinstance(children[0], window_options[window_key])

        # Add a second child view of the same type, then remove the first child
        second = window_options[window_key](parent=container, state=state)
        container.add_view(second, title=f"{window_key} 2")
        qapp.processEvents()
        assert len(container.get_child_views()) == 2

        container.remove_view(children[0])
        qapp.processEvents()
        assert len(container.get_child_views()) == 1

        # Close the entire container dock
        dock = _find_dock_for_widget(mdi, container)
        assert dock is not None
        dock.closeDockWidget()
        _flush_deferred_deletes(qapp)

        assert dock not in mdi.dock_manager.dockWidgets()
        assert not shiboken6.isValid(container)

        # Signal storm after container deletion must not crash
        _emit_state_signal_storm(state)

    assert not errors, f"Slot exceptions for wrapped {window_key}: {errors}"
