from typing import Any, Callable, List, Optional, Tuple
from PySide6.QtCore import Qt, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QToolBar
import pyqtgraph as pg

from .helpers import (
    apply_nav_mode_to_mpl_toolbar,
    connect_mpl_nav_state,
    normalize_nav_mode,
)


class PGNavigationMixin:
    """
    Mixin for PyQtGraph visualizer views providing Matplotlib-like
    navigation modes (Normal/Select, Pan, Zoom to Rectangle) and coordinate range access.
    """

    nav_mode: str = ""  # "", "pan", "zoom"
    _nav_mode_callbacks: Optional[List[Callable[[str], None]]] = None
    _nav_state_conn: Optional[Tuple[Any, Any]] = None
    _action_pan: Optional[QAction] = None
    _action_zoom: Optional[QAction] = None
    _action_reset: Optional[QAction] = None

    def init_navigation(self, toolbar: Optional[QToolBar] = None):
        """Initialize navigation mode and optionally attach navigation actions to a toolbar."""
        self.nav_mode = ""
        self._nav_mode_callbacks = []
        self._nav_state_conn = None
        if toolbar is not None:
            self.add_navigation_actions(toolbar)
        state = getattr(self, "state", None)
        if state is not None and hasattr(state, "onNavModeChanged"):
            self._connect_nav_state(state)
        else:
            self._apply_nav_mode("")

    def _connect_nav_state(self, state: Any):
        """Connect this view to the global ViewerState.onNavModeChanged signal."""
        self._disconnect_nav_state()
        if state is None or not hasattr(state, "onNavModeChanged"):
            self._apply_nav_mode(getattr(self, "nav_mode", ""))
            return

        state.onNavModeChanged.connect(self._on_state_nav_mode_changed)
        self._nav_state_conn = (state.onNavModeChanged, self._on_state_nav_mode_changed)

        self._viewport_state_conns = []
        for sig_name in ("onStimNoChange", "onUnitGroupChange", "onNewSpikeEvents"):
            sig = getattr(state, sig_name, None)
            if sig is not None and hasattr(sig, "connect"):
                try:
                    sig.connect(self._on_viewport_unit_context_changed)
                    self._viewport_state_conns.append((sig, self._on_viewport_unit_context_changed))
                except Exception:
                    pass

        if isinstance(self, QObject) and not getattr(self, "_nav_destroy_hooked", False):
            self._nav_destroy_hooked = True
            try:
                self.destroyed.connect(self._disconnect_nav_state)
            except Exception:
                pass

        if hasattr(state, "get_nav_mode"):
            self._apply_nav_mode(state.get_nav_mode())

    def _disconnect_nav_state(self, *_args):
        conn = getattr(self, "_nav_state_conn", None)
        if conn is not None:
            sig, slot = conn
            try:
                sig.disconnect(slot)
            except Exception:
                pass
            self._nav_state_conn = None
        for sig, slot in list(getattr(self, "_viewport_state_conns", []) or []):
            try:
                sig.disconnect(slot)
            except Exception:
                pass
        self._viewport_state_conns = []

    def _on_state_nav_mode_changed(self, mode: str):
        try:
            self._apply_nav_mode(mode)
        except RuntimeError:
            self._disconnect_nav_state()

    def get_nav_mode(self) -> str:
        """Returns the current navigation mode: '', 'pan', or 'zoom'."""
        return getattr(self, "nav_mode", "")

    def is_nav_active(self) -> bool:
        """True if either Pan or Zoom mode is currently active."""
        return getattr(self, "nav_mode", "") != ""

    def register_nav_mode_callback(self, cb: Callable[[str], None]):
        if self._nav_mode_callbacks is None:
            self._nav_mode_callbacks = []
        if cb not in self._nav_mode_callbacks:
            self._nav_mode_callbacks.append(cb)

    def unregister_nav_mode_callback(self, cb: Callable[[str], None]):
        if self._nav_mode_callbacks and cb in self._nav_mode_callbacks:
            self._nav_mode_callbacks.remove(cb)

    def get_nav_plots(self) -> List[pg.PlotItem]:
        """Returns all PlotItem instances associated with this view."""
        plots = []

        def _add(p):
            if p is not None and p not in plots:
                plots.append(p)

        _add(getattr(self, "main_plot", None))
        _add(getattr(self, "top_plot", None))

        channel_panels = getattr(self, "channel_panels", None)
        if isinstance(channel_panels, list):
            for panel in channel_panels:
                _add(getattr(panel, "plot", None))

        right_plots = getattr(self, "right_plots", None)
        if isinstance(right_plots, dict):
            for p in right_plots.values():
                _add(p)

        summary_panels = getattr(self, "summary_panels", None)
        if isinstance(summary_panels, dict):
            for panel in summary_panels.values():
                _add(getattr(panel, "plot", None))

        aux_plots = getattr(self, "_aux_plot_by_channel", None)
        if isinstance(aux_plots, dict):
            for p in aux_plots.values():
                _add(p)

        _add(getattr(self, "heat_plot", None))
        _add(getattr(self, "bar_plot", None))

        grid_items = getattr(self, "_grid_items", None)
        if isinstance(grid_items, list):
            for item in grid_items:
                if isinstance(item, tuple) and len(item) > 0:
                    _add(item[0])

        grid_plots = getattr(self, "grid_plots", None)
        if isinstance(grid_plots, list):
            for item in grid_plots:
                if isinstance(item, tuple) and len(item) > 0:
                    _add(item[0])
                elif isinstance(item, pg.PlotItem):
                    _add(item)

        glw = getattr(self, "glw", None)
        if glw is not None and hasattr(glw, "ci") and hasattr(glw.ci, "items"):
            for item in list(glw.ci.items.keys()):
                if isinstance(item, pg.PlotItem):
                    _add(item)

        return plots

    def get_primary_nav_plot(self) -> Optional[pg.PlotItem]:
        """Returns the primary PlotItem for range queries and coordinate manipulation."""
        if hasattr(self, "main_plot") and self.main_plot is not None:
            return self.main_plot
        if hasattr(self, "heat_plot") and self.heat_plot is not None:
            return self.heat_plot
        plots = self.get_nav_plots()
        return plots[0] if plots else None

    @staticmethod
    def _enable_always_on_axis_navigation(vb: pg.ViewBox) -> None:
        """
        Allow single-axis wheel zoom and drag pan forwarded from AxisItem
        regardless of the active navigation mode (even when mouseEnabled is False).
        """
        if getattr(vb, "_always_on_axis_nav_installed", False):
            return
        vb._always_on_axis_nav_installed = True

        orig_wheel = vb.wheelEvent
        orig_drag = vb.mouseDragEvent

        def _run_with_axis_enabled(orig_fn, ev, axis=None):
            if axis in (0, 1):
                prev = list(vb.state["mouseEnabled"])
                if not prev[axis]:
                    temp_enabled = [axis == 0, axis == 1]
                    vb.state["mouseEnabled"] = temp_enabled
                    try:
                        return orig_fn(ev, axis=axis)
                    finally:
                        if vb.state["mouseEnabled"] is temp_enabled:
                            vb.state["mouseEnabled"] = prev
            return orig_fn(ev, axis=axis)

        def _wheel_event(ev, axis=None):
            return _run_with_axis_enabled(orig_wheel, ev, axis=axis)

        def _mouse_drag_event(ev, axis=None):
            return _run_with_axis_enabled(orig_drag, ev, axis=axis)

        vb.wheelEvent = _wheel_event
        vb.mouseDragEvent = _mouse_drag_event

    def _apply_nav_mode_to_plots(self):
        """Apply the current self.nav_mode to all PlotItem ViewBoxes managed by this view."""
        mode = getattr(self, "nav_mode", "")
        for p in self.get_nav_plots():
            if hasattr(p, "vb") and p.vb is not None:
                vb = p.vb
                self._enable_always_on_axis_navigation(vb)
                if mode == "pan":
                    vb.setMouseMode(pg.ViewBox.PanMode)
                    vb.setMouseEnabled(x=True, y=True)
                    if hasattr(vb, "rbScaleBox") and vb.rbScaleBox is not None:
                        vb.rbScaleBox.hide()
                    vb.setCursor(Qt.OpenHandCursor)
                elif mode == "zoom":
                    vb.setMouseMode(pg.ViewBox.RectMode)
                    vb.setMouseEnabled(x=True, y=True)
                    vb.setCursor(Qt.CrossCursor)
                else:
                    # Normal/Select mode: reset out of RectMode (PyQtGraph's RectMode
                    # ignores mouseEnabled=False!) and disable pan drag.
                    vb.setMouseMode(pg.ViewBox.PanMode)
                    vb.setMouseEnabled(x=False, y=False)
                    if hasattr(vb, "rbScaleBox") and vb.rbScaleBox is not None:
                        vb.rbScaleBox.hide()
                    vb.setCursor(Qt.ArrowCursor)
        primary = self.get_primary_nav_plot()
        if primary is not None and hasattr(primary, "vb") and primary.vb is not None:
            self._hook_viewport_sync_vb(primary.vb)

    # ------------------------------------------------------------------
    # Shared Viewport Sync (X / Y / Stims + Unit-Referenced Lock)
    # ------------------------------------------------------------------
    def _hook_viewport_sync_vb(self, vb: pg.ViewBox) -> None:
        if getattr(vb, "_viewport_sync_hooked_view", None) is self:
            return
        vb._viewport_sync_hooked_view = self
        try:
            vb.sigRangeChangedManually.connect(self._on_viewport_range_changed_manually)
        except Exception:
            pass

    def _get_active_viewport_sync_context(self) -> Tuple[Optional[str], Optional[str], Optional[dict]]:
        """Return ``(scope, key, spec)`` where scope is ``'container'`` or ``'shared_set'``."""
        state = getattr(self, "state", None)
        if state is None:
            return (None, None, None)

        if hasattr(state, "get_viewport_sync"):
            # ContainerViewerState: respect container's chk_sync_visuals if present
            parent_w = self.parentWidget() if hasattr(self, "parentWidget") else None
            while parent_w is not None:
                if hasattr(parent_w, "chk_sync_visuals"):
                    if not parent_w.chk_sync_visuals.isChecked():
                        return (None, None, None)
                    break
                parent_w = parent_w.parentWidget() if hasattr(parent_w, "parentWidget") else None
            return ("container", None, state.get_viewport_sync())

        cb = getattr(self, "channel_bar", None)
        if cb is not None and hasattr(cb, "get_bound_shared_set"):
            bound_set = cb.get_bound_shared_set()
            if bound_set and hasattr(state, "get_shared_viewport_sync"):
                return ("shared_set", bound_set, state.get_shared_viewport_sync(bound_set))

        return (None, None, None)

    def _viewport_get_x_range_ms(self) -> Optional[Tuple[float, float]]:
        return None

    def _viewport_set_x_range_ms(self, x0_ms: float, x1_ms: float) -> None:
        pass

    def _viewport_get_y_range_amp(self) -> Optional[Tuple[float, float]]:
        return None

    def _viewport_set_y_range_amp(self, y0: float, y1: float) -> None:
        pass

    def _viewport_get_stim_range(self) -> Optional[Tuple[float, float]]:
        return None

    def _viewport_set_stim_range(
        self,
        s0: float,
        s1: float,
        n_pre: Optional[int] = None,
        n_post: Optional[int] = None,
    ) -> None:
        pass

    def _viewport_channels(self) -> Optional[List[str]]:
        cb = getattr(self, "channel_bar", None)
        if cb is not None and hasattr(cb, "get_selected_channels"):
            try:
                chans = cb.get_selected_channels()
                if chans:
                    return list(chans)
            except Exception:
                pass
        return None

    def apply_viewport_sync(self, settings_or_spec: Optional[dict]) -> None:
        """Apply canonical shared viewport bounds (and/or unit-referenced bounds) to this view."""
        if not isinstance(settings_or_spec, dict):
            return
        if getattr(self, "_applying_viewport_sync", False):
            return
        spec = (
            settings_or_spec.get("viewport_sync")
            if "viewport_sync" in settings_or_spec
            else settings_or_spec
        )
        if not isinstance(spec, dict):
            return

        from .shared_viewport import resolve_effective_viewport

        state = getattr(self, "state", None)
        eff = resolve_effective_viewport(
            state,
            spec,
            focal_stimno=int(getattr(state, "stimno", 0) or 0) if state is not None else 0,
            channels=self._viewport_channels(),
        )

        self._applying_viewport_sync = True
        try:
            if eff["apply_x"] and eff["x_range_ms"] is not None:
                x0, x1 = eff["x_range_ms"]
                if x0 < x1:
                    self._viewport_set_x_range_ms(x0, x1)
            if eff["apply_y"] and eff["y_range"] is not None:
                y0, y1 = eff["y_range"]
                if y0 < y1:
                    self._viewport_set_y_range_amp(y0, y1)
            if eff["apply_stims"] and eff["stim_range"] is not None:
                s0, s1 = eff["stim_range"]
                self._viewport_set_stim_range(
                    s0, s1, eff.get("n_stims_pre"), eff.get("n_stims_post")
                )
        finally:
            self._applying_viewport_sync = False

    def _on_viewport_unit_context_changed(self, *_args) -> None:
        try:
            _scope, _key, spec = self._get_active_viewport_sync_context()
            if spec and spec.get("unit_ref_locked"):
                self.apply_viewport_sync(spec)
        except RuntimeError:
            self._disconnect_nav_state()

    def _on_viewport_range_changed_manually(self, mask) -> None:
        if getattr(self, "_applying_viewport_sync", False):
            return
        scope, key, spec = self._get_active_viewport_sync_context()
        if scope is None or not isinstance(spec, dict):
            return

        x_changed = bool(mask[0]) if isinstance(mask, (list, tuple)) and len(mask) >= 1 else True
        y_changed = bool(mask[1]) if isinstance(mask, (list, tuple)) and len(mask) >= 2 else True

        # If locked to a unit, snap locked axes back rather than detaching.
        if spec.get("unit_ref_locked"):
            self.apply_viewport_sync(spec)
            return

        updates: dict = {}
        if spec.get("sync_x") and x_changed:
            xr = self._viewport_get_x_range_ms()
            if xr is not None and xr[0] < xr[1]:
                updates["x_range_ms"] = xr

        if spec.get("sync_y") and y_changed:
            yr = self._viewport_get_y_range_amp()
            if yr is not None and yr[0] < yr[1]:
                updates["y_range"] = yr

        if spec.get("sync_stims") and y_changed:
            sr = self._viewport_get_stim_range()
            if sr is not None and sr[0] <= sr[1]:
                updates["stim_range"] = sr
                focal = int(getattr(self.state, "stimno", 0) or 0)
                updates["n_stims_pre"] = max(0, int(round(focal - sr[0])))
                updates["n_stims_post"] = max(0, int(round(sr[1] - focal)))

        if not updates:
            return

        self._applying_viewport_sync = True
        try:
            if scope == "container" and hasattr(self.state, "update_viewport_sync"):
                self.state.update_viewport_sync(**updates)
            elif scope == "shared_set" and key and hasattr(self.state, "update_shared_viewport_sync"):
                self.state.update_shared_viewport_sync(key, **updates)
        finally:
            self._applying_viewport_sync = False

    def unlock_unit_viewport(self) -> None:
        """Unlock unit-referenced viewport bounds on the active container or shared set."""
        scope, key, spec = self._get_active_viewport_sync_context()
        if scope == "container" and hasattr(self.state, "update_viewport_sync"):
            self.state.update_viewport_sync(unit_ref_locked=False)
        elif scope == "shared_set" and key and hasattr(self.state, "update_shared_viewport_sync"):
            self.state.update_shared_viewport_sync(key, unit_ref_locked=False)

    def _apply_nav_mode(self, mode: str):
        """Apply navigation mode locally to this view without re-broadcasting to ViewerState."""
        self.nav_mode = normalize_nav_mode(mode)
        self._apply_nav_mode_to_plots()

        # Sync toolbar actions if present
        if getattr(self, "_action_pan", None) is not None:
            self._action_pan.blockSignals(True)
            self._action_pan.setChecked(self.nav_mode == "pan")
            self._action_pan.blockSignals(False)

        if getattr(self, "_action_zoom", None) is not None:
            self._action_zoom.blockSignals(True)
            self._action_zoom.setChecked(self.nav_mode == "zoom")
            self._action_zoom.blockSignals(False)

        # Notify callbacks (e.g. ViewSettingsPanel)
        if getattr(self, "_nav_mode_callbacks", None):
            for cb in list(self._nav_mode_callbacks):
                try:
                    cb(self.nav_mode)
                except Exception:
                    pass

    def set_nav_mode(self, mode: str):
        """Sets navigation mode: '' / 'normal' / 'select', 'pan', or 'zoom'."""
        normalized = normalize_nav_mode(mode)
        self._apply_nav_mode(normalized)
        state = getattr(self, "state", None)
        if state is not None and hasattr(state, "set_nav_mode"):
            state.set_nav_mode(normalized)

    def get_view_range(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Returns ((xmin, xmax), (ymin, ymax)) of the primary plot."""
        plot = self.get_primary_nav_plot()
        if plot is not None and hasattr(plot, "viewRange"):
            try:
                (x0, x1), (y0, y1) = plot.viewRange()
                xmin, xmax = float(min(x0, x1)), float(max(x0, x1))
                ymin, ymax = float(min(y0, y1)), float(max(y0, y1))
                return ((xmin, xmax), (ymin, ymax))
            except Exception:
                pass
        return ((0.0, 1.0), (0.0, 1.0))

    def set_view_range(
        self,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
    ):
        """Sets x_range and/or y_range on the primary plot."""
        plot = self.get_primary_nav_plot()
        if plot is not None:
            if x_range is not None:
                x_min, x_max = float(min(x_range)), float(max(x_range))
                if x_min < x_max:
                    plot.setXRange(x_min, x_max, padding=0)
            if y_range is not None:
                y_min, y_max = float(min(y_range)), float(max(y_range))
                if y_min < y_max:
                    plot.setYRange(y_min, y_max, padding=0)

    def reset_view(self):
        """Reset plot view range to default / auto range."""
        plot = self.get_primary_nav_plot()
        if plot is not None and hasattr(plot, "autoRange"):
            plot.enableAutoRange()

    def add_navigation_actions(self, toolbar: QToolBar):
        """Adds checkable Pan, Zoom, and Reset actions to the given toolbar."""
        toolbar.addSeparator()

        self._action_pan = toolbar.addAction("Pan")
        self._action_pan.setCheckable(True)
        self._action_pan.setToolTip(
            "Pan (drag with left mouse, zoom with right mouse / wheel)"
        )
        self._action_pan.toggled.connect(self._on_action_pan_toggled)

        self._action_zoom = toolbar.addAction("Zoom")
        self._action_zoom.setCheckable(True)
        self._action_zoom.setToolTip("Zoom to box (drag rectangle with left mouse)")
        self._action_zoom.toggled.connect(self._on_action_zoom_toggled)

        self._action_reset = toolbar.addAction("Reset")
        self._action_reset.setToolTip("Reset view range to default")
        self._action_reset.triggered.connect(self.reset_view)

    def _on_action_pan_toggled(self, checked: bool):
        if checked:
            self.set_nav_mode("pan")
        else:
            if self.nav_mode == "pan":
                self.set_nav_mode("")

    def _on_action_zoom_toggled(self, checked: bool):
        if checked:
            self.set_nav_mode("zoom")
        else:
            if self.nav_mode == "zoom":
                self.set_nav_mode("")
