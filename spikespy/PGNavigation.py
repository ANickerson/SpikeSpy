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

    def _apply_nav_mode_to_plots(self):
        """Apply the current self.nav_mode to all PlotItem ViewBoxes managed by this view."""
        mode = getattr(self, "nav_mode", "")
        for p in self.get_nav_plots():
            if hasattr(p, "vb") and p.vb is not None:
                vb = p.vb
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
