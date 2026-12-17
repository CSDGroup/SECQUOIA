"""Global hotkeys and Qt event filtering for MainWindow.

3D update (Module 8): Ctrl+Shift+Up / Ctrl+Shift+Down (Meta on macOS) are
application-wide shortcuts, and PageUp / PageDown are bound on the viewer
canvases only (so text boxes, tables and the help keep their own paging); all
move the viewers one plane up / down (_step_plane) and do nothing on 2D data. Undo and redo also show the plane of the edit.

3D update (Module 16): every key now comes from the shortcut table of
shortcuts.py (the user's saved keys, or the defaults, which are the keys used
before). install_global_hotkeys() connects each action id to today's callback
and installs its keys with their Ctrl/Meta twins; apply_shortcuts() removes
every installed key and installs the current keys again (OK in the shortcuts
dialog), refreshes the menu and tooltip texts and closes the cached F1 help.
The time keys (viewer keymaps, viewer-window fallbacks and the time-jump
filter), the plane keys of the viewers, the brush-size keys and the action run
by a blocked napari key on a canvas (key 3: the lasso) follow the table, and
setup_key_bindings_curation() is safe to call again. A time key that types a
character (for example '.') still types in a text box, spin box or key box.
"""

import contextlib
import logging
import os

from qtpy.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QSize,
    Qt,
)
from qtpy.QtGui import QKeyEvent, QKeySequence, QMouseEvent, QWheelEvent
from qtpy.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QKeySequenceEdit,
    QLineEdit,
    QPlainTextEdit,
    QShortcut,
    QSpinBox,
    QTextEdit,
    QToolTip,
)

from SECQUOIA.config import CURATIONSTATUS
from SECQUOIA.core.segmentation.close_mask_view import assigned_mask_tooltip
from SECQUOIA.core.segmentation.mask_selection import (
    ensure_current_df_subset,
    show_all_masks,
    show_current_mask,
)
from SECQUOIA.core.tracking import on_division_clicked
from SECQUOIA.gui.cell_inspector.integration import open_cell_inspector
from SECQUOIA.gui.curation_tree import apply_curation_status
from SECQUOIA.gui.dialogs.lineage_style_dialog import (
    open_lineage_style_dialog,
)
from SECQUOIA.gui.dialogs.plot_params_dialog import open_plot_params_dialog
from SECQUOIA.gui.ground_truth_review import accept_current_point
from SECQUOIA.gui.lineage_tree.lineage_selection import (
    _clear_track_selection,
    _select_all_tracks,
)
from SECQUOIA.gui.lineage_tree.lineage_tree import lineage_tree
from SECQUOIA.gui.lineage_tree.lineage_zoom import reset_lineage_zoom
from SECQUOIA.gui.loading.channel_mask_manager_dialog import (
    open_channel_mask_manager,
)
from SECQUOIA.gui.loading.load_data import load_data_window
from SECQUOIA.gui.loading.loading_dialogs import (
    open_load_previous_project_gui,
)
from SECQUOIA.gui.main_window.shortcuts import (
    WINDOW,
    active_actions,
    get_action,
    load_user_keys,
    napari_key,
    normalize_key,
    refresh_key_texts,
    with_twins,
)
from SECQUOIA.gui.outlier import (
    open_outlier_detection_window,
    show_current_outlier_parameters,
)
from SECQUOIA.gui.outlier.close_mask_review import review_current_point
from SECQUOIA.gui.outlier.navigation import (
    change_outlier,
    change_to_next_outlier,
)
from SECQUOIA.gui.outlier.reset import reset_outlier_state
from SECQUOIA.gui.position_navigation import (
    load_position,
    open_position_window,
)
from SECQUOIA.utils.helpers import (
    change_cell,
    change_time_point,
    change_time_point_in_jump_channel,
    clear_highlight_paints,
    cycle_highlight_color,
    set_jump_channel,
    toggle_highlight_mode,
)

LOG = logging.getLogger(__name__)
_TOOLTIP_AREA_PX = 12


class KeyBindings:
    """Global hotkeys, canvas key/wheel filtering, and the application event filter."""

    def install_global_hotkeys(self) -> None:
        """Install application-wide hotkeys (once), with the keys of the shortcut table."""
        if getattr(self, "_global_hotkeys_installed", False):
            return

        def _guard_if_typing(cb):
            """Wrap a hotkey callback so it is skipped while a text-entry widget has focus."""

            def wrapper():
                w = QApplication.focusWidget()
                if isinstance(
                    w,
                    QLineEdit
                    | QTextEdit
                    | QPlainTextEdit
                    | QSpinBox
                    | QDoubleSpinBox,
                ):
                    return
                if isinstance(w, QComboBox) and w.isEditable():
                    return
                cb()

            return wrapper

        def _tool_hotkey(mode: str):
            """Activate a viewer interaction tool from a hotkey."""
            self._activate_tool(mode)

        if not hasattr(self, "_tool_toggle_state"):
            self._tool_toggle_state = "erase"

        def toggle_tool():
            """Toggle between brush and erase tools."""
            self._tool_toggle_state = (
                "brush" if self._tool_toggle_state == "erase" else "erase"
            )
            _tool_hotkey(self._tool_toggle_state)

        def _undo_cb():
            """Jump to the last edited time point, then undo via undo_labels_edit()."""
            layer = self._labels_target_for_history()
            if layer is None:
                LOG.warning(
                    "[undo] no Labels layer available (active/last-edited not found)"
                )
                return

            t_last = getattr(self, "_last_labels_layer_t", None)
            if t_last is not None:
                self._goto_time_for_history(
                    t_last, getattr(self, "_last_labels_layer_z", None)
                )

            self.undo_labels_edit(layer)

        def _redo_cb():
            """Jump to the last edited time point, then redo via redo_labels_edit()."""
            layer = self._labels_target_for_history()
            if layer is None:
                LOG.warning(
                    "[redo] no Labels layer available (active/last-edited not found)"
                )
                return

            t_last = getattr(self, "_last_labels_layer_t", None)
            if t_last is not None:
                self._goto_time_for_history(
                    t_last, getattr(self, "_last_labels_layer_z", None)
                )

            self.redo_labels_edit(layer)

        # What each window action of the shortcut table does.
        callbacks = {
            "file.new": lambda: load_data_window(self),
            "file.open": lambda: open_load_previous_project_gui(self),
            "file.save": self.on_save_clicked,
            "file.exit": self.close,
            "view.cell_inspector": lambda: open_cell_inspector(self),
            "view.lineage_params": lambda: open_lineage_style_dialog(self),
            "view.channel_manager": lambda: open_channel_mask_manager(self),
            "view.plot_params": lambda: open_plot_params_dialog(self),
            "view.add_plot": lambda: self.add_dynamics_plot_row(),
            "view.remove_plot": lambda: self.remove_dynamics_plot_row(),
            "view.time_marker": lambda: self.action_show_time_marker.trigger(),
            "view.tracks": lambda: self.action_tracks_visible.trigger(),
            "view.ids": lambda: self.action_tracks_ids.trigger(),
            "view.tracking_bar": lambda: self.action_tracking_bar.trigger(),
            "position.previous": lambda: load_position(self, "previous"),
            "position.next": lambda: load_position(self, "next"),
            "position.select": lambda: open_position_window(self),
            "plane.next": lambda: self._step_plane(+1),
            "plane.previous": lambda: self._step_plane(-1),
            "cell.next": lambda: change_cell(self, "next"),
            "cell.previous": lambda: change_cell(self, "previous"),
            "time.next": lambda: change_time_point_in_jump_channel(self, +1),
            "time.previous": lambda: change_time_point_in_jump_channel(
                self, -1
            ),
            "cell.check": lambda: check_current_ident(self),
            **{
                f"channel.jump_{n}": (
                    lambda n=n: set_jump_channel(self, f"w{n:02d}")
                )
                for n in range(10)
            },
            "lineage.highlight_mode": lambda: toggle_highlight_mode(self),
            "lineage.highlight_color": lambda: cycle_highlight_color(
                self, True
            ),
            "lineage.highlight_all": lambda: _select_all_tracks(self),
            "lineage.clear_highlights": lambda: _clear_track_selection(self),
            "lineage.clear_paints": lambda: clear_highlight_paints(self),
            "lineage.reset_zoom": lambda: reset_lineage_zoom(self),
            "tool.erase": lambda: _tool_hotkey("erase"),
            "tool.brush": lambda: _tool_hotkey("brush"),
            "tool.lasso": lambda: _tool_hotkey("lasso"),
            "tool.toggle": toggle_tool,
            "tool.pan": lambda: _tool_hotkey("pan"),
            "brush.bigger": lambda: self._nudge_brush_size(+1),
            "brush.smaller": lambda: self._nudge_brush_size(-1),
            "mask.grow": lambda: self._nudge_selected_mask(True),
            "mask.shrink": lambda: self._nudge_selected_mask(False),
            "mask.show_all": lambda: show_all_masks(self),
            "mask.show_current": lambda: show_current_mask(self),
            "mask.new": lambda: self._create_new_mask_id(
                self._active_viewer_and_tools()[0]
            ),
            "mask.undo": _undo_cb,
            "mask.redo": _redo_cb,
            "fate.healthy": lambda: cell_fate(self, "Healthy"),
            "fate.dead": lambda: cell_fate(self, "Dead"),
            "fate.lost": lambda: cell_fate(self, "Lost"),
            "fate.out_of_focus": lambda: cell_fate(self, "OoF"),
            "fate.low_signal": lambda: cell_fate(self, "LowSignal"),
            "fate.outlier": lambda: cell_fate(self, "Outlier"),
            "tracking.division": lambda: on_division_clicked(self),
            "outlier.next_id": lambda: change_outlier(self, "next"),
            "outlier.previous_id": lambda: change_outlier(self, "previous"),
            "outlier.next_point": lambda: change_to_next_outlier(self, +1),
            "outlier.previous_point": lambda: change_to_next_outlier(self, -1),
            "outlier.parameters": lambda: show_current_outlier_parameters(
                self
            ),
            "outlier.reset": lambda: reset_outlier_state(self),
            "outlier.review": lambda: review_current_point(self),
            "analysis.outlier_window": lambda: open_outlier_detection_window(
                self
            ),
            "analysis.cytometric": self.open_cytometric_analysis,
            "export.images": self.open_image_movie_exporter,
            "tools.ttt": self.open_ttt_dataformat_transformer,
            "help.hotkeys": self.show_help_popup,
            "gt.accept": lambda: accept_current_point(self),
        }
        # Guarded actions (the table's guard) are skipped while typing.
        self._shortcut_callbacks = {
            action_id: (
                _guard_if_typing(cb) if get_action(action_id).guard else cb
            )
            for action_id, cb in callbacks.items()
        }
        self._shortcut_keys = load_user_keys()
        self._install_window_shortcuts()
        install_alt_plus_minus_brush_resize(self, step=1, accel=5)
        self._install_arrow_event_filter()
        self._global_hotkeys_installed = True

    def _run_shortcut(self, action_id: str) -> None:
        """Run the current callback of this action (looked up when the key fires)."""
        self._shortcut_callbacks[action_id]()

    def _install_window_shortcuts(self) -> None:
        """Remove the window shortcuts installed before and install the current keys, with twins."""
        for old in getattr(self, "_shortcuts", []):
            with contextlib.suppress(RuntimeError):
                old.setEnabled(False)
                old.setParent(None)
                old.deleteLater()
        self._shortcuts = []
        for action in active_actions():
            if action.scope != WINDOW:
                continue
            for key in with_twins(self._shortcut_keys[action.id]):
                shortcut = QShortcut(
                    QKeySequence.fromString(key, QKeySequence.PortableText),
                    self,
                )
                shortcut.setContext(Qt.ApplicationShortcut)
                shortcut.activated.connect(
                    lambda action_id=action.id: self._run_shortcut(action_id)
                )
                self._shortcuts.append(shortcut)

    def apply_shortcuts(self) -> None:
        """Read the keys again and re-install every shortcut, texts and help with them."""
        self._shortcut_keys = load_user_keys()
        self._install_window_shortcuts()
        setup_key_bindings_curation(self)
        refresh_key_texts(self)
        self.refresh_tracking_button_states()
        if self.help_popup is not None:
            self.help_popup.close()
            self.help_popup.deleteLater()
            self.help_popup = None

    def _step_plane(self, step: int) -> None:
        """Move viewer_1 by step planes (clamped); the viewer link moves viewer_2. 2D: nothing."""
        viewer = self.viewer_1
        if viewer.dims.ndim != 4:
            return
        z = int(viewer.dims.current_step[1]) + int(step)
        z = max(0, min(z, int(viewer.dims.nsteps[1]) - 1))
        if z != int(viewer.dims.current_step[1]):
            viewer.dims.set_current_step(1, z)

    def _active_viewer_and_tools(self):
        """Return (viewer, tool_strip) for the viewer whose canvas has focus."""
        try:
            for i, v in enumerate(
                getattr(self, "viewer_fluorescence", []) or []
            ):
                try:
                    qt_view = v.window._qt_viewer
                    if (
                        getattr(qt_view.canvas, "native", None)
                        and qt_view.canvas.native.hasFocus()
                    ):
                        ts = (
                            self.tool_strips[i]
                            if i < len(self.tool_strips)
                            else None
                        )
                        return v, ts
                except (RuntimeError, AttributeError, TypeError):
                    pass
            if getattr(self, "viewer_fluorescence", None):
                v = self.viewer_fluorescence[0]
                ts = self.tool_strips[0] if self.tool_strips else None
                return v, ts
        except (RuntimeError, AttributeError, TypeError):
            pass
        return None, None

    def _activate_tool(self, mode: str) -> None:
        """Check the pan/erase/brush/lasso button of the focused viewer."""
        v, ts = self._active_viewer_and_tools()
        if not v or not ts:
            return
        button = getattr(ts, f"_btn_{mode}", None)
        if button is not None:
            button.setChecked(True)
        self._focus_canvas(v)

    # napari's own 0/3/4/5/7/8/9 canvas shortcuts, suppressed so the keys can
    # be reused as SECQUOIA hotkeys.
    _BLOCKED_CANVAS_KEYS = (
        Qt.Key_0,
        Qt.Key_3,
        Qt.Key_4,
        Qt.Key_5,
        Qt.Key_7,
        Qt.Key_8,
        Qt.Key_9,
        Qt.Key_V,
        Qt.Key_Minus,
        Qt.Key_Equal,
    )

    def _is_blocked_canvas_key(self, obj: QObject, event: QEvent) -> bool:
        """True if event is a disabled napari number key shortcut on a viewer canvas."""
        return (
            obj in getattr(self, "_canvas_native_to_viewer", {})
            and isinstance(event, QKeyEvent)
            and event.key() in self._BLOCKED_CANVAS_KEYS
            and not (event.modifiers() & (Qt.ControlModifier | Qt.AltModifier))
        )

    def _is_brush_resize_wheel(self, obj: QObject, event: QEvent) -> bool:
        """True if event is a Ctrl+wheel brush/eraser-resize gesture on a viewer canvas."""
        return (
            obj in getattr(self, "_canvas_native_to_viewer", {})
            and isinstance(event, QWheelEvent)
            and bool(event.modifiers() & Qt.ControlModifier)
        )

    def _install_arrow_event_filter(self) -> None:
        """Install this window as an application-wide Qt event filter."""
        if getattr(self, "_arrow_filter_installed", False):
            return
        app = QApplication.instance()
        if not app:
            return
        app.installEventFilter(self)
        self._arrow_filter_installed = True

    def _show_canvas_tooltip(self, obj: QObject, event: QEvent) -> bool:
        """Show the tooltip for the mask under the cursor of a napari canvas."""
        viewer = getattr(self, "_canvas_native_to_viewer", {}).get(obj)
        if viewer is None:
            return False
        text = assigned_mask_tooltip(self, viewer)
        if not text:
            return False
        # The tooltip goes away once the cursor leaves the area around it.
        area = QRect(
            event.pos() - QPoint(_TOOLTIP_AREA_PX, _TOOLTIP_AREA_PX),
            QSize(2 * _TOOLTIP_AREA_PX, 2 * _TOOLTIP_AREA_PX),
        )
        QToolTip.showText(event.globalPos(), text, obj, area)
        return True

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Application wide event filter installed on every canvas/tree widget."""
        if self._handle_tree_ctrl_click(obj, event):
            return True

        et = event.type()
        if et == QEvent.ToolTip and self._show_canvas_tooltip(obj, event):
            return True

        if et == QEvent.Enter:
            viewer = getattr(self, "_canvas_native_to_viewer", {}).get(obj)
            if viewer is not None:
                self._focus_canvas(viewer)

        if et in (
            QEvent.ShortcutOverride,
            QEvent.KeyPress,
        ) and self._is_blocked_canvas_key(obj, event):
            # Blocking the key also stops SECQUOIA's own shortcut on it, so
            # run the viewer tool whose key it is now (3: the lasso).
            if et == QEvent.KeyPress and not event.isAutoRepeat():
                self._run_blocked_key_action(event)
            event.accept()
            return True

        if et == QEvent.Wheel and self._is_brush_resize_wheel(obj, event):
            nudge = getattr(self, "_nudge_brush_size", None)
            sign = 1 if event.angleDelta().y() > 0 else -1
            if nudge is not None and nudge(sign):
                return True

        if et == QEvent.ShortcutOverride and self._is_time_jump_key_event(
            event
        ):
            event.accept()
            return True

        if et == QEvent.KeyPress and self._is_time_jump_key_event(event):
            return self._handle_time_jump_keypress(event)

        return super().eventFilter(obj, event)

    def _handle_tree_ctrl_click(self, obj: QObject, event: QEvent) -> bool:
        """Cycle curation status on Ctrl/Meta + left-click on the tree viewport.

        Returns True if the event was handled and should be consumed.
        """
        is_tree_left_click = (
            obj is getattr(self, "_tree_viewport", None)
            and event.type()
            in (
                QEvent.MouseButtonPress,
                QEvent.MouseButtonRelease,
                QEvent.MouseButtonDblClick,
            )
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.LeftButton
        )
        if not is_tree_left_click:
            return False

        mods = QApplication.keyboardModifiers()
        if not (mods & (Qt.ControlModifier | Qt.MetaModifier)):
            return False

        if event.type() == QEvent.MouseButtonPress:
            item = self.tree_widget.itemAt(event.pos())
            if item is not None:
                self._cycle_curation_status_for_item(item)
        event.accept()
        return True

    def _run_blocked_key_action(self, event: QKeyEvent) -> None:
        """Run the viewer tool action (tool.*) whose current key is this blocked canvas key.

        Only tool actions: before Module 16 only key 3 (the lasso) was run
        here, so with the default keys every other blocked key (0, Meta+3...)
        must stay silent; a tool moved to another blocked key still works.
        The exact key is tried first, then the bare key without Shift, Meta
        or keypad flag (as before: an AZERTY digit comes with Shift).
        """
        keys = vars(self).get("_shortcut_keys") or {}
        tools = [a.id for a in active_actions() if a.id.startswith("tool.")]
        bare = normalize_key(
            QKeySequence(event.key()).toString(QKeySequence.PortableText)
        )
        for key in (_portable_key(event), bare):
            for action_id in tools:
                if key in keys.get(action_id, ()):
                    self._run_shortcut(action_id)
                    return

    def _time_key_step(self, event: QEvent) -> int:
        """Return -1 / +1 when `event` is a key of time.previous / time.next, else 0."""
        if not isinstance(event, QKeyEvent):
            return 0
        if _types_into_focus_widget(event):
            return 0
        key = _portable_key(event)
        keys = vars(self).get("_shortcut_keys") or {}
        if key in keys.get("time.previous", ()):
            return -1
        if key in keys.get("time.next", ()):
            return +1
        return 0

    def _is_time_jump_key_event(self, event: QEvent) -> bool:
        """True if `event` is a key of the time.previous or time.next action."""
        return self._time_key_step(event) != 0

    def _handle_time_jump_keypress(self, event: QEvent) -> bool:
        """Step the current time point per a time.previous / time.next key press."""
        if hasattr(event, "isAutoRepeat") and event.isAutoRepeat():
            return True
        change_time_point_in_jump_channel(self, self._time_key_step(event))
        return True


def _types_into_focus_widget(event: QKeyEvent) -> bool:
    """True if this printable key (no Ctrl/Alt/Meta) is typed into a text-entry widget."""
    if not event.text().isprintable() or not event.text():
        return False
    if event.modifiers() & (
        Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier
    ):
        return False
    w = QApplication.focusWidget()
    if isinstance(
        w,
        QLineEdit
        | QTextEdit
        | QPlainTextEdit
        | QAbstractSpinBox
        | QKeySequenceEdit,
    ):
        return True
    return isinstance(w, QComboBox) and w.isEditable()


def _portable_key(event: QKeyEvent) -> str:
    """Return the key of a key event, with its modifiers, in portable text."""
    return normalize_key(
        QKeySequence(event.keyCombination()).toString(
            QKeySequence.PortableText
        )
    )


def cell_fate(main_window, fate: str) -> None:
    """Set the cell fate for the current cell."""
    if not hasattr(main_window, "folder_list") or not main_window.folder_list:
        from SECQUOIA.gui.common.messages import show_folder_warning

        LOG.warning("Please first load CSV file and select folder")
        show_folder_warning(main_window)
        return

    valid_fates = (
        "Healthy",
        "Dead",
        "Lost",
        "OoF",
        "LowSignal",
        "Outlier",
    )
    if fate not in valid_fates:
        raise ValueError(
            f"Invalid cell fate: {fate}. Must be one of {valid_fates}."
        )

    main_window.track_df.loc[
        (main_window.track_df["Identification"] == main_window.ident)
        & (main_window.track_df["t"] == main_window.current_time_index)
        & (
            main_window.track_df["TrackNumber"]
            == main_window.current_TrackNumber_plot
        ),
        "Cellfate",
    ] = fate
    main_window.filtered_df = main_window.track_df[
        main_window.track_df["Position"]
        == int(
            os.path.basename(
                main_window.position_folders[
                    main_window.current_position_index
                ]
            ).split("_p")[-1]
        )
    ]
    main_window.df_subset = main_window.track_df[
        main_window.track_df["Identification"] == main_window.ident
    ]
    lineage_tree(main_window)

    track = main_window.current_TrackNumber_plot
    item = main_window._find_tree_item_for(main_window.ident, track)
    if item is not None:
        main_window._set_inspected_for_track(main_window.ident, track, 2)
        apply_curation_status(item, CURATIONSTATUS.CURATION_CHECKED)
        parent = item.parent()
        if parent is not None:
            main_window._apply_parent_status_from_children(parent)

    LOG.info("%s is marked as %s.", main_window.ident, fate)


def check_current_ident(main_window) -> None:
    """Mark the whole current Identification as checked and advance to the next one."""
    if not hasattr(main_window, "folder_list") or not main_window.folder_list:
        from SECQUOIA.gui.common.messages import show_folder_warning

        LOG.warning("Please first load CSV file and select folder")
        show_folder_warning(main_window)
        return

    item = main_window._find_tree_item_for(main_window.ident, None)
    if item is not None:
        apply_curation_status(item, CURATIONSTATUS.CURATION_CHECKED)
        main_window._set_inspected_for_ident(main_window.ident, 2)
        main_window._sync_children_visuals_from_df(item)

    LOG.info("%s is marked as checked.", main_window.ident)
    change_cell(main_window, "next")


def install_alt_plus_minus_brush_resize(
    main_window,
    *,
    step: int = 1,
    accel: int = 5,
    min_size: int = 1,
    max_size: int = 512,
    require_paint_or_erase: bool = True,
):
    """Set main_window._nudge_brush_size, which grows/shrinks the active brush.

    The keys that call it (brush.bigger / brush.smaller) come from the shortcut table.
    """

    def _focused_viewer():
        """Return the fluorescence viewer with canvas focus, else viewer_1."""
        for v in getattr(main_window, "viewer_fluorescence", []) or []:
            try:
                if v.window._qt_viewer.canvas.native.hasFocus():
                    return v
            except (RuntimeError, AttributeError, TypeError):
                pass
        return getattr(main_window, "viewer_1", None)

    def _active_labels(v):
        """Return the active Labels layer of viewer v, or None."""
        try:
            return v.layers.selection.active
        except (RuntimeError, AttributeError, TypeError):
            return None

    def _mode_name(layer):
        """Return the layer's current mode name."""
        m = getattr(layer, "mode", None)
        return (getattr(m, "name", m) or "").lower()

    def _set_status(v, text: str):
        """Set the viewer's status line, ignoring viewers that don't have one."""
        with contextlib.suppress(RuntimeError, AttributeError, TypeError):
            v.status = text

    def _nudge(sign: int) -> bool:
        """Increase/decrease the active brush size. Returns False if it didn't apply."""
        v = _focused_viewer()
        if v is None:
            return False
        layer = _active_labels(v)
        if layer is None:
            return False
        if require_paint_or_erase and _mode_name(layer) not in (
            "paint",
            "erase",
        ):
            return False

        mods = QApplication.keyboardModifiers()
        k = step * (accel if (mods & Qt.ShiftModifier) else 1)

        cur = int(getattr(layer, "brush_size", 10) or 10)
        new_size = max(min_size, min(max_size, cur + sign * k))
        if new_size != cur:
            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                layer.brush_size = int(new_size)
            main_window._last_brush_size = int(new_size)
            _set_status(v, f"Brush size: {new_size}")
        return True

    main_window._nudge_brush_size = _nudge


def setup_key_bindings_curation(main_window) -> None:
    """Bind the time and plane keys of the shortcut table on both viewers.

    Safe to call again: the keys bound by the previous call are removed first.
    """
    keys = getattr(main_window, "_shortcut_keys", None) or load_user_keys()

    for viewer, napari_name in vars(main_window).get(
        "_viewer_key_bindings", []
    ):
        with contextlib.suppress(KeyError, ValueError, RuntimeError):
            viewer.bind_key(napari_name, None)
    for old in vars(main_window).get("_viewer_fallback_shortcuts", []):
        with contextlib.suppress(RuntimeError):
            old.setParent(None)
            old.deleteLater()
    bindings = []
    fallbacks = []

    def go_left(viewer, event=None):
        change_time_point(main_window, -1)
        if event is not None:
            event.handled = True

    def go_right(viewer, event=None):
        change_time_point(main_window, +1)
        if event is not None:
            event.handled = True

    def plane_up(viewer, event=None):
        main_window._step_plane(+1)
        if event is not None:
            event.handled = True

    def plane_down(viewer, event=None):
        main_window._step_plane(-1)
        if event is not None:
            event.handled = True

    viewer_actions = (
        ("time.previous", go_left),
        ("time.next", go_right),
        ("plane.previous_viewer", plane_down),
        ("plane.next_viewer", plane_up),
    )

    def _bind_on_viewer(v, name):
        """Bind the time and plane keys on one viewer, with Qt fallbacks for the time keys."""
        for action_id, func in viewer_actions:
            for key in keys[action_id]:
                napari_name = napari_key(key)
                v.bind_key(napari_name, func, overwrite=True)
                bindings.append((v, napari_name))

        try:
            parent = v.window._qt_window
            for key in keys["time.previous"]:
                fallback = QShortcut(
                    QKeySequence.fromString(key, QKeySequence.PortableText),
                    parent,
                )
                fallback.activated.connect(
                    lambda: (
                        LOG.debug("[Qt shortcut] LEFT on %s", name),
                        change_time_point(main_window, -1),
                    )
                )
                fallbacks.append(fallback)
            for key in keys["time.next"]:
                fallback = QShortcut(
                    QKeySequence.fromString(key, QKeySequence.PortableText),
                    parent,
                )
                fallback.activated.connect(
                    lambda: (
                        LOG.debug("[Qt shortcut] RIGHT on %s", name),
                        change_time_point(main_window, +1),
                    )
                )
                fallbacks.append(fallback)
        except (RuntimeError, AttributeError, TypeError) as e:
            LOG.warning("Qt shortcut fallback not installed: %s", e)

    for idx, attr in enumerate(("viewer_1", "viewer_2"), start=1):
        v = getattr(main_window, attr, None)
        if v is not None:
            _bind_on_viewer(v, f"viewer_{idx}")
    main_window._viewer_key_bindings = bindings
    main_window._viewer_fallback_shortcuts = fallbacks
    ensure_current_df_subset(main_window)
