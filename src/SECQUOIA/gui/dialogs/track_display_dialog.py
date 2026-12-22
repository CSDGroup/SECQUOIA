"""Window "Track display" (View > Tracking > Track display...): edits how track numbers and track lines are drawn.

Every change is stored in the main window's ``tracks_cfg``, saved in the user's
settings (``save_track_display``) and applied at once to both viewers
(``apply_track_display``). Only the number depth and the two number colours rebuild
the number copies; the number size only changes the text size
(``apply_track_label_size``). "Reset to defaults" removes every saved option.
The depth limits are read again each time the window is shown or activated, so a
window left open while another experiment loads follows its number of planes.

3D update (Module 17): new module.
"""

from __future__ import annotations

import contextlib
import dataclasses

from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from SECQUOIA.config import TracksViewConfig
from SECQUOIA.core import zstack
from SECQUOIA.gui.main_window.tracks_layer import (
    HIGHLIGHT_CHOICES,
    TRACK_DISPLAY_OPTIONS,
    reset_track_display,
    save_track_display,
)

__all__ = ["TrackDisplayDialog", "open_track_display_dialog"]

# The options that change the number copies themselves (rebuilt on change).
LABEL_FIELDS = ("id_plane_depth", "id_color_on_plane", "id_color_off_plane")

HIGHLIGHT_TEXTS = (
    "Selected cell only",
    "Cell and its mother",
    "Cell and its daughters",
    "Whole tree",
)


def open_track_display_dialog(main_window) -> TrackDisplayDialog:
    """Show the Track display window (not modal), reusing the open one, and return it."""
    dlg = getattr(main_window, "_track_display_dialog", None)
    if dlg is None:
        dlg = TrackDisplayDialog(main_window)
        main_window._track_display_dialog = dlg
        dlg.destroyed.connect(
            lambda *_: setattr(main_window, "_track_display_dialog", None)
        )
    # Another experiment may have been opened since the window was last shown.
    dlg.update_plane_limits()
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


class TrackDisplayDialog(QDialog):
    """Window that edits every track display option and applies it at once."""

    def __init__(self, main_window):
        """Build the widgets, fill them from ``main_window.tracks_cfg`` and connect them."""
        super().__init__(
            main_window if isinstance(main_window, QWidget) else None
        )
        self._mw = main_window
        self.setWindowTitle("Track display")
        self.setModal(False)
        self.setAttribute(Qt.WA_DeleteOnClose, True)

        # Track numbers
        self.ids_shown = QCheckBox("Show track numbers")
        self.id_size = QSpinBox()
        self.id_size.setRange(4, 40)
        self.id_depth = QSpinBox()
        self.id_depth.setRange(0, 1)
        self.color_on_button = QPushButton()
        self.color_off_button = QPushButton()
        self.numbers_form = QFormLayout()
        self.numbers_form.addRow(self.ids_shown)
        self.numbers_form.addRow("Number size", self.id_size)
        self.numbers_form.addRow("Planes above and below", self.id_depth)
        self.numbers_form.addRow("Colour on the plane", self.color_on_button)
        self.numbers_form.addRow("Colour off the plane", self.color_off_button)
        numbers_grp = QGroupBox("Track numbers")
        numbers_grp.setLayout(self.numbers_form)

        # Track lines
        self.lines_shown = QCheckBox("Show track lines")
        self.limit_lines = QCheckBox("Only tracks near the displayed plane")
        self.line_depth = QSpinBox()
        self.line_depth.setRange(0, 1)
        self.tail_spin = QSpinBox()
        self.tail_spin.setRange(0, 9999)
        self.tail_all = QCheckBox("All")
        self.head_spin = QSpinBox()
        self.head_spin.setRange(0, 9999)
        self.head_all = QCheckBox("All")
        self.line_width = QSpinBox()
        self.line_width.setRange(1, 20)
        self.line_opacity = QDoubleSpinBox()
        self.line_opacity.setRange(0.0, 1.0)
        self.line_opacity.setSingleStep(0.05)
        self.line_opacity.setDecimals(2)
        self.lines_form = QFormLayout()
        self.lines_form.addRow(self.lines_shown)
        self.lines_form.addRow(self.limit_lines)
        self.lines_form.addRow("Planes above and below", self.line_depth)
        self.lines_form.addRow(
            "Past time points", self._row(self.tail_spin, self.tail_all)
        )
        self.lines_form.addRow(
            "Future time points", self._row(self.head_spin, self.head_all)
        )
        self.lines_form.addRow("Line width", self.line_width)
        self.lines_form.addRow("Line opacity", self.line_opacity)
        lines_grp = QGroupBox("Track lines")
        lines_grp.setLayout(self.lines_form)

        # Selected cell
        self.highlight_combo = QComboBox()
        for text, choice in zip(
            HIGHLIGHT_TEXTS, HIGHLIGHT_CHOICES, strict=True
        ):
            self.highlight_combo.addItem(text, choice)
        self.faded_opacity = QDoubleSpinBox()
        self.faded_opacity.setRange(0.0, 1.0)
        self.faded_opacity.setSingleStep(0.05)
        self.faded_opacity.setDecimals(2)
        selected_form = QFormLayout()
        selected_form.addRow("Highlighted tracks", self.highlight_combo)
        selected_form.addRow(
            "Other tracks when a cell is selected", self.faded_opacity
        )
        selected_grp = QGroupBox("Selected cell")
        selected_grp.setLayout(selected_form)

        self.reset_button = QPushButton("Reset to defaults")
        self.close_button = QPushButton("Close")
        buttons = QHBoxLayout()
        buttons.addWidget(self.reset_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)

        layout = QVBoxLayout(self)
        layout.addWidget(numbers_grp)
        layout.addWidget(lines_grp)
        layout.addWidget(selected_grp)
        layout.addLayout(buttons)

        self._fill_from_config()
        self._connect()
        self.update_plane_limits()

    @staticmethod
    def _row(*widgets) -> QWidget:
        """One row holding the given widgets side by side."""
        wrap = QWidget()
        box = QHBoxLayout(wrap)
        box.setContentsMargins(0, 0, 0, 0)
        for widget in widgets:
            box.addWidget(widget)
        return wrap

    @property
    def _widgets(self) -> list:
        """Every widget that edits an option (used to block signals while refilling)."""
        return [
            self.ids_shown,
            self.id_size,
            self.id_depth,
            self.lines_shown,
            self.limit_lines,
            self.line_depth,
            self.tail_spin,
            self.tail_all,
            self.head_spin,
            self.head_all,
            self.line_width,
            self.line_opacity,
            self.highlight_combo,
            self.faded_opacity,
        ]

    def _cfg(self) -> TracksViewConfig:
        """The main window's current options."""
        cfg = getattr(self._mw, "tracks_cfg", None)
        if cfg is None:
            cfg = TracksViewConfig()
            self._mw.tracks_cfg = cfg
        return cfg

    def _fill_from_config(self) -> None:
        """Show the options of the main window's config in the widgets, without saving anything."""
        cfg = self._cfg()
        for widget in self._widgets:
            widget.blockSignals(True)
        try:
            self.ids_shown.setChecked(bool(cfg.show_track_ids))
            self.id_size.setValue(int(cfg.id_font_size))
            self.id_depth.setValue(int(cfg.id_plane_depth))
            self.lines_shown.setChecked(bool(cfg.render_track_lines))
            self.limit_lines.setChecked(bool(cfg.limit_lines_to_planes))
            self.line_depth.setValue(int(cfg.line_plane_depth))
            self.tail_spin.setValue(int(cfg.tail_length))
            self.tail_all.setChecked(bool(cfg.tail_all))
            self.head_spin.setValue(int(cfg.head_length))
            self.head_all.setChecked(bool(cfg.head_all))
            self.line_width.setValue(int(cfg.tail_width))
            self.line_opacity.setValue(float(cfg.opacity))
            index = self.highlight_combo.findData(cfg.highlight)
            self.highlight_combo.setCurrentIndex(max(index, 0))
            self.faded_opacity.setValue(float(cfg.faded_track_opacity))
        finally:
            for widget in self._widgets:
                widget.blockSignals(False)
        self.tail_spin.setEnabled(not self.tail_all.isChecked())
        self.head_spin.setEnabled(not self.head_all.isChecked())
        self._paint_color(self.color_on_button, cfg.id_color_on_plane)
        self._paint_color(self.color_off_button, cfg.id_color_off_plane)

    @staticmethod
    def _paint_color(button: QPushButton, color: str) -> None:
        """Show ``color`` as the button's swatch."""
        button.setText(str(color))
        button.setStyleSheet(f"background-color: {color};")

    def _connect(self) -> None:
        """Connect each widget to the option it edits."""
        self.ids_shown.toggled.connect(self._on_ids_shown)
        self.id_size.valueChanged.connect(
            lambda v: self._change("id_font_size", int(v))
        )
        self.id_depth.valueChanged.connect(
            lambda v: self._change("id_plane_depth", int(v))
        )
        self.color_on_button.clicked.connect(
            lambda: self._pick_color("id_color_on_plane")
        )
        self.color_off_button.clicked.connect(
            lambda: self._pick_color("id_color_off_plane")
        )
        self.lines_shown.toggled.connect(self._on_lines_shown)
        self.limit_lines.toggled.connect(
            lambda v: self._change("limit_lines_to_planes", bool(v))
        )
        self.line_depth.valueChanged.connect(
            lambda v: self._change("line_plane_depth", int(v))
        )
        self.tail_spin.valueChanged.connect(
            lambda v: self._change("tail_length", int(v))
        )
        self.tail_all.toggled.connect(self._on_tail_all)
        self.head_spin.valueChanged.connect(
            lambda v: self._change("head_length", int(v))
        )
        self.head_all.toggled.connect(self._on_head_all)
        self.line_width.valueChanged.connect(
            lambda v: self._change("tail_width", int(v))
        )
        self.line_opacity.valueChanged.connect(
            lambda v: self._change("opacity", float(v))
        )
        self.highlight_combo.currentIndexChanged.connect(
            lambda _i: self._change(
                "highlight", self.highlight_combo.currentData()
            )
        )
        self.faded_opacity.valueChanged.connect(
            lambda v: self._change("faded_track_opacity", float(v))
        )
        self.reset_button.clicked.connect(self.reset_to_defaults)
        self.close_button.clicked.connect(self.close)
        # Keep the window in step with the menu entries. Bound methods of the
        # window: Qt drops these connections when the window is destroyed.
        for name, slot in (
            ("action_tracks_visible", self._on_menu_lines_toggled),
            ("action_tracks_ids", self._on_menu_ids_toggled),
        ):
            action = getattr(self._mw, name, None)
            if action is not None:
                action.toggled.connect(slot)

    def _on_menu_lines_toggled(self, checked: bool) -> None:
        """Follow the Show Tracks menu entry in the Show track lines box."""
        self._set_quietly(self.lines_shown, checked)

    def _on_menu_ids_toggled(self, checked: bool) -> None:
        """Follow the Show IDs menu entry in the Show track numbers box."""
        self._set_quietly(self.ids_shown, checked)

    def showEvent(self, event) -> None:
        """Read the depth limits again when the window is shown."""
        self.update_plane_limits()
        super().showEvent(event)

    def event(self, event) -> bool:
        """Read the depth limits again when the window is activated (another experiment may be open)."""
        if event.type() == QEvent.WindowActivate:
            self.update_plane_limits()
        return super().event(event)

    @staticmethod
    def _set_quietly(box: QCheckBox, checked: bool) -> None:
        """Set a check box without triggering its handler."""
        with contextlib.suppress(RuntimeError):
            box.blockSignals(True)
            box.setChecked(bool(checked))
            box.blockSignals(False)

    def update_plane_limits(self) -> None:
        """Set both depth boxes to run from 0 to the number of planes now open, and show the 3D-only rows in 3D only."""
        planes = max(1, len(getattr(self._mw, "z_values", None) or []))
        cfg = self._cfg()
        for box, value in (
            (self.id_depth, cfg.id_plane_depth),
            (self.line_depth, cfg.line_plane_depth),
        ):
            box.blockSignals(True)
            box.setRange(0, planes)
            # Show the saved depth, or the largest allowed; the saved value is not touched.
            box.setValue(min(int(value), planes))
            box.blockSignals(False)
        is_3d = zstack.is_3d(self._mw)
        for form, widget in (
            (self.numbers_form, self.id_depth),
            (self.numbers_form, self.color_off_button),
            (self.lines_form, self.limit_lines),
            (self.lines_form, self.line_depth),
        ):
            form.setRowVisible(widget, is_3d)

    def _change(self, field: str, value) -> None:
        """Replace only ``field`` of the options, save the result and apply it to both viewers.

        The number copies are rebuilt only for the fields of ``LABEL_FIELDS``; the
        number size only sets the text size; every other option leaves the numbers alone.
        """
        self._mw.tracks_cfg = dataclasses.replace(
            self._cfg(), **{field: value}
        )
        save_track_display(self._mw.tracks_cfg)
        if field == "id_font_size":
            self._mw.apply_track_label_size()
        else:
            self._mw.apply_track_display(labels=field in LABEL_FIELDS)

    def _on_ids_shown(self, checked: bool) -> None:
        """Show or hide the track numbers, through the menu action when it changes state, else directly."""
        action = getattr(self._mw, "action_tracks_ids", None)
        if action is not None and action.isChecked() != bool(checked):
            action.setChecked(bool(checked))
        else:
            # The menu already shows this state, so setChecked would emit nothing.
            self._mw.on_toggle_tracks_ids(bool(checked))

    def _on_lines_shown(self, checked: bool) -> None:
        """Show or hide the track lines, through the menu action when it changes state, else directly."""
        action = getattr(self._mw, "action_tracks_visible", None)
        if action is not None and action.isChecked() != bool(checked):
            action.setChecked(bool(checked))
        else:
            # The menu already shows this state, so setChecked would emit nothing.
            self._mw.on_toggle_tracks_visible(bool(checked))

    def _on_tail_all(self, checked: bool) -> None:
        """Use all past time points, or the number in the box."""
        self.tail_spin.setEnabled(not checked)
        self._change("tail_all", bool(checked))

    def _on_head_all(self, checked: bool) -> None:
        """Use all future time points, or the number in the box."""
        self.head_spin.setEnabled(not checked)
        self._change("head_all", bool(checked))

    def _pick_color(self, field: str) -> None:
        """Ask for a colour and set it when the user accepts."""
        current = QColor(getattr(self._cfg(), field))
        color = QColorDialog.getColor(current, self)
        if color.isValid():
            self.set_color(field, color.name())

    def set_color(self, field: str, color: str) -> None:
        """Set ``id_color_on_plane`` or ``id_color_off_plane`` to ``color``."""
        if field not in ("id_color_on_plane", "id_color_off_plane"):
            raise ValueError(f"not a colour option: {field}")
        button = (
            self.color_on_button
            if field == "id_color_on_plane"
            else self.color_off_button
        )
        self._paint_color(button, color)
        self._change(field, str(color))

    def reset_to_defaults(self) -> None:
        """Remove every saved option, show the defaults and apply them once."""
        reset_track_display()
        defaults = TracksViewConfig()
        cfg = self._cfg()
        for name in TRACK_DISPLAY_OPTIONS:
            setattr(cfg, name, getattr(defaults, name))
        self._fill_from_config()
        self.update_plane_limits()
        # The menu entries follow the defaults too.
        for name, value in (
            ("action_tracks_visible", cfg.render_track_lines),
            ("action_tracks_ids", cfg.show_track_ids),
        ):
            action = getattr(self._mw, name, None)
            if action is not None:
                action.blockSignals(True)
                action.setChecked(bool(value))
                action.blockSignals(False)
        self._mw.apply_track_display()
