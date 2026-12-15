"""Window asking for the Z step when 3D data is loaded without it.

3D update (follow-up): ``ensure_3d_units`` asks for the Z step in a small
window with no Cancel (it closes only on OK with a value above 0) when a 3D
experiment has none, and warns once when a unit is still missing. 2D
experiments never see the window.

3D update (Module 13): the Z step is read from ``TATexp.xml``; a typed
value is written into ``TATexp.xml`` by ``save_z_step`` (and used for the
session only, with one message, when the file cannot be written), so an
experiment is asked once. ``ZStepDialog(current=...)`` is the change window
of File > "Change Z step": it starts at the current value, has a Cancel
button and keeps its close button; ``ask_new_z_step`` returns the new value,
or None on Cancel.

3D update (unit variables removed): the environment variables are no longer
read, so there is no conflict line any more.
"""

from __future__ import annotations

import logging
import os

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from SECQUOIA.core import zstack
from SECQUOIA.core.tatexp_xml import ZStepNotSaved, write_z_step

__all__ = [
    "ZStepDialog",
    "ask_new_z_step",
    "ask_z_step",
    "ensure_3d_units",
    "save_z_step",
]

LOG = logging.getLogger(__name__)

Z_STEP_TITLE = "Z step needed"
Z_STEP_LABEL = (
    "The Z step (distance between two planes) of this experiment is missing.\n"
    "Please enter it in µm."
)
Z_STEP_SAVED_NOTE = (
    "It will be saved in {file}.\n"
    "Use the value set on the microscope when the images were taken."
)
Z_STEP_CHANGE_TITLE = "Z step"
Z_STEP_CHANGE_LABEL = (
    "Z step (distance between two planes) of this experiment, in µm."
)
Z_STEP_CHANGE_NOTE = (
    "The new value will be saved in {file}, and every position will be "
    "measured again.\n"
    'The "inspected" marks of the measured positions are reset.'
)
Z_STEP_NOT_SAVED_TITLE = "Z step not saved"
UNITS_MISSING_TITLE = "3D data not measured"


class ZStepDialog(QDialog):
    """Asks for the Z step in µm.

    Without ``current`` (load mode) it cannot be closed without a value above
    0. With ``current`` (change mode) it starts at that value and has Cancel.
    """

    def __init__(
        self,
        parent=None,
        file_name: str = "",
        *,
        current: float | None = None,
    ):
        super().__init__(parent)
        self._change_mode = current is not None
        if self._change_mode:
            self.setWindowTitle(Z_STEP_CHANGE_TITLE)
        else:
            self.setWindowTitle(Z_STEP_TITLE)
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 1000.0)
        self.spin.setDecimals(3)
        self.spin.setValue(current if self._change_mode else 0.0)
        self.spin.setSuffix(" µm")

        buttons = QDialogButtonBox.Ok
        if self._change_mode:
            buttons |= QDialogButtonBox.Cancel
        self.buttons = QDialogButtonBox(buttons)
        self.ok_button = self.buttons.button(QDialogButtonBox.Ok)
        self.cancel_button = self.buttons.button(QDialogButtonBox.Cancel)
        self.ok_button.setEnabled(self.spin.value() > 0)
        self.spin.valueChanged.connect(
            lambda v: self.ok_button.setEnabled(v > 0)
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        label, note = Z_STEP_LABEL, Z_STEP_SAVED_NOTE
        if self._change_mode:
            label, note = Z_STEP_CHANGE_LABEL, Z_STEP_CHANGE_NOTE
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(label))
        layout.addWidget(self.spin)
        layout.addWidget(
            QLabel(
                note.format(file=file_name or "the experiment's TATexp.xml")
            )
        )
        layout.addWidget(self.buttons)

    def value(self) -> float:
        """The Z step typed, in µm."""
        return self.spin.value()

    def reject(self):
        """Close as rejected in change mode; in load mode do nothing."""
        if self._change_mode:
            super().reject()

    def closeEvent(self, event):  # noqa: N802
        """Ignore the close request in load mode: there is no Cancel."""
        if self._change_mode:
            super().closeEvent(event)
        else:
            event.ignore()


def ask_z_step(parent=None, file_name: str = "") -> float:
    """Show the window, wait for OK and return the Z step.

    The value is above 0 when OK was clicked; it is 0.0 only if the window
    ended otherwise (for example when the application quits). A busy cursor
    set by the loading is replaced by an arrow while the window is open.
    ``file_name`` is the TATexp.xml the value will be saved in.
    """
    dialog = ZStepDialog(parent, file_name)
    QApplication.setOverrideCursor(Qt.ArrowCursor)
    try:
        dialog.exec()
    finally:
        QApplication.restoreOverrideCursor()
    return dialog.value()


def ask_new_z_step(parent, file_name: str, current: float) -> float | None:
    """Show the change window and return the new Z step, or None on Cancel."""
    dialog = ZStepDialog(parent, file_name, current=current)
    QApplication.setOverrideCursor(Qt.ArrowCursor)
    try:
        accepted = dialog.exec() == QDialog.Accepted
    finally:
        QApplication.restoreOverrideCursor()
    return dialog.value() if accepted else None


def save_z_step(main_window, value: float) -> bool:
    """Use ``value`` as the Z step of the loaded experiment and write it into
    its TATexp.xml; True when the file was written.

    When the file cannot be written the value is still used until another
    experiment or project is opened (or SECQUOIA closes), one warning is
    logged and shown, and False is returned.
    """
    main_window.clt_parser.tat.um_per_z_step = value
    path = main_window.xml_path
    try:
        write_z_step(path, value)
    except ZStepNotSaved as err:
        LOG.warning(
            "3D data: Z step %s µm could not be saved in %s (%s); "
            "it is used for this session only",
            value,
            path,
            err,
        )
        parent = main_window if isinstance(main_window, QWidget) else None
        QMessageBox.warning(
            parent,
            Z_STEP_NOT_SAVED_TITLE,
            f"The Z step could not be saved in {os.path.basename(path)}:\n"
            f"{err}\n\nIt is used until another experiment or project is "
            "opened, and will be asked again then.",
        )
        return False
    LOG.info("3D data: Z step %s µm saved in %s", value, path)
    return True


def ensure_3d_units(main_window) -> bool:
    """Make sure the Z step is known before measuring; True if 3D can be measured.

    The Z step comes from TATexp.xml; a missing one is asked for and written
    into TATexp.xml. If a unit is still missing (no TATexp.xml loaded, or no
    pixel size in it), warns once per experiment and returns False.
    """
    if not zstack.is_3d(main_window):
        return True
    missing = zstack.missing_3d_units(main_window)
    if not missing:
        return True
    parent = main_window if isinstance(main_window, QWidget) else None
    tat = getattr(getattr(main_window, "clt_parser", None), "tat", None)
    if zstack.z_step_um(main_window) is None and tat is not None:
        value = ask_z_step(
            parent,
            file_name=os.path.basename(
                getattr(main_window, "xml_path", None) or ""
            ),
        )
        if value > 0:
            save_z_step(main_window, value)
        missing = zstack.missing_3d_units(main_window)
    if not missing:
        return True
    if not getattr(main_window, "_3d_units_warned", False):
        main_window._3d_units_warned = True
        QMessageBox.warning(
            parent,
            UNITS_MISSING_TITLE,
            "3D data cannot be measured without:\n"
            + "\n".join(missing)
            + "\n\nSee '3D data' in docs/data-formats.md.",
        )
    return False
