"""Window asking for the Z step when 3D data is loaded without it.

3D update (follow-up): ``ensure_3d_units`` asks for the Z step in a small
window with no Cancel (it closes only on OK with a value above 0) when a 3D
experiment has none, keeps it in ``main_window.z_step_um`` for the loaded
experiment, and names ``SECQUOIA_PIXEL_SIZE_UM`` once when the pixel size is
missing. The typed value and the warning flag belong to the experiment folder
they were made for: opening another folder (for example with "Open a Project")
asks again. 2D experiments and runs with ``SECQUOIA_Z_STEP_UM`` set never see it.
"""

from __future__ import annotations

import logging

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

__all__ = ["ZStepDialog", "ask_z_step", "ensure_3d_units"]

LOG = logging.getLogger(__name__)

Z_STEP_TITLE = "Z step needed"
Z_STEP_LABEL = (
    "This experiment has several planes.\n"
    "Enter the Z step (distance between two planes) in µm.\n"
    "Use the value set on the microscope when the images were taken."
)
UNITS_MISSING_TITLE = "3D data not measured"


class ZStepDialog(QDialog):
    """Asks for the Z step in µm; it cannot be closed without a value above 0."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(Z_STEP_TITLE)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowCloseButtonHint)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 1000.0)
        self.spin.setDecimals(3)
        self.spin.setValue(0.0)
        self.spin.setSuffix(" µm")

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        self.ok_button = self.buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setEnabled(False)
        self.spin.valueChanged.connect(
            lambda v: self.ok_button.setEnabled(v > 0)
        )
        self.buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(Z_STEP_LABEL))
        layout.addWidget(self.spin)
        layout.addWidget(self.buttons)

    def value(self) -> float:
        """The Z step typed, in µm."""
        return self.spin.value()

    def reject(self):
        """Do nothing: Escape must not close the window."""

    def closeEvent(self, event):  # noqa: N802
        """Ignore the close request: there is no Cancel."""
        event.ignore()


def ask_z_step(parent=None) -> float:
    """Show the window, wait for OK and return the Z step.

    The value is above 0 when OK was clicked; it is 0.0 only if the window
    ended otherwise (for example when the application quits). A busy cursor
    set by the loading is replaced by an arrow while the window is open.
    """
    dialog = ZStepDialog(parent)
    QApplication.setOverrideCursor(Qt.ArrowCursor)
    try:
        dialog.exec()
    finally:
        QApplication.restoreOverrideCursor()
    return dialog.value()


def ensure_3d_units(main_window) -> bool:
    """Make sure the Z step is known before measuring; True if 3D can be measured.

    Asks for a missing Z step and stores it in ``main_window.z_step_um``. If
    the pixel size is still missing, warns once per experiment and returns
    False.
    """
    if not zstack.is_3d(main_window):
        return True
    folder = getattr(main_window, "folder", None)
    if getattr(main_window, "_3d_units_folder", None) != folder:
        main_window.z_step_um = None
        main_window._3d_units_warned = False
    main_window._3d_units_folder = folder
    missing = zstack.missing_3d_units(main_window)
    if not missing:
        return True
    parent = main_window if isinstance(main_window, QWidget) else None
    if zstack.z_step_um(main_window) is None:
        value = ask_z_step(parent)
        if value > 0:
            main_window.z_step_um = value
            LOG.info("3D data: Z step %s µm (typed at load)", value)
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
