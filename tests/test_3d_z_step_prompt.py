"""Follow-up: SECQUOIA asks for the Z step when 3D data is loaded without it.

Window tests build the real ``ZStepDialog`` offscreen and only ever call
``show()``, never ``exec()``, so no test can block on a modal window. The
real-window load patches ``ask_z_step`` to stand in for the user.
"""

import logging
import time
from types import SimpleNamespace

import pandas as pd
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDialog, QMessageBox
from test_3d_end_to_end import (
    LOAD_TIMEOUT_S,
    N_TIMES,
    _build_window,
    _close_window,
    _write_experiment,
)

from SECQUOIA.core import zstack
from SECQUOIA.core.tracking import track_data
from SECQUOIA.gui.dialogs import z_step_dialog
from SECQUOIA.gui.dialogs.z_step_dialog import ZStepDialog, ensure_3d_units


@pytest.fixture
def qapp():
    """The Qt application, created once when needed."""
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(qapp):
    """A real Z step window, deleted after the test so no window stays open."""
    window = ZStepDialog()
    yield window
    window.hide()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _fake_window(um_per_px=0.325, n_planes=8):
    """A stand-in window with the attributes ensure_3d_units reads."""
    return SimpleNamespace(
        z_values=list(range(1, n_planes + 1)),
        clt_parser=SimpleNamespace(tat=SimpleNamespace(um_per_px=um_per_px)),
    )


@pytest.fixture
def no_env(monkeypatch):
    """Remove both unit environment variables."""
    monkeypatch.delenv(zstack.Z_STEP_ENV, raising=False)
    monkeypatch.delenv(zstack.PIXEL_SIZE_ENV, raising=False)


@pytest.fixture
def calls(monkeypatch, no_env):
    """Patch the window and the warning to record their calls; typed value 2.5."""
    record = SimpleNamespace(ask=0, warn=[], value=2.5)

    def ask(parent=None):
        record.ask += 1
        return record.value

    monkeypatch.setattr(z_step_dialog, "ask_z_step", ask)
    monkeypatch.setattr(
        z_step_dialog.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: record.warn.append(args)),
    )
    return record


@pytest.mark.gui
def test_ok_is_disabled_until_the_value_is_above_0(dialog):
    """OK cannot be clicked at 0 and can be clicked at 2."""
    assert not dialog.ok_button.isEnabled()
    dialog.spin.setValue(2.0)
    assert dialog.ok_button.isEnabled()
    dialog.spin.setValue(0.0)
    assert not dialog.ok_button.isEnabled()


@pytest.mark.gui
def test_escape_and_close_leave_the_window_open(dialog):
    """Escape and the close request do not close the window: there is no Cancel."""
    dialog.show()
    QTest.keyClick(dialog, Qt.Key_Escape)
    assert dialog.isVisible()
    dialog.close()
    assert dialog.isVisible()
    assert not (dialog.windowFlags() & Qt.WindowCloseButtonHint)
    dialog.spin.setValue(1.0)
    dialog.ok_button.click()


@pytest.mark.gui
def test_ok_closes_the_window_with_the_value(dialog):
    """OK closes the window as accepted and gives the typed value."""
    dialog.show()
    dialog.spin.setValue(2.5)
    dialog.ok_button.click()
    assert dialog.result() == QDialog.Accepted
    assert dialog.value() == 2.5
    assert not dialog.isVisible()


def test_a_typed_z_step_is_used(calls, caplog):
    """A Z step typed in the window is stored, used by zstack and written to the log."""
    window = _fake_window()
    with caplog.at_level(logging.INFO):
        assert ensure_3d_units(window) is True
    assert window.z_step_um == 2.5
    assert zstack.z_step_um(window) == 2.5
    assert calls.warn == []
    assert "Z step 2.5" in caplog.text


def test_no_window_when_the_environment_variable_is_set(calls, monkeypatch):
    """With SECQUOIA_Z_STEP_UM set, nothing is asked."""
    monkeypatch.setenv(zstack.Z_STEP_ENV, "2")
    assert ensure_3d_units(_fake_window()) is True
    assert calls.ask == 0


def test_no_window_for_2d_data(calls):
    """A 2D experiment is never asked for a Z step."""
    assert ensure_3d_units(_fake_window(n_planes=1)) is True
    assert calls.ask == 0


def test_a_missing_pixel_size_is_named_once(calls):
    """Without a pixel size, one warning names SECQUOIA_PIXEL_SIZE_UM, even over several calls."""
    window = _fake_window(um_per_px=None)
    calls.value = 2.0
    assert ensure_3d_units(window) is False
    assert ensure_3d_units(window) is False
    assert calls.ask == 1
    assert len(calls.warn) == 1
    assert "SECQUOIA_PIXEL_SIZE_UM" in calls.warn[0][2]


def test_opening_another_experiment_asks_again(calls):
    """A Z step typed for one experiment folder is asked again for another folder, not for the same one."""
    window = _fake_window()
    window.folder = "A"
    calls.value = 2.0
    assert ensure_3d_units(window) is True
    assert ensure_3d_units(window) is True
    assert calls.ask == 1
    window.folder = "B"
    assert ensure_3d_units(window) is True
    assert calls.ask == 2


def test_a_zero_answer_is_not_stored(calls):
    """A window that ends without a value above 0 leaves the Z step unset."""
    window = _fake_window()
    calls.value = 0.0
    ensure_3d_units(window)
    assert getattr(window, "z_step_um", None) is None


def test_a_new_experiment_forgets_the_typed_z_step():
    """Loading another experiment clears the typed Z step and the warning flag."""
    from SECQUOIA.gui.loading.load_data.load_data_reset import (
        _reset_loaded_experiment,
    )

    window = SimpleNamespace(z_step_um=2.0, _3d_units_warned=True)
    _reset_loaded_experiment(window)
    assert window.z_step_um is None
    assert window._3d_units_warned is False


def _never_block(monkeypatch):
    """Make every message box and modal dialog return at once, so no test blocks."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv(zstack.Z_STEP_ENV, raising=False)
    monkeypatch.delenv(zstack.PIXEL_SIZE_ENV, raising=False)
    for kind in ("warning", "information", "critical", "question"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            staticmethod(lambda *args, **kwargs: QMessageBox.Yes),
        )
    monkeypatch.setattr(
        QMessageBox, "exec", lambda self, *a, **k: QMessageBox.Yes
    )
    monkeypatch.setattr(QDialog, "exec", lambda self, *a, **k: 0)


def _wait_for_load(app, window):
    """Run the event loop until the window has finished loading."""
    start = time.time()
    while getattr(window, "_loading_in_progress", False):
        if time.time() - start > LOAD_TIMEOUT_S:
            pytest.fail("loading did not finish in 50 s")
        app.processEvents()
        time.sleep(0.02)
    for _ in range(50):
        app.processEvents()


def _delete_window(app, window):
    """Close the window and really delete it, so its shortcuts cannot clash."""
    _close_window(window)
    # Really delete the window now: its application-wide shortcuts would
    # make the shortcuts of the next window ambiguous.
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.mark.gui
def test_loading_3d_without_z_step_asks_then_measures(tmp_path, monkeypatch):
    """Loading 3D data without a Z step asks for it once, then measures the volumes."""
    _never_block(monkeypatch)
    asked = []

    def ask(parent=None):
        asked.append(1)
        return 2.0

    monkeypatch.setattr(z_step_dialog, "ask_z_step", ask)

    from SECQUOIA.gui.loading_pipeline import run_loading

    app = QApplication.instance() or QApplication([])
    window = _build_window(_write_experiment(tmp_path))
    try:
        run_loading(window)
        _wait_for_load(app, window)
        assert len(asked) == 1
        assert window.z_step_um == 2.0
        assert "VolumeMorphologyM1" in window.track_df.columns
        assert window.track_df["label_id_m1"].notna().any()
    finally:
        _delete_window(app, window)


@pytest.mark.gui
def test_an_unmeasured_3d_cache_is_measured_again(tmp_path, monkeypatch):
    """A 3D table saved without measurements is not reused: the load measures again."""
    _never_block(monkeypatch)
    monkeypatch.setenv(zstack.Z_STEP_ENV, "2")

    from SECQUOIA.gui.loading_pipeline import run_loading

    app = QApplication.instance() or QApplication([])
    window = _build_window(_write_experiment(tmp_path))
    try:
        path = track_data._position_csv_path(window, 1, 1, N_TIMES)
        window.track_df.to_csv(path, index=False)
        assert "label_id_m1" not in pd.read_csv(path).columns
        run_loading(window)
        _wait_for_load(app, window)
        assert "VolumeMorphologyM1" in window.track_df.columns
        assert "label_id_m1" in pd.read_csv(path).columns
    finally:
        _delete_window(app, window)
