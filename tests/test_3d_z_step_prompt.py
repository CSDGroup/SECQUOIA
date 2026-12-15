"""Follow-up: SECQUOIA asks for the Z step when 3D data is loaded without it.

Window tests build the real ``ZStepDialog`` offscreen and only ever call
``show()``, never ``exec()``, so no test can block on a modal window. The
real-window load patches ``ask_z_step`` to stand in for the user.
"""

import logging
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDialog, QMessageBox
from test_3d_end_to_end import (
    EXP,
    LOAD_TIMEOUT_S,
    N_TIMES,
    _build_window,
    _close_window,
    _write_experiment,
)
from test_3d_tatexp_z_step import _tatexp

from SECQUOIA.core import zstack
from SECQUOIA.core.tatexp_xml import TATParser, write_z_step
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


def _fake_window(tmp_path, um_per_px=0.325, n_planes=8, name="20261214TE01"):
    """A stand-in window with a real TATexp.xml (no Z step) in tmp_path."""
    path = _tatexp(tmp_path, name=name)
    tat = TATParser.from_xml(path)
    tat.um_per_px = um_per_px
    return SimpleNamespace(
        z_values=list(range(1, n_planes + 1)),
        xml_path=str(path),
        clt_parser=SimpleNamespace(tat=tat),
    )


@pytest.fixture
def calls(monkeypatch):
    """Patch the window and the warning to record their calls; typed value 2.5."""
    record = SimpleNamespace(ask=0, warn=[], value=2.5)

    def ask(parent=None, file_name=""):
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


def test_a_typed_z_step_is_used(calls, caplog, tmp_path):
    """A Z step typed in the window is used by zstack, saved in the file and logged."""
    window = _fake_window(tmp_path)
    with caplog.at_level(logging.INFO):
        assert ensure_3d_units(window) is True
    assert zstack.z_step_um(window) == 2.5
    assert TATParser.from_xml(window.xml_path).um_per_z_step == 2.5
    assert calls.warn == []
    assert "saved in" in caplog.text


def test_no_window_for_2d_data(calls, tmp_path):
    """A 2D experiment is never asked for a Z step."""
    assert ensure_3d_units(_fake_window(tmp_path, n_planes=1)) is True
    assert calls.ask == 0


def test_a_missing_pixel_size_is_named_once(calls, tmp_path):
    """Without a pixel size, one warning names MicrometerPerPixel, even over several calls."""
    window = _fake_window(tmp_path, um_per_px=None)
    calls.value = 2.0
    assert ensure_3d_units(window) is False
    assert ensure_3d_units(window) is False
    assert calls.ask == 1
    assert len(calls.warn) == 1
    assert "MicrometerPerPixel in TATexp.xml" in calls.warn[0][2]


def test_another_experiment_uses_its_own_file(calls, tmp_path):
    """A Z step typed for one experiment is not reused for another, whose file has none, and is not asked again for the first."""
    window = _fake_window(tmp_path, name="20261214TEA")
    xml_a, tat_a = window.xml_path, window.clt_parser
    calls.value = 2.0
    assert ensure_3d_units(window) is True
    assert ensure_3d_units(window) is True
    assert calls.ask == 1
    other = _fake_window(tmp_path, name="20261214TEB")
    window.xml_path, window.clt_parser = other.xml_path, other.clt_parser
    assert ensure_3d_units(window) is True
    assert calls.ask == 2
    window.xml_path = xml_a
    window.clt_parser = SimpleNamespace(tat=TATParser.from_xml(xml_a))
    assert tat_a is not window.clt_parser.tat
    assert ensure_3d_units(window) is True
    assert calls.ask == 2


def test_a_zero_answer_is_not_stored(calls, tmp_path):
    """A window that ends without a value above 0 leaves the Z step unset and the file unchanged."""
    window = _fake_window(tmp_path)
    calls.value = 0.0
    ensure_3d_units(window)
    assert TATParser.from_xml(window.xml_path).um_per_z_step is None
    assert zstack.z_step_um(window) is None


def test_a_new_experiment_forgets_the_pixel_size_warning():
    """Loading another experiment clears the warning flag."""
    from SECQUOIA.gui.loading.load_data.load_data_reset import (
        _reset_loaded_experiment,
    )

    window = SimpleNamespace(_3d_units_warned=True)
    _reset_loaded_experiment(window)
    assert window._3d_units_warned is False


def _never_block(monkeypatch):
    """Make every message box and modal dialog return at once, so no test blocks."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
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

    def ask(parent=None, file_name=""):
        asked.append(1)
        return 2.0

    monkeypatch.setattr(z_step_dialog, "ask_z_step", ask)

    from SECQUOIA.gui.loading_pipeline import run_loading

    app = QApplication.instance() or QApplication([])
    experiment = _write_experiment(tmp_path)
    window = _build_window(experiment)
    try:
        run_loading(window)
        _wait_for_load(app, window)
        assert len(asked) == 1
        assert zstack.z_step_um(window) == 2.0
        assert b'<MicrometerPerZStep value="2.000000"/>' in (
            Path(window.xml_path).read_bytes()
        )
        assert "VolumeMorphologyM1" in window.track_df.columns
        assert window.track_df["label_id_m1"].notna().any()
    finally:
        _delete_window(app, window)


@pytest.mark.gui
def test_an_unmeasured_3d_cache_is_measured_again(tmp_path, monkeypatch):
    """A 3D table saved without measurements is not reused: the load measures again."""
    _never_block(monkeypatch)

    from SECQUOIA.gui.loading_pipeline import run_loading

    app = QApplication.instance() or QApplication([])
    experiment = _write_experiment(tmp_path)
    write_z_step(experiment / f"{EXP}_TATexp.xml", 2.0)
    window = _build_window(experiment)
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


@pytest.mark.gui
def test_the_change_window_starts_at_the_current_value_and_can_be_cancelled(
    qapp,
):
    """The change window shows the current value, has Cancel, and Escape closes it as rejected."""
    d = ZStepDialog(current=2.0, file_name="X_TATexp.xml")
    try:
        d.show()
        assert d.spin.value() == 2.0
        assert d.cancel_button is not None
        assert d.windowFlags() & Qt.WindowCloseButtonHint
        QTest.keyClick(d, Qt.Key_Escape)
        assert not d.isVisible()
        assert d.result() == QDialog.Rejected
    finally:
        d.hide()
        d.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
