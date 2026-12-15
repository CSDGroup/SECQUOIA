"""Tests of Module 13, Task 1: MicrometerPerZStep in TATexp.xml.

They need no window: the files are written in ``tmp_path`` in the real
format of YouScope's ``TATexp.xml``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from SECQUOIA.core import tatexp_xml, zstack
from SECQUOIA.core.tatexp_xml import TATParser, ZStepNotSaved, write_z_step
from SECQUOIA.gui.dialogs import z_step_dialog

_BODY = """<TATSettings>
  <PositionCount count="1"/>
  <PositionData>
    <PositionInformation>
      <PosInfoDimension index="0001" comments="A1" posX="0.000000"
                        posY="0.000000" posZ="0.000000" width="-1"
                        height="-1"/>
    </PositionInformation>
  </PositionData>
  <WavelengthCount count="2"/>
  <WavelengthData>
    <WavelengthInformation>
      <WLInfo Name="00" Comment="BF" ImageType="png" width="48" height="48"/>
    </WavelengthInformation>
    <WavelengthInformation>
      <WLInfo Name="01" Comment="GFP" ImageType="png" width="48" height="48"/>
    </WavelengthInformation>
  </WavelengthData>
  <MicrometerPerPixel value="0.500000"/>
{z_line}</TATSettings>
"""


def _tatexp(
    tmp_path, *, newline="\n", comment=False, z_step=None, name="20261214TE01"
):
    """Write ``<name>_TATexp.xml`` in the real format and return its path."""
    z_line = ""
    if z_step is not None:
        z_line = f'  <MicrometerPerZStep value="{z_step}"/>\n'
    text = _BODY.format(z_line=z_line)
    if comment:
        text = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<!-- written by YouScope -->\n" + text
        )
    path = tmp_path / f"{name}_TATexp.xml"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return path


@pytest.mark.parametrize("value", [None, "", "0", "-2", "abc", "inf", "nan"])
def test_a_missing_or_invalid_z_step_reads_as_unknown(tmp_path, value):
    """A missing, empty, zero, negative, non-numeric or infinite value is unknown."""
    path = _tatexp(tmp_path, z_step=value)
    assert TATParser.from_xml(path).um_per_z_step is None


def test_the_z_step_is_read_from_tatexp(tmp_path):
    """TATParser reads MicrometerPerZStep like MicrometerPerPixel."""
    parser = TATParser.from_xml(_tatexp(tmp_path, z_step="2.000000"))
    assert parser.um_per_z_step == 2.0
    assert parser.um_per_px == 0.5


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("comment", [False, True])
def test_writing_inserts_one_line_and_keeps_every_other_byte(
    tmp_path, newline, comment
):
    """Writing adds exactly one line after MicrometerPerPixel, other bytes kept."""
    path = _tatexp(tmp_path, newline=newline, comment=comment)
    before = path.read_bytes()
    write_z_step(path, 2.0)
    after = path.read_bytes()
    b = before.splitlines(keepends=True)
    a = after.splitlines(keepends=True)
    i = next(n for n, line in enumerate(b) if b"MicrometerPerPixel" in line)
    indent = b[i][: len(b[i]) - len(b[i].lstrip())]
    new_line = indent + b'<MicrometerPerZStep value="2.000000"/>'
    assert a == b[: i + 1] + [new_line + newline.encode()] + b[i + 1 :]


def test_writing_again_changes_only_the_value(tmp_path):
    """When the element exists, only its value changes."""
    path = _tatexp(tmp_path, z_step="2.000000")
    before = path.read_bytes().splitlines()
    write_z_step(path, 2.5)
    after = path.read_bytes().splitlines()
    assert len(after) == len(before)
    changed = [(x, y) for x, y in zip(before, after, strict=True) if x != y]
    assert len(changed) == 1
    assert changed[0][1] == changed[0][0].replace(b"2.000000", b"2.500000")


def test_a_file_without_pixel_size_is_not_written(tmp_path):
    """A file without MicrometerPerPixel does not read: ZStepNotSaved, file kept."""
    path = _tatexp(tmp_path)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(x for x in lines if b"PerPixel" not in x))
    before = path.read_bytes()
    with pytest.raises(ZStepNotSaved, match="cannot be read"):
        write_z_step(path, 2.0)
    assert path.read_bytes() == before


def test_a_written_file_reads_back_the_same(tmp_path):
    """A written file has the same pixel size, positions, channels and the new Z step."""
    path = _tatexp(tmp_path)
    before = TATParser.from_xml(path)
    write_z_step(path, 2.0)
    after = TATParser.from_xml(path)
    assert after.um_per_z_step == 2.0
    assert after.um_per_px == before.um_per_px
    assert after.pos_map == before.pos_map
    assert after.wavelengths == before.wavelengths
    assert after.channel_count == before.channel_count


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_an_invalid_value_is_never_written(tmp_path, value):
    """Zero, negative and non-finite values raise ZStepNotSaved, file unchanged."""
    path = _tatexp(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ZStepNotSaved, match="above 0"):
        write_z_step(path, value)
    assert path.read_bytes() == before


def test_a_folder_that_cannot_be_written_leaves_the_file_unchanged(
    tmp_path, monkeypatch
):
    """When the temporary file cannot be created, ZStepNotSaved names the reason."""
    path = _tatexp(tmp_path)
    before = path.read_bytes()

    def refuse(*args, **kwargs):
        raise PermissionError("read-only")

    monkeypatch.setattr(tatexp_xml.tempfile, "NamedTemporaryFile", refuse)
    with pytest.raises(ZStepNotSaved) as error:
        write_z_step(path, 2.0)
    assert "cannot be written" in str(error.value)
    assert path.read_bytes() == before


def test_a_locked_file_leaves_no_temporary_file(tmp_path, monkeypatch):
    """When the file cannot be replaced, the original stays and no .tmp is left."""
    path = _tatexp(tmp_path)
    before = path.read_bytes()

    def locked(*args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(tatexp_xml.os, "replace", locked)
    with pytest.raises(ZStepNotSaved):
        write_z_step(path, 2.0)
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_read_only_file_is_not_written(tmp_path, monkeypatch):
    """A read-only TATexp.xml raises ZStepNotSaved and leaves no .tmp file."""
    import os

    path = _tatexp(tmp_path)
    before = path.read_bytes()
    path.chmod(0o444)
    real_access = os.access

    def access(target, mode, *args, **kwargs):
        if os.fspath(target) == os.fspath(path) and mode == os.W_OK:
            return False
        return real_access(target, mode, *args, **kwargs)

    monkeypatch.setattr(tatexp_xml.os, "access", access)
    try:
        with pytest.raises(ZStepNotSaved, match="read-only"):
            write_z_step(path, 2.0)
        assert path.read_bytes() == before
        assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    finally:
        path.chmod(0o644)


def test_a_failed_cleanup_still_says_why_the_file_was_not_saved(
    tmp_path, monkeypatch
):
    """When the replace and the clean-up both fail, ZStepNotSaved still says the folder cannot be written."""
    path = _tatexp(tmp_path)
    before = path.read_bytes()

    def denied(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(tatexp_xml.os, "replace", denied)
    monkeypatch.setattr(tatexp_xml.os, "remove", denied)
    with pytest.raises(ZStepNotSaved, match="folder cannot be written"):
        write_z_step(path, 2.0)
    assert path.read_bytes() == before


def test_a_failed_check_leaves_the_original_untouched(tmp_path, monkeypatch):
    """When the written file does not read back as expected, nothing changes."""
    path = _tatexp(tmp_path)
    before = path.read_bytes()
    real = TATParser.from_xml

    def altered(file):
        parser = real(file)
        if str(file).endswith(".tmp"):
            parser.um_per_px = 9.9
        return parser

    monkeypatch.setattr(TATParser, "from_xml", staticmethod(altered))
    with pytest.raises(ZStepNotSaved, match="did not read back"):
        write_z_step(path, 2.0)
    assert path.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def _window(tmp_path, *, n_planes=8, name="20261214TE01", z_step=None):
    """A stand-in window with a real TATexp.xml in tmp_path."""
    path = _tatexp(tmp_path, name=name, z_step=z_step)
    return SimpleNamespace(
        z_values=list(range(1, n_planes + 1)),
        xml_path=str(path),
        clt_parser=SimpleNamespace(tat=TATParser.from_xml(path)),
    )


def _fail(*args, **kwargs):
    """Stand-in for a function that must not be called."""
    raise AssertionError("must not be called")


def test_a_typed_z_step_is_written_into_tatexp(tmp_path, monkeypatch, caplog):
    """A Z step typed at load is written into TATexp.xml and used, with one terminal line."""
    asked = []

    def ask(parent=None, file_name=""):
        asked.append(file_name)
        return 2.0

    monkeypatch.setattr(z_step_dialog, "ask_z_step", ask)
    window = _window(tmp_path)
    with caplog.at_level(logging.INFO, logger=z_step_dialog.__name__):
        assert z_step_dialog.ensure_3d_units(window) is True
    assert asked == [Path(window.xml_path).name]
    assert b'<MicrometerPerZStep value="2.000000"/>' in (
        Path(window.xml_path).read_bytes()
    )
    assert zstack.z_step_um(window) == 2.0
    assert "saved in" in caplog.text


def test_a_folder_that_cannot_be_written_keeps_the_value_for_the_session(
    tmp_path, monkeypatch, caplog
):
    """When the file cannot be written, the typed value is used for the session and one message says why."""
    monkeypatch.setattr(
        z_step_dialog, "ask_z_step", lambda parent=None, file_name="": 2.0
    )
    shown = []
    monkeypatch.setattr(
        z_step_dialog.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: shown.append(args)),
    )

    def refuse(*args, **kwargs):
        raise PermissionError("read-only folder")

    monkeypatch.setattr(tatexp_xml.tempfile, "NamedTemporaryFile", refuse)
    window = _window(tmp_path)
    before = Path(window.xml_path).read_bytes()
    with caplog.at_level(logging.WARNING, logger=z_step_dialog.__name__):
        assert z_step_dialog.ensure_3d_units(window) is True
    assert zstack.z_step_um(window) == 2.0
    assert Path(window.xml_path).read_bytes() == before
    assert len(shown) == 1
    assert "could not be saved" in shown[0][2]
    assert "this session only" in caplog.text


def test_2d_data_never_writes_tatexp(tmp_path, monkeypatch):
    """A 2D experiment is never asked and its TATexp.xml is never written."""
    monkeypatch.setattr(z_step_dialog, "ask_z_step", _fail)
    monkeypatch.setattr(z_step_dialog, "write_z_step", _fail)
    window = _window(tmp_path, n_planes=1)
    before = Path(window.xml_path).read_bytes()
    assert z_step_dialog.ensure_3d_units(window) is True
    assert Path(window.xml_path).read_bytes() == before


@pytest.mark.gui
def test_loading_3d_asks_once_writes_the_file_and_asks_nothing_next_time(
    tmp_path, monkeypatch
):
    """Loading a 3D experiment without a Z step asks once and writes the file; loading it again asks nothing."""
    from qtpy.QtWidgets import QApplication
    from test_3d_end_to_end import EXP, _build_window, _write_experiment
    from test_3d_z_step_prompt import (
        _delete_window,
        _never_block,
        _wait_for_load,
    )

    from SECQUOIA.gui.loading_pipeline import run_loading

    _never_block(monkeypatch)
    asked = []

    def ask(parent=None, file_name=""):
        asked.append(file_name)
        return 2.0

    monkeypatch.setattr(z_step_dialog, "ask_z_step", ask)
    app = QApplication.instance() or QApplication([])
    experiment = _write_experiment(tmp_path)
    tatexp = experiment / f"{EXP}_TATexp.xml"
    window = _build_window(experiment)
    try:
        run_loading(window)
        _wait_for_load(app, window)
        assert asked == [tatexp.name]
        assert b'<MicrometerPerZStep value="2.000000"/>' in tatexp.read_bytes()
        assert "VolumeMorphologyM1" in window.track_df.columns
    finally:
        _delete_window(app, window)

    monkeypatch.setattr(z_step_dialog, "ask_z_step", _fail)
    window = _build_window(experiment)
    try:
        run_loading(window)
        _wait_for_load(app, window)
        assert zstack.z_step_um(window) == 2.0
        assert "VolumeMorphologyM1" in window.track_df.columns
    finally:
        _delete_window(app, window)


def _load_3d_window(tmp_path, monkeypatch):
    """Load the end-to-end 3D experiment with Z step 2.0; return the window
    and the path of its TATexp.xml."""
    from qtpy.QtWidgets import QApplication
    from test_3d_end_to_end import EXP, _build_window, _write_experiment
    from test_3d_z_step_prompt import _never_block, _wait_for_load

    from SECQUOIA.gui.loading_pipeline import run_loading

    _never_block(monkeypatch)
    monkeypatch.setattr(z_step_dialog, "ask_z_step", lambda *a, **k: 2.0)
    app = QApplication.instance() or QApplication([])
    experiment = _write_experiment(tmp_path)
    window = _build_window(experiment)
    run_loading(window)
    _wait_for_load(app, window)
    return app, window, experiment / f"{EXP}_TATexp.xml"


def _volumes(window):
    """The positive VolumeMorphologyM1 values of the window's table, sorted."""
    column = window.track_df["VolumeMorphologyM1"]
    return column[column > 0].sort_values().reset_index(drop=True)


def _patch_new_z_step(monkeypatch, answer):
    """Make "Change Z step" get ``answer`` instead of opening the window."""
    from SECQUOIA.gui import loading_pipeline

    def ask(parent, file_name, current):
        return answer

    monkeypatch.setattr(z_step_dialog, "ask_new_z_step", ask)
    monkeypatch.setattr(loading_pipeline, "ask_new_z_step", ask)


@pytest.mark.gui
def test_the_menu_entry_is_enabled_for_3d_only(monkeypatch):
    """The "Change Z step" entry is disabled for 2D data and enabled for 3D data."""
    from qtpy.QtWidgets import QApplication, QMenuBar
    from test_3d_z_step_prompt import _delete_window, _never_block

    from SECQUOIA.gui.main_window.main_window import MainWindow

    _never_block(monkeypatch)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    for _ in range(20):  # let the window's deferred start-up step run
        app.processEvents()
    try:
        window.clt_parser = SimpleNamespace(
            tat=SimpleNamespace(um_per_z_step=2.0)
        )
        window.z_values = [1]
        window._update_z_step_action()
        assert not window.action_z_step.isEnabled()
        window.z_values = list(range(1, 9))
        window._update_z_step_action()
        assert window.action_z_step.isEnabled()
        assert window.action_z_step.text() == "Change Z step"
        menu_bar = window.findChildren(QMenuBar)[0]
        for menu_action in menu_bar.actions():
            if menu_action.text().replace("&", "") == "File":
                texts = [a.text() for a in menu_action.menu().actions()]
                break
        index = texts.index("Open a Project (Ctrl+O)")
        assert texts[index + 1] == "Change Z step"
    finally:
        _delete_window(app, window)


@pytest.mark.gui
def test_a_new_z_step_rewrites_the_file_and_scales_the_volumes(
    tmp_path, monkeypatch
):
    """Choosing "Change Z step" with 2.5 instead of 2 rewrites the file and measures again: volumes × 1.25."""
    from test_3d_z_step_prompt import _delete_window, _wait_for_load

    from SECQUOIA.gui.loading_pipeline import change_z_step

    app, window, tatexp = _load_3d_window(tmp_path, monkeypatch)
    try:
        before = _volumes(window).copy()
        assert len(before) > 0
        _patch_new_z_step(monkeypatch, 2.5)
        change_z_step(window)
        _wait_for_load(app, window)
        assert b'<MicrometerPerZStep value="2.500000"/>' in tatexp.read_bytes()
        assert zstack.z_step_um(window) == 2.5
        after = _volumes(window)
        # A gap row has volume 0 after a normal load and NaN after
        # run_all_positions (existing difference, not changed by Module 13).
        assert len(after) == len(before)
        assert list(after) == pytest.approx(list(before * 1.25))
    finally:
        _delete_window(app, window)


@pytest.mark.gui
def test_cancel_in_z_step_changes_nothing(tmp_path, monkeypatch):
    """Cancel in "Change Z step" leaves the file, the Z step and the measurements unchanged."""
    from test_3d_z_step_prompt import _delete_window

    from SECQUOIA.gui import loading_pipeline
    from SECQUOIA.gui.loading_pipeline import change_z_step

    app, window, tatexp = _load_3d_window(tmp_path, monkeypatch)
    try:
        bytes_before = tatexp.read_bytes()
        volumes_before = _volumes(window).copy()
        _patch_new_z_step(monkeypatch, None)
        monkeypatch.setattr(loading_pipeline, "run_all_positions", _fail)
        change_z_step(window)
        assert tatexp.read_bytes() == bytes_before
        assert zstack.z_step_um(window) == 2.0
        assert list(_volumes(window)) == list(volumes_before)
    finally:
        _delete_window(app, window)


def test_change_z_step_needs_a_tatexp_and_a_known_z_step(monkeypatch):
    """The "Change Z step" entry is unavailable for 3D data without a TATexp file or without a known Z step, and during a load."""
    from SECQUOIA.gui import loading_pipeline

    def window(tat, **extra):
        return SimpleNamespace(
            z_values=list(range(1, 9)),
            clt_parser=SimpleNamespace(tat=tat),
            xml_path="X_TATexp.xml",
            **extra,
        )

    good = SimpleNamespace(um_per_z_step=2.0, um_per_px=0.5)
    assert loading_pipeline.can_change_z_step(window(good))
    assert not loading_pipeline.can_change_z_step(window(None))
    no_z = SimpleNamespace(um_per_z_step=None, um_per_px=0.5)
    assert not loading_pipeline.can_change_z_step(window(no_z))
    assert not loading_pipeline.can_change_z_step(
        window(good, _loading_in_progress=True)
    )

    def fail(*args, **kwargs):
        raise AssertionError("must not be called")

    for name in ("ask_new_z_step", "save_z_step", "run_all_positions"):
        monkeypatch.setattr(loading_pipeline, name, fail)
    loading_pipeline.change_z_step(window(None))
    loading_pipeline.change_z_step(window(good, _loading_in_progress=True))


def test_the_z_step_cannot_change_during_a_switch_or_another_change():
    """The change is unavailable while a position switch or another change runs."""
    from SECQUOIA.gui import loading_pipeline

    window = SimpleNamespace(
        z_values=list(range(1, 9)),
        clt_parser=SimpleNamespace(
            tat=SimpleNamespace(um_per_z_step=2.0, um_per_px=0.5)
        ),
        xml_path="X_TATexp.xml",
    )
    assert loading_pipeline.can_change_z_step(window)
    window._switching_position = True
    assert not loading_pipeline.can_change_z_step(window)
    window._switching_position = False
    window._z_step_change_in_progress = True
    assert not loading_pipeline.can_change_z_step(window)


@pytest.mark.gui
def test_changing_the_z_step_saves_mask_corrections_before_measuring_again(
    tmp_path, monkeypatch
):
    """Choosing "Change Z step" saves the masks and the table, then measures, and blocks a second change meanwhile."""
    from test_3d_z_step_prompt import _delete_window

    from SECQUOIA.gui import loading_pipeline

    app, window, _tatexp_path = _load_3d_window(tmp_path, monkeypatch)
    try:
        order = []
        allowed = []
        monkeypatch.setattr(
            loading_pipeline,
            "save_masks_incremental",
            lambda mw: order.append("masks"),
        )
        monkeypatch.setattr(
            loading_pipeline, "save_track_df", lambda mw: order.append("table")
        )

        def measure(mw):
            order.append("measure")
            allowed.append(loading_pipeline.can_change_z_step(mw))

        monkeypatch.setattr(loading_pipeline, "run_all_positions", measure)
        _patch_new_z_step(monkeypatch, 2.5)
        loading_pipeline.change_z_step(window)
        assert order == ["masks", "table", "measure"]
        assert allowed == [False]
        assert window._z_step_change_in_progress is False
    finally:
        _delete_window(app, window)
