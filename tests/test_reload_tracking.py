"""Tests for reloading the tracking of one position."""

from __future__ import annotations

from collections import deque

import pandas as pd
import pytest
from qtpy.QtCore import QTimer
from test_track_loaders import (
    DIVIDING_RES_TRACK,
    fake_track,
    ultrack_frame,
    write_ctc_folder,
    write_ultrack_folder,
)

from SECQUOIA.core.tracking import track_data
from SECQUOIA.core.tracking.clt_io import CLTParser
from SECQUOIA.core.tracking.track_data import (
    DuplicateTrackingError,
    _load_tracking_data,
    load_position_tracking,
)
from SECQUOIA.gui import position_navigation as nav
from SECQUOIA.utils.timing import rebase_df_to_t_range

EXP = "250615MA40"


def clt_frame(position: int, cell: int, n_frames: int = 4) -> pd.DataFrame:
    """One undivided cell of `position` over `n_frames` frames."""
    return pd.DataFrame(
        {
            "Identification": [f"{EXP}-p{position:04d}-{cell:03d}"] * n_frames,
            "TrackNumber": [1] * n_frames,
            "t": list(range(n_frames)),
            "Position": [position] * n_frames,
            "XMorphology": [10.0 * cell + t for t in range(n_frames)],
            "YMorphology": [20.0] * n_frames,
            "Cellfate": ["Healthy"] * n_frames,
        }
    )


def write_clt(folder, position: int, cell: int, name=None, n_frames=4):
    """Write one cell as ``<EXP>_p<pos>-<cell>.clt`` (or `name`)."""
    folder.mkdir(parents=True, exist_ok=True)
    name = name or f"{EXP}_p{position:04d}-{cell:03d}.clt"
    df = clt_frame(position, cell, n_frames)
    (folder / name).write_text(CLTParser()._new_clt_text(df, "tester"))
    return folder / name


def window(fake_main_window, root, fmt="tTt", **attrs):
    return fake_main_window(
        tracking_format=fmt,
        tracking_path=str(root),
        xml_path=None,
        cp_tracking=False,
        experiment_name=EXP,
        **attrs,
    )


# Matching a .clt file to its position
class TestCellNumber:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (f"{EXP}_p0012-003.clt", 3),
            (f"{EXP}-p0012-003.clt", 3),
            (f"{EXP}_p0012-003MA.clt", 3),
            (f"{EXP}_p0012-003 copy.clt", 3),
            (f"{EXP}_p0012-003 (1).clt", 3),
            ("p12-7.clt", 7),
        ],
    )
    def test_reads_the_cell_number_of_the_position(self, name, expected):
        assert CLTParser.cell_number(name, 12) == expected

    @pytest.mark.parametrize(
        "name",
        [
            f"{EXP}_p0112-003.clt",
            f"{EXP}_p0120-003.clt",
            f"{EXP}_p0001-003.clt",
            "exp12-p0003-001.clt",
        ],
    )
    def test_ignores_files_of_other_positions(self, name):
        assert CLTParser.cell_number(name, 12) is None


class TestLoadPositionTrackingTtt:
    def test_reads_only_the_files_of_the_position(
        self, tmp_path, fake_main_window
    ):
        write_clt(tmp_path, 2, 1)
        write_clt(tmp_path, 2, 2)
        write_clt(tmp_path, 3, 1)
        mw = window(fake_main_window, tmp_path)

        df = load_position_tracking(mw, 2)

        assert df["Position"].unique().tolist() == [2]
        assert sorted(df["Identification"].unique()) == [
            f"{EXP}-p0002-001",
            f"{EXP}-p0002-002",
        ]
        assert df["TrackNumber"].dtype == float

    def test_matches_the_first_load(self, tmp_path, fake_main_window):
        write_clt(tmp_path, 2, 1)
        write_clt(tmp_path, 3, 1)
        mw = window(fake_main_window, tmp_path)
        _load_tracking_data(mw)
        first = mw.track_df[mw.track_df["Position"] == 2]

        again = load_position_tracking(mw, 2)

        pd.testing.assert_frame_equal(
            first.reset_index(drop=True), again.reset_index(drop=True)
        )

    @pytest.mark.parametrize(
        "second_name",
        [
            f"{EXP}_p0002-001MA.clt",
            f"{EXP}_p0002-001 copy.clt",
            f"{EXP}_p0002-001 (1).clt",
        ],
    )
    def test_refuses_two_files_for_one_cell(
        self, tmp_path, fake_main_window, second_name
    ):
        write_clt(tmp_path, 2, 1)
        write_clt(tmp_path, 2, 1, name=second_name)
        mw = window(fake_main_window, tmp_path)

        with pytest.raises(DuplicateTrackingError) as err:
            load_position_tracking(mw, 2)

        assert err.value.groups == [
            sorted([f"{EXP}_p0002-001.clt", second_name])
        ]

    def test_refuses_the_same_file_name_in_two_folders(
        self, tmp_path, fake_main_window
    ):
        write_clt(tmp_path / "old", 2, 1)
        write_clt(tmp_path / "new", 2, 1)
        mw = window(fake_main_window, tmp_path)

        with pytest.raises(DuplicateTrackingError, match="old"):
            load_position_tracking(mw, 2)

    def test_a_duplicate_of_another_position_does_not_matter(
        self, tmp_path, fake_main_window
    ):
        write_clt(tmp_path, 2, 1)
        write_clt(tmp_path, 3, 1)
        write_clt(tmp_path, 3, 1, name=f"{EXP}_p0003-001MA.clt")
        mw = window(fake_main_window, tmp_path)

        assert not load_position_tracking(mw, 2).empty

    def test_no_files_for_the_position_gives_nothing(
        self, tmp_path, fake_main_window
    ):
        write_clt(tmp_path, 3, 1)
        mw = window(fake_main_window, tmp_path)

        assert load_position_tracking(mw, 2).empty

    @pytest.mark.parametrize("text", ["", "not a clt", "%% TrackingData"])
    def test_refuses_a_file_without_tracking_points(
        self, tmp_path, fake_main_window, text
    ):
        write_clt(tmp_path, 2, 1)
        tmp_path.joinpath(f"{EXP}_p0002-002.clt").write_text(text)
        mw = window(fake_main_window, tmp_path)

        with pytest.raises(ValueError, match="p0002-002.clt"):
            load_position_tracking(mw, 2)

    def test_ignores_macos_resource_files(self, tmp_path, fake_main_window):
        write_clt(tmp_path, 2, 1)
        tmp_path.joinpath(f"._{EXP}_p0002-001.clt").write_bytes(b"\x00\x05")
        mw = window(fake_main_window, tmp_path)

        assert len(load_position_tracking(mw, 2)) == 4


class TestLoadPositionTrackingFolders:
    def test_ctc_reads_only_the_position_folder(
        self, tmp_path, fake_main_window
    ):
        write_ctc_folder(tmp_path / "exp_p2", DIVIDING_RES_TRACK)
        write_ctc_folder(tmp_path / "exp_p3", "1 0 5 0\n")
        mw = window(fake_main_window, tmp_path, fmt="CTC")

        df = load_position_tracking(mw, 2)

        assert df["Position"].unique().tolist() == [2]
        assert len(df) == 9
        assert {"XMorphology", "YMorphology", "Identification"} <= set(
            df.columns
        )
        assert df["Identification"].iloc[0] == f"{EXP}-p0002-001"

    def test_ctc_matches_the_first_load(self, tmp_path, fake_main_window):
        write_ctc_folder(tmp_path / "exp_p2", DIVIDING_RES_TRACK)
        write_ctc_folder(tmp_path / "exp_p3", DIVIDING_RES_TRACK)
        mw = window(fake_main_window, tmp_path, fmt="CTC")
        _load_tracking_data(mw)
        first = mw.track_df[mw.track_df["Position"] == 2]

        again = load_position_tracking(mw, 2)

        pd.testing.assert_frame_equal(
            first.reset_index(drop=True), again.reset_index(drop=True)
        )

    def test_refuses_two_folders_for_one_position(
        self, tmp_path, fake_main_window
    ):
        write_ctc_folder(tmp_path / "exp_p2", DIVIDING_RES_TRACK)
        write_ctc_folder(tmp_path / "exp_p0002", DIVIDING_RES_TRACK)
        mw = window(fake_main_window, tmp_path, fmt="CTC")

        with pytest.raises(DuplicateTrackingError) as err:
            load_position_tracking(mw, 2)

        assert err.value.groups == [["exp_p0002", "exp_p2"]]

    def test_ctc_without_masks_raises_a_file_error(
        self, tmp_path, fake_main_window
    ):
        folder = tmp_path / "exp_p2"
        folder.mkdir()
        (folder / "res_track.txt").write_text(DIVIDING_RES_TRACK)
        mw = window(fake_main_window, tmp_path, fmt="CTC")

        with pytest.raises(OSError, match="mask"):
            load_position_tracking(mw, 2)

    def test_missing_position_folder_gives_nothing(
        self, tmp_path, fake_main_window
    ):
        write_ctc_folder(tmp_path / "exp_p3", DIVIDING_RES_TRACK)
        mw = window(fake_main_window, tmp_path, fmt="CTC")

        assert load_position_tracking(mw, 2).empty

    def test_ultrack(self, tmp_path, fake_main_window):
        write_ultrack_folder(tmp_path / "exp_p2", ultrack_frame())
        mw = window(fake_main_window, tmp_path, fmt="Ultrack")

        df = load_position_tracking(mw, 2)

        assert df["Position"].unique().tolist() == [2]
        assert sorted(df["TrackNumber"].unique()) == [1.0, 2.0, 3.0]

    def test_ultrack_folder_without_csv_gives_nothing(
        self, tmp_path, fake_main_window
    ):
        (tmp_path / "exp_p2").mkdir()
        mw = window(fake_main_window, tmp_path, fmt="Ultrack")

        assert load_position_tracking(mw, 2).empty

    def test_btrack(self, tmp_path, fake_main_window, monkeypatch):
        (tmp_path / "exp_p2").mkdir()
        btrack_lineage = [
            fake_track(1, range(3), root=1, children=[2, 3], is_root=True),
            fake_track(2, range(3, 6), root=1),
            fake_track(3, range(3, 6), root=1),
        ]
        monkeypatch.setattr(
            track_data,
            "load_tracks_from_folder",
            lambda folder, obj_type: btrack_lineage,
        )
        mw = window(fake_main_window, tmp_path, fmt="btrack")

        df = load_position_tracking(mw, 2)

        assert df["Position"].unique().tolist() == [2]
        assert sorted(df["TrackNumber"].unique()) == [1.0, 2.0, 3.0]

    def test_unknown_format_raises(self, tmp_path, fake_main_window):
        mw = window(fake_main_window, tmp_path, fmt="Other")

        with pytest.raises(ValueError, match="Unsupported"):
            load_position_tracking(mw, 2)


def test_rebase_df_to_t_range_keeps_and_shifts_the_selected_frames():
    df = pd.DataFrame({"t": [0, 1, 2, 3, 4]})  # files 1..5

    out = rebase_df_to_t_range(df, 2, 4)

    assert out["t"].tolist() == [0, 1, 2]


@pytest.fixture
def reload_env(tmp_path, fake_main_window_widget, monkeypatch):
    """A loaded Ultrack experiment at p0002 with the GUI steps faked."""
    calls = {"messages": [], "saved": 0, "disk": 0, "refreshed": 0}

    old = pd.DataFrame(
        {
            "Identification": ["old-2"] * 2 + ["old-3"] * 2,
            "Position": [2, 2, 3, 3],
            "t": [0, 1, 0, 1],
            "TrackNumber": [1.0] * 4,
            "XMorphology": [1.0] * 4,
            "YMorphology": [1.0] * 4,
            "Intensity": [5.0] * 4,
        }
    )
    write_ultrack_folder(tmp_path / "exp_p2", ultrack_frame())

    def fake_quantify(main_window, progress_cb=None):
        calls["busy_while_measuring"] = main_window._loading_in_progress
        df = main_window.track_df
        df.loc[df["Position"] == 2, "Intensity"] = 9.0
        progress_cb(1.0, "measured")

    def on_save_clicked():
        calls["saved"] += 1

    mw = fake_main_window_widget(
        tracking_format="Ultrack",
        tracking_path=str(tmp_path),
        experiment_name=EXP,
        current_position_number=2,
        time_min_selected=1,
        time_max_selected=100,
        track_df=old,
        _tracking_undo_stack=deque([old.copy()]),
        _tracking_redo_stack=deque([old.copy()]),
        on_save_clicked=on_save_clicked,
    )
    monkeypatch.setattr(nav, "_confirm_reload", lambda mw, tag: True)
    monkeypatch.setattr(
        nav,
        "_show_reload_message",
        lambda mw, icon, title, text, info: calls["messages"].append(
            (title, info)
        ),
    )
    monkeypatch.setattr(nav, "quantify", fake_quantify)
    monkeypatch.setattr(nav, "apply_derived_features", lambda mw: None)
    monkeypatch.setattr(
        nav, "_apply_import_realtime_to_track_df", lambda mw: None
    )
    monkeypatch.setattr(
        nav,
        "_refresh_position_view",
        lambda mw: calls.__setitem__("refreshed", calls["refreshed"] + 1),
    )
    monkeypatch.setattr(
        nav,
        "save_track_df",
        lambda mw: calls.__setitem__("disk", calls["disk"] + 1),
    )
    return mw, old, calls


def test_reload_replaces_only_the_current_position(reload_env):
    mw, old, calls = reload_env

    nav.reload_position_tracking(mw)

    df = mw.track_df
    assert sorted(df.loc[df["Position"] == 2, "TrackNumber"].unique()) == [
        1.0,
        2.0,
        3.0,
    ]
    assert (df.loc[df["Position"] == 2, "Intensity"] == 9.0).all()
    pd.testing.assert_frame_equal(
        df.loc[df["Position"] == 3, old.columns].reset_index(drop=True),
        old[old["Position"] == 3].reset_index(drop=True),
    )
    assert calls["saved"] == 1
    assert calls["refreshed"] == 1
    assert calls["messages"] == []


def test_reload_clears_undo_and_redo(reload_env):
    mw, _old, _calls = reload_env

    nav.reload_position_tracking(mw)

    assert not mw._tracking_undo_stack
    assert not mw._tracking_redo_stack


def test_reload_blocks_autosave_while_measuring_and_releases_after(
    reload_env,
):
    mw, _old, calls = reload_env

    nav.reload_position_tracking(mw)

    assert calls["busy_while_measuring"] is True
    assert mw._loading_in_progress is False


def test_reload_rebases_time_to_the_selected_range(reload_env):
    mw, _old, _calls = reload_env
    mw.time_min_selected = 3  # frames t=2..5 become 0..3

    nav.reload_position_tracking(mw)

    df = mw.track_df
    assert sorted(df.loc[df["Position"] == 2, "t"].unique()) == [0, 1, 2, 3]


def test_cancel_changes_nothing(reload_env, monkeypatch):
    mw, old, calls = reload_env
    monkeypatch.setattr(nav, "_confirm_reload", lambda mw, tag: False)

    nav.reload_position_tracking(mw)

    assert mw.track_df is old
    assert len(mw._tracking_undo_stack) == 1
    assert calls["saved"] == 0


@pytest.mark.parametrize(
    "flag", ["_loading_in_progress", "_updating_images", "_switching_position"]
)
def test_does_nothing_while_a_position_is_loading(
    reload_env, monkeypatch, flag
):
    mw, old, calls = reload_env
    setattr(mw, flag, True)
    monkeypatch.setattr(
        nav, "_confirm_reload", lambda mw, tag: pytest.fail("asked")
    )

    nav.reload_position_tracking(mw)

    assert mw.track_df is old
    assert calls["messages"] == []


def test_does_nothing_without_a_loaded_position(reload_env, monkeypatch):
    mw, old, _calls = reload_env
    mw.current_position_number = None
    monkeypatch.setattr(
        nav, "_confirm_reload", lambda mw, tag: pytest.fail("asked")
    )

    nav.reload_position_tracking(mw)

    assert mw.track_df is old


def _assert_kept(mw, old, calls, title):
    assert mw.track_df is old
    assert [m[0] for m in calls["messages"]] == [title]
    assert calls["saved"] == 0
    assert len(mw._tracking_undo_stack) == 1
    assert mw._loading_in_progress is False


def test_missing_tracking_keeps_the_data(reload_env, tmp_path):
    mw, old, calls = reload_env
    (tmp_path / "exp_p2" / "tracks.csv").unlink()

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "No tracking found")


def test_points_outside_the_time_range_count_as_missing(reload_env):
    mw, old, calls = reload_env
    mw.time_min_selected = mw.time_max_selected = 50

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "No tracking found")


def test_a_broken_file_keeps_the_data_and_names_the_problem(
    reload_env, tmp_path
):
    mw, old, calls = reload_env
    mw.tracking_format = "CTC"

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "No tracking found")
    assert "res_track" in calls["messages"][0][1]


def test_a_broken_clt_next_to_good_ones_keeps_the_data(reload_env, tmp_path):
    mw, old, calls = reload_env
    clt_root = tmp_path / "clt"
    write_clt(clt_root, 2, 1)
    (clt_root / f"{EXP}_p0002-002.clt").write_text("")  # broken copy
    mw.tracking_format = "tTt"
    mw.tracking_path = str(clt_root)
    mw.xml_path = None
    mw.tracking_units = "LocalPixel"
    mw.cp_tracking = False

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "No tracking found")
    assert "p0002-002.clt" in calls["messages"][0][1]


def test_duplicate_folders_keep_the_data_and_list_them(reload_env, tmp_path):
    mw, old, calls = reload_env
    write_ultrack_folder(tmp_path / "exp_p0002", ultrack_frame())

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "Duplicate trees")
    assert "exp_p0002, exp_p2" in calls["messages"][0][1]


def test_a_failed_measurement_restores_the_old_data(reload_env, monkeypatch):
    mw, old, calls = reload_env

    def broken_quantify(main_window, progress_cb=None):
        main_window.track_df = main_window.track_df.iloc[:1]
        raise ValueError("boom")

    monkeypatch.setattr(nav, "quantify", broken_quantify)

    nav.reload_position_tracking(mw)

    _assert_kept(mw, old, calls, "Couldn't measure p0002")
    assert calls["disk"] == 1  # the old rows are written back
    assert calls["refreshed"] == 1


def test_a_failed_save_keeps_the_new_data(reload_env):
    mw, _old, calls = reload_env

    def failing_save():
        raise OSError("disk full")

    mw.on_save_clicked = failing_save

    nav.reload_position_tracking(mw)

    df = mw.track_df
    assert (df.loc[df["Position"] == 2, "Intensity"] == 9.0).all()
    assert calls["messages"] == []
    assert mw._loading_in_progress is False


@pytest.mark.parametrize("damaged", [False, True])
def test_ttt_reload_in_micrometres_without_tat_is_refused(
    reload_env, tmp_path, damaged
):
    """Else the micrometres would be read as pixels."""
    mw, old, calls = reload_env
    clt_root = tmp_path / "clt"
    write_clt(clt_root, 2, 1)
    mw.tracking_format = "tTt"
    mw.tracking_path = str(clt_root)
    mw.xml_path = str(tmp_path / "gone_TATexp.xml")
    if damaged:
        (tmp_path / "gone_TATexp.xml").write_text("<TATSet")
    mw.tracking_units = "GlobalMicroMeter"

    nav.reload_position_tracking(mw)

    assert mw.track_df is old
    assert [title for title, _ in calls["messages"]] == [
        "TATexp.xml missing or unreadable"
    ]


def test_ttt_reload_lets_save_find_a_newly_added_cell_file(
    reload_env, tmp_path
):
    mw, _old, _calls = reload_env
    clt_root = tmp_path / "clt"
    write_clt(clt_root, 2, 1)
    parser = CLTParser(local_pixel_units="LocalPixel")
    parser.load_folder(str(clt_root), "", False, dry_run=True)
    write_clt(clt_root, 2, 2)  # the user adds a new cell file
    mw.tracking_format = "tTt"
    mw.tracking_path = str(clt_root)
    mw.xml_path = None
    mw.tracking_units = "LocalPixel"
    mw.cp_tracking = False
    mw.clt_parser = parser

    nav.reload_position_tracking(mw)

    assert f"{EXP}_p0002-002" in parser.clt_paths_by_ident
    assert sorted(
        mw.track_df.loc[mw.track_df["Position"] == 2, "Identification"]
        .unique()
        .tolist()
    ) == [f"{EXP}-p0002-001", f"{EXP}-p0002-002"]


def test_menu_entry_names_the_current_position(qtbot):
    from qtpy.QtWidgets import QAction

    from SECQUOIA.gui.main_window.window_lifecycle import WindowLifecycle

    host = type("Host", (), {})()
    host.action_reload_tracking = QAction()
    host.current_position_number = 12
    WindowLifecycle._update_reload_tracking_text(host)
    assert host.action_reload_tracking.text() == (
        "Reload tracking for p0012 (Ctrl+Shift+U)"
    )

    host.current_position_number = None
    WindowLifecycle._update_reload_tracking_text(host)
    assert "this position" in host.action_reload_tracking.text()


def test_ttt_reload_drops_a_cell_whose_file_was_deleted(reload_env, tmp_path):
    mw, _old, calls = reload_env
    clt_root = tmp_path / "clt"
    write_clt(clt_root, 2, 1)
    write_clt(clt_root, 2, 2)
    mw.tracking_format = "tTt"
    mw.tracking_path = str(clt_root)
    mw.xml_path = None
    mw.tracking_units = "LocalPixel"
    mw.cp_tracking = False
    (clt_root / f"{EXP}_p0002-002.clt").unlink()

    nav.reload_position_tracking(mw)

    pos2 = mw.track_df[mw.track_df["Position"] == 2]
    assert pos2["Identification"].unique().tolist() == [f"{EXP}-p0002-001"]
    assert calls["messages"] == []


def test_no_shortcut_is_registered_twice():
    """Qt runs neither of two shortcuts on the same key."""
    import ast
    import inspect

    from SECQUOIA.gui.main_window import key_bindings

    keys = []
    for node in ast.walk(ast.parse(inspect.getsource(key_bindings))):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        name = getattr(node.func, "id", None)
        arg = node.args[0]
        if name not in ("add_hotkey", "add_hotkey_both") or not isinstance(
            arg, ast.Constant
        ):
            continue
        if name == "add_hotkey":
            keys.append(arg.value)
        else:
            keys += [f"Ctrl+{arg.value}", f"Meta+{arg.value}"]

    assert "Ctrl+Shift+U" in keys
    assert sorted(k for k in set(keys) if keys.count(k) > 1) == []


def test_confirmation_keeps_each_line_unwrapped(qtbot, monkeypatch):
    from qtpy.QtWidgets import QApplication, QLabel, QMessageBox, QWidget

    parent = QWidget()
    qtbot.addWidget(parent)
    seen = {}

    def inspect_and_cancel():
        box = QApplication.activeModalWidget()
        label = box.findChild(QLabel, "qt_msgbox_informativelabel")
        metrics = label.fontMetrics()
        seen["wrap"] = label.wordWrap()
        seen["fits"] = all(
            metrics.horizontalAdvance(line) <= label.width()
            for line in label.text().splitlines()
        )
        box.button(QMessageBox.Cancel).click()

    QTimer.singleShot(0, inspect_and_cancel)
    assert nav._confirm_reload(parent, "p0012") is False
    assert seen == {"wrap": False, "fits": True}
