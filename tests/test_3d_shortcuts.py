"""Module 16: editable keyboard shortcuts (named like the other update tests, although they also cover 2D keys)."""

import logging

import numpy as np
import pytest
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent, QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QLineEdit,
    QMenuBar,
    QMessageBox,
    QShortcut,
    QWidget,
)

from SECQUOIA.config import TOOLTIPSTEXT
from SECQUOIA.gui.common.help import HelpDocs
from SECQUOIA.gui.dialogs.shortcuts_dialog import (
    ShortcutsDialog,
    open_shortcuts_dialog,
)
from SECQUOIA.gui.main_window import shortcuts as sc


def _build_window():
    """Return the real main window with its two napari viewers."""
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    return window


def _close_window(window):
    """Release the viewers and the window without its exit confirmation dialog."""
    for v in (window.viewer_1, window.viewer_2):
        v.close()
    window.deleteLater()


def installed_keys(window) -> dict[str, list[str]]:
    """Every key SECQUOIA installs, as sorted portable texts, by place."""
    P = QKeySequence.PortableText
    keys = {
        "window": sorted(
            k
            for sc in window.findChildren(QShortcut)
            if sc.context() == Qt.ApplicationShortcut
            and (k := sc.key().toString(P))
        ),
    }
    for name in ("viewer_1", "viewer_2"):
        v = getattr(window, name)
        keys[f"{name} keymap"] = sorted(str(k) for k in v.keymap)
        keys[f"{name} window"] = sorted(
            sc.key().toString(P)
            for sc in v.window._qt_window.findChildren(QShortcut)
        )
    return keys


_CTRL = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "A",
    "D",
    "Down",
    "E",
    "F",
    "H",
    "I",
    "Left",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "Right",
    "S",
    "Shift+-",
    "Shift+=",
    "Shift+A",
    "Shift+B",
    "Shift+C",
    "Shift+D",
    "Shift+Down",
    "Shift+H",
    "Shift+I",
    "Shift+K",
    "Shift+L",
    "Shift+Left",
    "Shift+M",
    "Shift+O",
    "Shift+P",
    "Shift+R",
    "Shift+Right",
    "Shift+T",
    "Shift+Up",
    "Shift+Z",
    "T",
    "Up",
    "Y",
    "Z",
]
TODAY_KEYS = {
    "window": sorted(
        [f"Ctrl+{k}" for k in _CTRL]
        + [f"Meta+{k}" for k in _CTRL]
        + [
            "0",
            "1",
            "2",
            "3",
            "6",
            "Alt++",
            "Alt+-",
            "Alt+=",
            "C",
            "D",
            "Down",
            "Esc",
            "F",
            "F1",
            "H",
            "K",
            "L",
            "Left",
            "M",
            "O",
            "Right",
            "Space",
            "Up",
            "[",
            "]",
        ]
    ),
    "viewer_1 keymap": ["Left", "PageDown", "PageUp", "Right"],
    "viewer_1 window": ["Ctrl+M", "Left", "Right"],
    "viewer_2 keymap": ["Left", "PageDown", "PageUp", "Right"],
    "viewer_2 window": ["Ctrl+M", "Left", "Right"],
}


def test_settings_are_kept_in_the_test_folder(_isolate_qsettings):
    """The settings store, and the one shortcuts.py writes to, are in the temporary test folder."""
    from SECQUOIA.gui.loading import experiment_paths

    store = experiment_paths._settings()
    assert store.fileName().startswith(_isolate_qsettings)
    try:
        sc.save_user_keys({"file.save": ("Ctrl+Shift+S",)})
        store.sync()
        with open(store.fileName(), encoding="utf-8") as handle:
            assert "Ctrl+Shift+S" in handle.read()
    finally:
        experiment_paths._settings().remove("shortcuts")


def test_the_settings_store_is_a_file_on_every_system():
    """The settings store is an ini file, not the Windows registry or macOS preferences."""
    from qtpy.QtCore import QSettings

    from SECQUOIA.gui.loading import experiment_paths

    assert experiment_paths._settings().format() == QSettings.IniFormat


@pytest.mark.gui
def test_the_default_keys_are_todays_keys(qapp):
    """With no saved keys, SECQUOIA installs exactly today's keys, place by place."""
    window = _build_window()
    try:
        assert installed_keys(window) == TODAY_KEYS
    finally:
        _close_window(window)


@pytest.fixture
def clean_shortcuts():
    """Remove every saved shortcut (and any track display option a key press saved) before and after the test."""
    from SECQUOIA.gui.loading.experiment_paths import _settings

    _settings().remove("shortcuts")
    _settings().remove("track_display")
    yield _settings()
    _settings().remove("shortcuts")
    _settings().remove("track_display")


def test_the_table_gives_todays_window_keys():
    """The window keys of the table, with their Meta twins, are exactly today's window keys."""
    window_keys = sorted(
        k
        for a in sc.active_actions()
        if a.scope == sc.WINDOW
        for k in sc.with_twins(a.default_keys)
    )
    assert window_keys == TODAY_KEYS["window"]


def test_action_ids_are_unique_and_viewer_keys_are_the_page_keys():
    """Every action id is used once, and the only viewer-scope keys are PgUp and PgDown."""
    ids = [a.id for a in sc.ACTIONS]
    assert len(ids) == len(set(ids))
    assert sorted(
        k for a in sc.ACTIONS if a.scope == sc.VIEWER for k in a.default_keys
    ) == ["PgDown", "PgUp"]


def test_the_developer_key_exists_only_in_developer_mode(monkeypatch):
    """The ground-truth action X is active only when the ground-truth mode is on."""
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 0)
    assert "gt.accept" not in [a.id for a in sc.active_actions()]
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 1)
    assert sc.get_action("gt.accept") in sc.active_actions()


def test_mac_twins_go_both_ways():
    """Ctrl keys get a Meta twin, Meta keys a Ctrl twin, other keys none."""
    assert sc.mac_twin("Ctrl+Shift+Up") == "Meta+Shift+Up"
    assert sc.mac_twin("Meta+S") == "Ctrl+S"
    assert sc.mac_twin("Alt+Up") is None
    assert sc.with_twins(["Ctrl+S", "F1"]) == ("Ctrl+S", "F1", "Meta+S")


def test_keys_are_converted_to_napari_names():
    """Qt's page, escape, return, delete and insert names become napari's names."""
    assert sc.napari_key("PgUp") == "PageUp"
    assert sc.napari_key("PgDown") == "PageDown"
    assert sc.napari_key("Alt+Esc") == "Alt+Escape"
    assert sc.napari_key("Return") == "Enter"
    assert sc.napari_key("Del") == "Delete"
    assert sc.napari_key("Ins") == "Insert"
    assert sc.napari_key("Ctrl++") == "Ctrl++"
    assert sc.napari_key("Alt+Up") == "Alt+Up"


def test_keys_are_shown_in_the_systems_words():
    """display_key gives Qt's native text (on Linux the same as the portable text)."""
    assert sc.display_key("Ctrl+Shift+Up") == QKeySequence.fromString(
        "Ctrl+Shift+Up", QKeySequence.PortableText
    ).toString(QKeySequence.NativeText)


def test_without_saved_keys_the_defaults_are_used(clean_shortcuts):
    """With nothing saved, every action has its default keys."""
    assert sc.load_user_keys() == sc.default_keys()


def test_only_changed_actions_are_saved(clean_shortcuts):
    """Saving writes only the actions whose keys differ from the defaults."""
    keys = sc.default_keys()
    keys["plane.next"] = ("Alt+Up",)
    sc.save_user_keys(keys)
    assert clean_shortcuts.allKeys() == ["shortcuts/plane.next"]
    assert sc.load_user_keys()["plane.next"] == ("Alt+Up",)


def test_saving_the_defaults_again_removes_the_saved_value(clean_shortcuts):
    """Saving default keys for an action removes its saved entry (reset)."""
    keys = sc.default_keys()
    keys["file.save"] = ("Ctrl+Shift+S",)
    sc.save_user_keys(keys)
    sc.save_user_keys(sc.default_keys())
    assert clean_shortcuts.allKeys() == []


def test_an_empty_key_list_is_saved_and_read_back(clean_shortcuts):
    """An action whose keys were all removed stays without a key after reading back."""
    keys = sc.default_keys()
    keys["file.exit"] = ()
    sc.save_user_keys(keys)
    assert sc.load_user_keys()["file.exit"] == ()


def test_an_unreadable_saved_key_falls_back_with_one_warning(
    clean_shortcuts, caplog
):
    """A saved value Qt cannot read gives the default keys and one warning."""
    clean_shortcuts.setValue("shortcuts/file.save", ["Ctrl+NoSuchKey"])
    with caplog.at_level(logging.WARNING):
        keys = sc.load_user_keys()
    assert keys["file.save"] == ("Ctrl+S",)
    assert (
        len([r for r in caplog.records if "file.save" in r.getMessage()]) == 1
    )


def test_an_unknown_saved_action_is_ignored_with_one_warning(
    clean_shortcuts, caplog
):
    """A saved entry for an action that does not exist is ignored with one warning."""
    clean_shortcuts.setValue("shortcuts/no.such_action", ["F2"])
    with caplog.at_level(logging.WARNING):
        keys = sc.load_user_keys()
    assert "no.such_action" not in keys
    assert (
        len([r for r in caplog.records if "no.such_action" in r.getMessage()])
        == 1
    )


def test_a_developer_key_saved_on_another_action_is_dropped_with_one_warning(
    clean_shortcuts, caplog, monkeypatch
):
    """A developer key saved on the same key as another action goes back to its default, with one warning."""
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 1)
    keys = sc.default_keys()
    keys["file.save"] = ("Ctrl+Shift+X",)
    keys["gt.accept"] = ("Ctrl+Shift+X",)
    sc.save_user_keys(keys)
    with caplog.at_level(logging.WARNING):
        loaded = sc.load_user_keys()
    assert loaded["file.save"] == ("Ctrl+Shift+X",)
    assert loaded["gt.accept"] == sc.get_action("gt.accept").default_keys
    assert (
        len([r for r in caplog.records if "gt.accept" in r.getMessage()]) == 1
    )


def test_a_saved_developer_key_is_ignored_silently_outside_developer_mode(
    clean_shortcuts, caplog, monkeypatch
):
    """Outside developer mode a saved ground-truth key gives no warning and the default."""
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 0)
    clean_shortcuts.setValue("shortcuts/gt.accept", ["Shift+X"])
    with caplog.at_level(logging.WARNING):
        keys = sc.load_user_keys()
    assert keys["gt.accept"] == ("X",)
    assert not [r for r in caplog.records if "gt.accept" in r.getMessage()]


def test_a_saved_key_wins_over_another_actions_default(
    clean_shortcuts, caplog
):
    """When a saved key equals another action's default key, the default is dropped with one warning."""
    clean_shortcuts.setValue("shortcuts/plane.next", ["Ctrl+S"])
    with caplog.at_level(logging.WARNING):
        keys = sc.load_user_keys()
    assert keys["plane.next"] == ("Ctrl+S",)
    assert keys["file.save"] == ()
    assert (
        len([r for r in caplog.records if "file.save" in r.getMessage()]) == 1
    )


def test_a_one_element_list_read_as_text_is_accepted(clean_shortcuts):
    """A saved value that comes back as plain text instead of a list is read as one key."""
    clean_shortcuts.setValue("shortcuts/plane.next", "Alt+Up")
    assert sc.load_user_keys()["plane.next"] == ("Alt+Up",)


def test_a_key_used_by_another_action_is_a_conflict():
    """find_conflict names the other action, also through a Meta twin, and not the action itself."""
    keys = sc.default_keys()
    assert sc.find_conflict("plane.next", "Ctrl+S", keys).id == "file.save"
    assert sc.find_conflict("plane.next", "Meta+S", keys).id == "file.save"
    assert sc.find_conflict("file.save", "Ctrl+S", keys) is None
    assert sc.find_conflict("plane.next", "Alt+Up", keys) is None


def test_a_napari_key_is_named(monkeypatch):
    """napari_action_for names napari's action for one of its keys, and None for a free key."""
    monkeypatch.setattr(
        sc, "_napari_shortcuts", lambda: {"napari:focus_axes_up": ["Alt+Up"]}
    )
    assert sc.napari_action_for("Alt+Up") == "focus axes up"
    assert sc.napari_action_for("Alt+F9") is None


def test_templates_get_the_current_keys():
    """fill_keys puts the first key of each named action in the text, or 'no key'."""
    keys = sc.default_keys()
    assert (
        sc.fill_keys("Save data ({file.save}).", keys) == "Save data (Ctrl+S)."
    )
    keys["file.save"] = ()
    assert (
        sc.fill_keys("Save data ({file.save}).", keys) == "Save data (no key)."
    )


def test_menu_texts_get_the_current_key():
    """menu_text adds the first key in brackets, and no brackets when there is no key."""
    keys = sc.default_keys()
    assert sc.menu_text("Save data", "file.save", keys) == "Save data (Ctrl+S)"
    keys["file.save"] = ()
    assert sc.menu_text("Save data", "file.save", keys) == "Save data"


def _with_planes(window):
    """Show one (T=2, Z=5, Y, X) zero image in both viewers and link their time axes."""
    for v in (window.viewer_1, window.viewer_2):
        v.layers.clear()
        v.add_image(np.zeros((2, 5, 16, 16), np.uint8))
    window._link_time_axes(window.viewer_1, window.viewer_2)


@pytest.fixture(scope="module")
def window(qapp):
    """The real window, built with no saved keys, with 4D images in both viewers."""
    from SECQUOIA.gui.loading.experiment_paths import _settings

    _settings().remove("shortcuts")
    window = _build_window()
    _with_planes(window)
    yield window
    _close_window(window)


def shortcuts_for(window, key):
    """Return the window's QShortcuts bound to this key."""
    return [
        s
        for s in window.findChildren(QShortcut)
        if s.key() == QKeySequence(key)
    ]


def _keymap(viewer):
    """Return the viewer's own key bindings by napari key name."""
    return {str(k): cb for k, cb in viewer.keymap.items()}


def _viewer_window_keys(viewer):
    """Return the portable texts of the QShortcuts on the viewer's window."""
    return [
        s.key().toString(QKeySequence.PortableText)
        for s in viewer.window._qt_window.findChildren(QShortcut)
    ]


def _use_keys(window, **changes):
    """Save the default keys with these changes (dots written as '__') and apply them."""
    keys = sc.default_keys()
    for name, value in changes.items():
        keys[name.replace("__", ".")] = value
    sc.save_user_keys(keys)
    window.apply_shortcuts()


def _restore_defaults(window):
    """Save the default keys and apply them."""
    sc.save_user_keys(sc.default_keys())
    window.apply_shortcuts()


@pytest.mark.gui
def test_a_saved_key_rebinds_its_action(window, clean_shortcuts):
    """After OK, the new key has one shortcut, with its Meta twin, and the old key has none."""
    try:
        _use_keys(window, file__save=("Ctrl+Shift+S",))
        assert len(shortcuts_for(window, "Ctrl+Shift+S")) == 1
        assert len(shortcuts_for(window, "Meta+Shift+S")) == 1
        assert shortcuts_for(window, "Ctrl+S") == []
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_changed_key_fires_the_same_callback(window, clean_shortcuts):
    """The shortcut of a changed key calls the action's callback, and the old key's shortcut is gone."""
    called = []
    saved = window._shortcut_callbacks["plane.next"]
    try:
        _use_keys(window, plane__next=("Alt+Up",))
        window._shortcut_callbacks["plane.next"] = lambda: called.append(1)
        shortcuts_for(window, "Alt+Up")[0].activated.emit()
        assert called == [1]
        assert shortcuts_for(window, "Ctrl+Shift+Up") == []
    finally:
        window._shortcut_callbacks["plane.next"] = saved
        _restore_defaults(window)


@pytest.mark.gui
def test_keys_saved_before_start_are_used_by_a_new_window(
    qapp, clean_shortcuts
):
    """A window built after the keys were saved (a restart) installs the saved key, not the default."""
    keys = sc.default_keys()
    keys["plane.next"] = ("Alt+Up",)
    sc.save_user_keys(keys)
    second = _build_window()
    try:
        assert len(shortcuts_for(second, "Alt+Up")) == 1
        assert shortcuts_for(second, "Ctrl+Shift+Up") == []
    finally:
        _close_window(second)


@pytest.mark.gui
def test_the_meta_twin_follows_a_changed_ctrl_key(window, clean_shortcuts):
    """A changed Ctrl key gets its new Meta twin, and the old Meta twin is gone."""
    try:
        _use_keys(window, file__save=("Ctrl+Shift+S",))
        assert len(shortcuts_for(window, "Meta+Shift+S")) == 1
        assert shortcuts_for(window, "Meta+S") == []
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_meta_key_gets_a_ctrl_twin(window, clean_shortcuts):
    """A key saved with Meta is also installed with Ctrl."""
    try:
        _use_keys(window, file__save=("Meta+Shift+S",))
        assert len(shortcuts_for(window, "Ctrl+Shift+S")) == 1
        assert len(shortcuts_for(window, "Meta+Shift+S")) == 1
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_viewer_key_moves_in_both_viewers_only(window, clean_shortcuts):
    """A changed viewer key is bound on both viewers instead of the old key, is no window shortcut, and moves the plane."""
    try:
        _use_keys(window, plane__next_viewer=("Alt+PgUp",))
        for v in (window.viewer_1, window.viewer_2):
            assert "Alt+PageUp" in _keymap(v)
            assert "PageUp" not in _keymap(v)
        assert shortcuts_for(window, "Alt+PgUp") == []
        v1 = window.viewer_1
        v1.dims.set_current_step(1, 2)
        _keymap(v1)["Alt+PageUp"](v1)
        assert v1.dims.current_step[1] == 3
        assert window.viewer_2.dims.current_step[1] == 3
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_the_time_keys_follow_on_every_path(window, clean_shortcuts):
    """A changed time key replaces Right in the viewers' keymaps, their window shortcuts and the time-jump filter."""
    try:
        _use_keys(window, time__next=("Alt+Right",))
        for v in (window.viewer_1, window.viewer_2):
            assert "Alt+Right" in _keymap(v)
            assert "Right" not in _keymap(v)
            on_window = _viewer_window_keys(v)
            assert on_window.count("Alt+Right") == 1
            assert "Right" not in on_window
            assert "Ctrl+M" in on_window
        alt_right = QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.AltModifier)
        plain_right = QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier)
        assert window._is_time_jump_key_event(alt_right)
        assert not window._is_time_jump_key_event(plain_right)
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_printable_time_key_still_types_in_a_text_field(
    window, clean_shortcuts, qtbot, monkeypatch
):
    """With the time.next key set to '.', typing 2.5 in a text field gives 2.5 and does not move the time point."""
    steps = []
    monkeypatch.setattr(
        "SECQUOIA.gui.main_window.key_bindings.change_time_point_in_jump_channel",
        lambda win, step: steps.append(step),
    )
    edit = QLineEdit()
    qtbot.addWidget(edit)
    edit.show()
    edit.setFocus()
    monkeypatch.setattr(
        QApplication, "focusWidget", staticmethod(lambda: edit)
    )
    before = window.viewer_1.dims.current_step
    try:
        _use_keys(window, time__next=(".",))
        qtbot.keyClicks(edit, "2.5")
        assert edit.text() == "2.5"
        assert steps == []
        assert window.viewer_1.dims.current_step == before
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_blocked_napari_key_triggers_the_action_that_owns_it(
    window, clean_shortcuts
):
    """A blocked napari key on a canvas runs the action whose key it is now, and key 3 the lasso again with the defaults."""
    called = []
    saved = window._shortcut_callbacks["tool.lasso"]
    canvas = window.viewer_1.window._qt_viewer.canvas.native
    try:
        _use_keys(window, tool__lasso=("4",), tool__erase=("1",))
        window._shortcut_callbacks["tool.lasso"] = lambda: called.append(4)
        key_4 = QKeyEvent(QEvent.KeyPress, Qt.Key_4, Qt.NoModifier)
        assert window.eventFilter(canvas, key_4) is True
        assert called == [4]
        _restore_defaults(window)
        called.clear()
        key_3 = QKeyEvent(QEvent.KeyPress, Qt.Key_3, Qt.NoModifier)
        assert window.eventFilter(canvas, key_3) is True
        assert called == [4]
    finally:
        window._shortcut_callbacks["tool.lasso"] = saved
        _restore_defaults(window)


@pytest.mark.gui
def test_a_blocked_key_of_a_non_tool_action_stays_silent(
    window, clean_shortcuts
):
    """With the default keys, 0 and Meta+3 on a canvas are swallowed without running their actions."""
    called = []
    saved = dict(window._shortcut_callbacks)
    canvas = window.viewer_1.window._qt_viewer.canvas.native
    try:
        window._shortcut_callbacks["cell.check"] = lambda: called.append(0)
        window._shortcut_callbacks["channel.jump_3"] = lambda: called.append(3)
        key_0 = QKeyEvent(QEvent.KeyPress, Qt.Key_0, Qt.NoModifier)
        assert window.eventFilter(canvas, key_0) is True
        meta_3 = QKeyEvent(QEvent.KeyPress, Qt.Key_3, Qt.MetaModifier)
        assert window.eventFilter(canvas, meta_3) is True
        assert called == []
    finally:
        window._shortcut_callbacks.update(saved)


@pytest.mark.gui
@pytest.mark.parametrize("modifier", [Qt.ShiftModifier, Qt.MetaModifier])
def test_the_lasso_key_with_shift_or_meta_still_runs_the_lasso(
    window, clean_shortcuts, modifier
):
    """With the default keys, 3 pressed with Shift (AZERTY digits) or Meta on a canvas runs the lasso once, as before."""
    called = []
    saved = window._shortcut_callbacks["tool.lasso"]
    canvas = window.viewer_1.window._qt_viewer.canvas.native
    try:
        window._shortcut_callbacks["tool.lasso"] = lambda: called.append(3)
        event = QKeyEvent(QEvent.KeyPress, Qt.Key_3, modifier)
        assert window.eventFilter(canvas, event) is True
        assert called == [3]
    finally:
        window._shortcut_callbacks["tool.lasso"] = saved


@pytest.mark.gui
def test_a_guarded_action_does_nothing_while_typing(window, monkeypatch):
    """The guarded next-plane shortcut does nothing while a text field has focus and works once it has not."""
    steps = []
    monkeypatch.setattr(window, "_step_plane", lambda step: steps.append(step))
    edit = QLineEdit()
    monkeypatch.setattr(
        QApplication, "focusWidget", staticmethod(lambda: edit)
    )
    shortcuts_for(window, "Ctrl+Shift+Up")[0].activated.emit()
    assert steps == []
    monkeypatch.setattr(
        QApplication, "focusWidget", staticmethod(lambda: None)
    )
    shortcuts_for(window, "Ctrl+Shift+Up")[0].activated.emit()
    assert steps == [1]


GUARDED_IDS = {
    "view.lineage_params",
    "view.plot_params",
    "view.add_plot",
    "view.remove_plot",
    "view.time_marker",
    "view.tracks",
    "view.ids",
    "view.tracking_bar",
    "position.previous",
    "position.next",
    "position.select",
    "plane.next",
    "plane.previous",
    "cell.check",
    *(f"channel.jump_{i}" for i in range(10)),
    "lineage.highlight_mode",
    "lineage.highlight_color",
    "lineage.highlight_all",
    "lineage.clear_highlights",
    "lineage.clear_paints",
    "lineage.reset_zoom",
    "tool.toggle",
    "mask.grow",
    "mask.shrink",
    "outlier.next_id",
    "outlier.previous_id",
    "outlier.next_point",
    "outlier.previous_point",
    "outlier.parameters",
    "outlier.review",
    "gt.accept",
}


def test_the_guards_are_todays_guards():
    """Exactly the actions that were skipped while typing before Module 16 are guarded in the table."""
    assert {a.id for a in sc.ACTIONS if a.guard} == GUARDED_IDS


@pytest.mark.gui
def test_reinstalling_twice_leaves_one_shortcut_per_key(
    window, clean_shortcuts
):
    """Two re-installs in a row leave exactly today's keys, each key once, in every place."""
    window.apply_shortcuts()
    window.apply_shortcuts()
    assert installed_keys(window) == TODAY_KEYS


@pytest.mark.gui
def test_new_viewers_get_the_users_viewer_keys(window, clean_shortcuts):
    """After the viewers are set up again, they carry the user's viewer key once and not the default."""
    try:
        _use_keys(window, plane__next_viewer=("Alt+PgUp",))
        window.create_napari_viewers()
        names = list(_keymap(window.viewer_1))
        assert "Alt+PageUp" in names
        assert "PageUp" not in names
        assert [n for n in names if "PageUp" in n] == ["Alt+PageUp"]
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_every_window_action_has_a_callback(window):
    """The window knows what to do for exactly the window-scope actions of the table."""
    assert set(window._shortcut_callbacks) == {
        a.id for a in sc.ACTIONS if a.scope == sc.WINDOW
    }


# ---------------------------------------------------------------------------
# Task 4: the F1 help shows the current keys
# ---------------------------------------------------------------------------


def test_every_active_action_has_a_help_row():
    """Each active action is named by at least one row of the F1 help."""
    named = {
        k.removeprefix("action:")
        for _, _, rows in HelpDocs.HOTKEY_SECTIONS
        for _, keys, _ in rows
        for k in keys
        if k.startswith("action:")
    }
    assert {a.id for a in sc.active_actions()} <= named


def test_the_help_shows_the_default_keys():
    """With default keys the help shows Qt's key names, two keys of a row in one cell."""
    html = HelpDocs.hotkeys_html(sc.default_keys())
    assert "<b>Ctrl+Shift+Up</b>, <b>PgUp</b>" in html
    assert "<b>Ctrl+Shift+Z</b>, <b>Ctrl+Y</b>" in html
    assert "<b>Down</b>" in html and "<b>Ctrl+Down</b>" in html
    assert "<b>Ctrl+Left-click</b>" in html  # mouse rows unchanged
    assert "<b>Esc</b>" in html  # new row: Exit SECQUOIA


def test_the_help_shows_a_changed_key():
    """A changed key replaces the default key in the help table and in the workflows."""
    keys = sc.default_keys()
    keys["plane.next"] = ("Alt+Up",)
    keys["file.new"] = ("Ctrl+Shift+N",)
    html = HelpDocs.hotkeys_html(keys)
    assert "<b>Alt+Up</b>, <b>PgUp</b>" in html
    assert "<strong>Ctrl+Shift+N</strong> → Create project" in html
    assert "Ctrl+Shift+Up" not in html


@pytest.mark.gui
def test_the_help_opened_again_after_ok_shows_the_new_key(
    window, clean_shortcuts
):
    """After OK, opening F1 again shows the new key, even if the help was open before."""
    window.show_help_popup()
    keys = sc.default_keys()
    keys["plane.next"] = ("Alt+Up",)
    sc.save_user_keys(keys)
    try:
        window.apply_shortcuts()
        window.show_help_popup()
        assert "Alt+Up" in window.help_popup.text.toPlainText()
    finally:
        window.help_popup.close()
        sc.save_user_keys(sc.default_keys())
        window.apply_shortcuts()
        # Let the deleted help window go, so it no longer holds the focus
        # (a focused text field makes the guarded keys do nothing).
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        QApplication.processEvents()


TODAY_TOOLTIPS = {
    "SAVE": "Save data (Ctrl+S). Segmentation masks and CSV files will be exported.",
    "HEALTHY": "Mark the cell at this time point as healthy. Hotkey: H",
    "DEAD": "Mark the cell at this time point as dead/apoptotic. Hotkey: D",
    "FOCUS": "Mark the cell at this time point as out of focus. Hotkey: F",
    "LOST": "Mark the cell at this time point as lost Hotkey: L.",
    "OUTLIER": "Mark the cell at this time point as an outlier Hotkey: O.",
    "SIGNAL": "Mark the cell at this time point as having low signal. Hotkey: K",
    "BTN_BRUSH": "Select a specific mask (not ALL) to enable the Brush tool (or press 2).",
    "BTN_ERASE": "Select a specific mask (not ALL) to enable the Erase tool (or press 1).",
    "BTN_LASSO": "Select a specific mask (not ALL) to enable the Lasso tool (or press 3). ",
    "BTN_PAN": "Pan/Zoom (always available) or press 6.",
    "PAINT_LINEAGE": "Activate Highlight mode (Ctrl+P). Ctrl+click branches to paint with the active color. Change color in menu or Ctrl+Shift+P.",
    "HIGHLIGHT_ALL": "Highlight all tracks in the lineage tree (Ctrl+A).",
    "E_BTN": "Redo selection (Ctrl+Shift+A).",
    "DIVISION": "Mark the selected cell as dividing at the current time point (Ctrl+D).",
    "CLOSE_CHECK": "Mark the flagged close-mask case or outlier on screen as reviewed and jump to the next one (C).",
}

TODAY_MENU_TEXTS = [
    "Start a new Project (Ctrl+N)",
    "Open a Project (Ctrl+O)",
    "Change Z step",
    "Cytometric Analysis (Ctrl+F)",
    "tTt Data Format Transformer (Ctrl+T)",
    "Save data (Ctrl+S)",
    "Exit (Esc)",
    "Show Time Marker (Ctrl+Shift+T)",
    "Tracking bar (Ctrl+Shift+B)",
    "Show Tracks (Ctrl+Shift+K)",
    "Show IDs (Ctrl+Shift+I)",
    "Add Dynamics plot (Ctrl+Shift+=)",
    "Remove Dynamics plot (Ctrl+Shift+-)",
    "Plot parameters (Ctrl+Shift+D)",
    "Lineage parameters (Ctrl+Shift+L)",
    "Cell Inspector (Ctrl+I)",
    "Channel/Segmentation manager (Ctrl+Shift+C)",
    "Previous Position (Ctrl+Shift+Left)",
    "Next Position (Ctrl+Shift+Right)",
    "Select Position (Ctrl+Shift+O)",
    "Outlier Detection (Ctrl+H)",
    "Jump to next Outlier (Ctrl+Down)",
    "Jump to previous Outlier (Ctrl+Up)",
    "Mark outlier or close mask as reviewed, jump to next (C)",
    "Current Parameters (Ctrl+Shift+H)",
    "Reset Outliers && Close Masks (Ctrl+R)",
    "Export Single Images or Movies (Ctrl+E)",
    "Open Github page",
    "Hotkeys & Mouse (F1)",
]


def menu_texts(window) -> list[str]:
    """Return the text of every menu action (no sub-menus, no separators), depth first."""
    out: list[str] = []

    def walk(menu_or_bar):
        for action in menu_or_bar.actions():
            if action.menu() is not None:
                walk(action.menu())
            elif not action.isSeparator():
                out.append(action.text())

    walk(window.findChildren(QMenuBar)[0])
    return out


def test_tooltip_templates_give_todays_texts():
    """Every tooltip template, filled with the default keys, is today's tooltip."""
    for name, today in TODAY_TOOLTIPS.items():
        template = getattr(TOOLTIPSTEXT, name)
        assert sc.fill_keys(template, sc.default_keys()) == today, name


@pytest.mark.gui
def test_default_menu_texts_are_todays(window, clean_shortcuts):
    """With the default keys every menu text is exactly today's text."""
    _restore_defaults(window)
    texts = menu_texts(window)
    # The Autosave entries are not key texts; keep only today's list in order.
    expected = [*TODAY_MENU_TEXTS, "Keyboard shortcuts\u2026"]
    assert [t for t in texts if t in expected] == expected


@pytest.mark.gui
def test_default_button_tooltips_are_todays(window, clean_shortcuts):
    """With the default keys the save button and the six fate buttons have today's tooltips."""
    _restore_defaults(window)
    assert window.save_button.toolTip() == TODAY_TOOLTIPS["SAVE"]
    for button, name in (
        (window.btn_healthy, "HEALTHY"),
        (window.btn_dead, "DEAD"),
        (window.btn_lost, "LOST"),
        (window.btn_oof, "FOCUS"),
        (window.btn_outlier, "OUTLIER"),
        (window.btn_lowsignal, "SIGNAL"),
    ):
        assert button.toolTip() == TODAY_TOOLTIPS[name], name


@pytest.mark.gui
def test_a_changed_key_shows_in_the_menu_and_the_tooltip(
    window, clean_shortcuts
):
    """A changed key shows in the menu text and in the button tooltip after OK."""
    try:
        _use_keys(window, file__save=("Ctrl+Shift+S",), tool__brush=("B",))
        assert "Save data (Ctrl+Shift+S)" in menu_texts(window)
        assert window.save_button.toolTip().startswith(
            "Save data (Ctrl+Shift+S)."
        )
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_a_menu_without_a_key_has_no_brackets(window, clean_shortcuts):
    """An action with no key has a menu text without brackets and no Esc shortcut."""
    try:
        _use_keys(window, file__exit=())
        assert "Exit" in menu_texts(window)
        assert shortcuts_for(window, "Esc") == []
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_the_division_tooltip_follows_the_key(window, clean_shortcuts):
    """The division button tooltip names the current division key once a tracking exists."""
    import pandas as pd

    old_df = getattr(window, "filtered_df", None)
    try:
        _use_keys(window, tracking__division=("Ctrl+Shift+V",))
        bar = window._build_tracking_bar()
        assert bar is not None  # keeps the buttons alive
        window.filtered_df = pd.DataFrame({"Identification": [1]})
        window.refresh_tracking_button_states()
        assert (
            window._tracking_edit_buttons[0]
            .toolTip()
            .endswith("(Ctrl+Shift+V).")
        )
    finally:
        window.filtered_df = old_df
        _restore_defaults(window)


def test_registering_a_widget_twice_keeps_one_entry():
    """Registering the same widget twice keeps one entry with the second template."""

    class Owner:
        pass

    owner = Owner()
    owner._shortcut_keys = sc.default_keys()
    widget = QWidget()
    sc.show_key_tooltip(owner, widget, "First ({file.save})")
    sc.show_key_tooltip(owner, widget, "Second ({file.save})")
    assert len(vars(owner)["_key_texts"]) == 1
    assert widget.toolTip() == "Second (Ctrl+S)"


@pytest.mark.gui
def test_the_mask_context_menu_names_the_current_keys(
    window, clean_shortcuts, monkeypatch
):
    """The right-click mask menu of the brush button names the current keys of its three actions."""
    from qtpy.QtCore import QPoint
    from qtpy.QtWidgets import QMenu

    seen: list[str] = []
    monkeypatch.setattr(
        QMenu,
        "exec_",
        lambda self, *a: seen.extend(x.text() for x in self.actions()),
    )
    _restore_defaults(window)
    window.tool_strips[0]._btn_brush.customContextMenuRequested.emit(
        QPoint(0, 0)
    )
    assert seen == [
        "Show all masks (Ctrl+M)",
        "Show current Tree-ID's mask (Ctrl+Shift+M)",
        "Create a new mask ID (M)",
    ]


@pytest.mark.gui
def test_the_folder_warning_names_the_current_key(monkeypatch):
    """The 'no experiment folder' warning names the current new-project key."""
    from SECQUOIA.gui.common.messages import show_folder_warning

    texts: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "exec", lambda self: texts.append(self.informativeText())
    )
    show_folder_warning()
    assert texts == ["Go to File → Start a new Project (Ctrl+N)."]


def _dialog(qtbot, keys=None):
    """A shortcuts dialog on these keys (default keys if None)."""
    dlg = ShortcutsDialog(keys or sc.default_keys())
    qtbot.addWidget(dlg)
    return dlg


def test_a_key_of_another_action_is_refused_and_named(qtbot):
    """Adding a key used by another action is refused and the red message names that action."""
    dlg = _dialog(qtbot)
    dlg.select_action("plane.next")
    assert dlg.add_key("Ctrl+S") is False
    assert dlg.keys()["plane.next"] == ("Ctrl+Shift+Up",)
    assert (
        dlg.message.text()
        == 'Ctrl+S is already used by "Save all data". Choose another key.'
    )
    assert "color: #ff6b6b;" in dlg.message.styleSheet()


def test_a_napari_key_is_accepted_with_a_warning(qtbot, monkeypatch):
    """Adding a key napari uses is accepted and the orange message names napari's action."""
    monkeypatch.setattr(
        sc, "_napari_shortcuts", lambda: {"napari:focus_axes_up": ["Alt+Up"]}
    )
    dlg = _dialog(qtbot)
    dlg.select_action("plane.next")
    assert dlg.add_key("Alt+Up") is True
    assert dlg.keys()["plane.next"] == ("Ctrl+Shift+Up", "Alt+Up")
    assert (
        dlg.message.text()
        == 'Alt+Up is also napari\'s "focus axes up" in the viewers.'
    )
    assert "color: #ffb02e;" in dlg.message.styleSheet()


def test_reset_is_refused_when_a_default_key_was_given_to_another_action(
    qtbot,
):
    """Reset on Save all data is refused, with a red message, when Ctrl+S now belongs to another action."""
    keys = sc.default_keys()
    keys["file.save"] = ()
    keys["plane.next"] = (*keys["plane.next"], "Ctrl+S")
    dlg = _dialog(qtbot, keys)
    dlg.select_action("file.save")
    dlg.reset_action()
    assert dlg.keys()["file.save"] == ()
    assert (
        dlg.message.text()
        == f'Ctrl+S is already used by "{sc.get_action("plane.next").text}". Choose another key.'
    )
    assert "color: #ff6b6b;" in dlg.message.styleSheet()


def test_a_key_napari_cannot_read_is_refused_for_viewer_actions(qtbot):
    """F13 is refused for a viewer action with a red message, a window action takes it, and Alt+PgUp is accepted."""
    assert not sc.napari_can_read("F13")
    assert sc.napari_can_read("Alt+PgUp")
    assert sc.get_action("plane.next_viewer").scope == sc.VIEWER
    dlg = _dialog(qtbot)
    dlg.select_action("plane.next_viewer")
    assert dlg.add_key("F13") is False
    assert dlg.keys()["plane.next_viewer"] == ("PgUp",)
    assert (
        dlg.message.text()
        == "F13 cannot be used in the viewers. Choose another key."
    )
    assert "color: #ff6b6b;" in dlg.message.styleSheet()
    assert dlg.add_key("Alt+PgUp") is True
    dlg.select_action("file.save")
    assert dlg.add_key("F13") is True


def test_the_list_shows_every_active_action_by_section(qtbot):
    """The tree has one top item per section in table order and one child per active action."""
    dlg = _dialog(qtbot)
    sections = list(dict.fromkeys(a.section for a in sc.active_actions()))
    tops = [
        dlg.tree.topLevelItem(i) for i in range(dlg.tree.topLevelItemCount())
    ]
    assert [t.text(0) for t in tops] == sections
    ids = [
        t.child(j).data(0, Qt.UserRole)
        for t in tops
        for j in range(t.childCount())
    ]
    assert ids == [a.id for a in sc.active_actions()]


def test_a_key_can_be_removed(qtbot):
    """Removing Ctrl+Y from mask.redo leaves Ctrl+Shift+Z and one list entry."""
    dlg = _dialog(qtbot)
    dlg.select_action("mask.redo")
    dlg.remove_key("Ctrl+Y")
    assert dlg.keys()["mask.redo"] == ("Ctrl+Shift+Z",)
    assert dlg.keys_list.count() == 1


def test_reset_action_brings_back_its_defaults(qtbot):
    """Reset action gives the selected action its default keys back."""
    dlg = _dialog(qtbot)
    dlg.select_action("plane.next")
    dlg.remove_key("Ctrl+Shift+Up")
    assert dlg.add_key("Alt+Up") is True
    dlg.reset_action()
    assert dlg.keys()["plane.next"] == ("Ctrl+Shift+Up",)


def test_reset_all_brings_back_every_default(qtbot):
    """Reset all gives every active action its default keys back."""
    dlg = _dialog(qtbot)
    dlg.select_action("plane.next")
    dlg.add_key("Alt+Up")
    dlg.select_action("mask.redo")
    dlg.remove_key("Ctrl+Y")
    dlg.reset_all()
    active = {a.id for a in sc.active_actions()}
    defaults = {k: v for k, v in sc.default_keys().items() if k in active}
    assert dlg.keys() == defaults


def test_adding_a_key_the_action_already_has_changes_nothing(qtbot):
    """Adding a key the selected action already has returns False with no message."""
    dlg = _dialog(qtbot)
    dlg.select_action("file.save")
    assert dlg.add_key("Ctrl+S") is False
    assert dlg.message.text() == ""
    assert dlg.keys()["file.save"] == sc.default_keys()["file.save"]


@pytest.mark.gui
def test_ok_saves_and_applies_and_cancel_changes_nothing(
    window, clean_shortcuts, monkeypatch
):
    """Cancel leaves settings and shortcuts alone; OK saves the change and installs it."""
    outcome = {"result": QDialog.Rejected}

    def fake(self):
        self.select_action("plane.next")
        self.add_key("Alt+Up")
        return outcome["result"]

    monkeypatch.setattr(ShortcutsDialog, "exec", fake)
    try:
        open_shortcuts_dialog(window)
        assert clean_shortcuts.allKeys() == []
        assert shortcuts_for(window, "Alt+Up") == []
        outcome["result"] = QDialog.Accepted
        open_shortcuts_dialog(window)
        assert clean_shortcuts.value("shortcuts/plane.next") == [
            "Ctrl+Shift+Up",
            "Alt+Up",
        ]
        assert len(shortcuts_for(window, "Alt+Up")) == 1
    finally:
        clean_shortcuts.remove("shortcuts")
        window.apply_shortcuts()


@pytest.mark.gui
def test_reset_all_and_ok_removes_the_saved_values(
    window, clean_shortcuts, monkeypatch
):
    """Reset all then OK removes every saved value and restores today's keys."""
    _use_keys(window, plane__next=("Alt+Up",))
    try:
        assert clean_shortcuts.allKeys() != []

        def fake(self):
            self.reset_all()
            return QDialog.Accepted

        monkeypatch.setattr(ShortcutsDialog, "exec", fake)
        open_shortcuts_dialog(window)
        assert clean_shortcuts.allKeys() == []
        assert installed_keys(window) == TODAY_KEYS
    finally:
        _restore_defaults(window)


@pytest.mark.gui
def test_the_help_menu_opens_the_shortcuts_window(
    window, clean_shortcuts, monkeypatch
):
    """The last Help entry is Keyboard shortcuts and it opens the window once."""
    help_menu = next(
        a.menu()
        for a in window.findChildren(QMenuBar)[0].actions()
        if a.menu() is not None and a.text().replace("&", "") == "Help"
    )
    actions = help_menu.actions()
    assert [a.text() for a in actions][-3:] == [
        "Open Github page",
        "Hotkeys & Mouse (F1)",
        "Keyboard shortcuts\u2026",
    ]
    calls = []

    def fake(self):
        calls.append(1)
        return QDialog.Rejected

    monkeypatch.setattr(ShortcutsDialog, "exec", fake)
    actions[-1].trigger()
    assert calls == [1]


@pytest.mark.gui
def test_ok_outside_developer_mode_keeps_a_saved_developer_key(
    window, clean_shortcuts, monkeypatch
):
    """After OK with developer mode off, the saved key of the developer-only action is still saved."""
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 1)
    keys = sc.default_keys()
    keys["gt.accept"] = ("Ctrl+Shift+X",)
    sc.save_user_keys(keys)
    monkeypatch.setattr(sc, "gt_annotation_mode", lambda: 0)

    def fake(self):
        self.select_action("plane.next")
        self.add_key("Alt+Up")
        return QDialog.Accepted

    monkeypatch.setattr(ShortcutsDialog, "exec", fake)
    try:
        open_shortcuts_dialog(window)
        assert clean_shortcuts.value("shortcuts/gt.accept") == ["Ctrl+Shift+X"]
        assert clean_shortcuts.value("shortcuts/plane.next") == [
            "Ctrl+Shift+Up",
            "Alt+Up",
        ]
    finally:
        clean_shortcuts.remove("shortcuts")
        window.apply_shortcuts()
