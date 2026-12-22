"""Module 8: axis labels, plane sync and plane keys, tracks in their plane, and edits in the plane shown."""

import napari
import numpy as np
import pandas as pd
import pytest
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QApplication, QLineEdit, QShortcut

from SECQUOIA.config import TracksViewConfig
from SECQUOIA.gui.common.help import HelpDocs
from SECQUOIA.gui.main_window import layer_visibility
from SECQUOIA.gui.main_window.labels_editing import LabelsEditing
from SECQUOIA.gui.main_window.layer_visibility import LayerVisibility
from SECQUOIA.gui.main_window.measurement_picking import MeasurementPicking
from SECQUOIA.gui.main_window.mouse_bindings import MouseBindings
from SECQUOIA.gui.main_window.tracks_layer import TracksLayer

LABELS_3D = ("t", "z", "YMorphology", "XMorphology")
LABELS_2D = ("t", "YMorphology", "XMorphology")


class SyncHost(LayerVisibility):
    """Minimal host for LayerVisibility._link_time_axes."""

    def __init__(self):
        self._time_link_registry = {}
        self.current_time_index = 0


def _make_viewers(shape):
    """Return two hidden viewers, each with one zero image of this shape."""
    viewers = []
    for _ in range(2):
        v = napari.Viewer(show=False)
        v.add_image(np.zeros(shape, np.uint8))
        viewers.append(v)
    return viewers


@pytest.fixture
def calls(monkeypatch):
    """Record the time points passed to _on_time_index_changed."""
    recorded = []
    monkeypatch.setattr(
        layer_visibility,
        "_on_time_index_changed",
        lambda host, t: recorded.append(t),
    )
    return recorded


def _linked(shape):
    """Build two viewers of this shape, link them, and return (host, v1, v2)."""
    v1, v2 = _make_viewers(shape)
    host = SyncHost()
    host._link_time_axes(v1, v2)
    return host, v1, v2


@pytest.fixture
def viewers3d(calls):
    """Two linked 4D viewers (the recorder is cleared after linking)."""
    host, v1, v2 = _linked((3, 5, 16, 16))
    calls.clear()
    yield v1, v2
    v1.close()
    v2.close()


@pytest.fixture
def viewers2d(calls):
    """Two linked 3D (T, Y, X) viewers (the recorder is cleared after linking)."""
    host, v1, v2 = _linked((3, 16, 16))
    calls.clear()
    yield v1, v2
    v1.close()
    v2.close()


@pytest.mark.gui
def test_axis_labels_of_a_4d_viewer(viewers3d):
    """A 4D viewer gets the labels (t, z, YMorphology, XMorphology)."""
    v1, v2 = viewers3d
    assert tuple(v1.dims.axis_labels) == LABELS_3D
    assert tuple(v2.dims.axis_labels) == LABELS_3D


@pytest.mark.gui
def test_axis_labels_of_a_2d_viewer_are_unchanged(viewers2d):
    """A 2D viewer keeps the labels (t, YMorphology, XMorphology)."""
    v1, v2 = viewers2d
    assert tuple(v1.dims.axis_labels) == LABELS_2D
    assert tuple(v2.dims.axis_labels) == LABELS_2D


@pytest.mark.gui
def test_plane_follows_between_viewers(viewers3d):
    """Setting the plane in one viewer moves the other, in both directions."""
    v1, v2 = viewers3d
    v1.dims.set_current_step(1, 3)
    assert v2.dims.current_step[1] == 3
    v2.dims.set_current_step(1, 1)
    assert v1.dims.current_step[1] == 1


@pytest.mark.gui
def test_plane_step_does_not_refresh_time_views(viewers3d, calls):
    """In 3D a plane change alone does not call _on_time_index_changed."""
    v1, _ = viewers3d
    v1.dims.set_current_step(1, 4)
    assert calls == []


@pytest.mark.gui
def test_time_step_refreshes_once(viewers3d, calls):
    """In 3D a time change calls _on_time_index_changed once with the new t and keeps the plane."""
    v1, v2 = viewers3d
    v1.dims.set_current_step(1, 2)
    calls.clear()
    v1.dims.set_current_step(0, 2)
    assert calls == [2]
    assert tuple(v2.dims.current_step[:2]) == (2, 2)


@pytest.mark.gui
def test_2d_time_sync_is_unchanged(viewers2d, calls):
    """In 2D every time step is mirrored and calls _on_time_index_changed, as before."""
    v1, v2 = viewers2d
    v1.dims.set_current_step(0, 1)
    assert v2.dims.current_step[0] == 1
    assert calls == [1]


def _set_layers(viewer, shape):
    """Replace the layers of a viewer with one zero image of this shape."""
    viewer.layers.clear()
    viewer.add_image(np.zeros(shape, np.uint8))


def _close_window(window):
    """Release the viewers and the window without its exit confirmation dialog."""
    for v in (window.viewer_1, window.viewer_2):
        v.close()
    window.deleteLater()


def _build_window(shape):
    """Return the real main window with both viewers showing this shape."""
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    for v in (window.viewer_1, window.viewer_2):
        _set_layers(v, shape)
    window._link_time_axes(window.viewer_1, window.viewer_2)
    return window


@pytest.fixture(scope="module")
def window4d():
    """The real window with (T=2, Z=5, Y, X) images in both viewers."""
    window = _build_window((2, 5, 16, 16))
    yield window
    _close_window(window)


@pytest.fixture(scope="module")
def window2d():
    """The real window with (T, Y, X) images in both viewers."""
    window = _build_window((2, 16, 16))
    yield window
    _close_window(window)


def shortcut(window, name):
    """Return the one QShortcut of the window bound to this key."""
    found = [
        sc
        for sc in window.findChildren(QShortcut)
        if sc.key() == QKeySequence(name)
    ]
    assert QKeySequence(name).toString() == name, "not a valid Qt key name"
    assert len(found) == 1, name
    return found[0]


@pytest.mark.gui
@pytest.mark.parametrize(
    "name, step",
    [
        ("Ctrl+Shift+Up", 1),
        ("Meta+Shift+Up", 1),
        ("Ctrl+Shift+Down", -1),
        ("Meta+Shift+Down", -1),
    ],
)
def test_plane_keys_move_one_plane(window4d, name, step):
    """Each plane key moves viewer_1 by one plane and viewer_2 follows."""
    window4d.viewer_1.dims.set_current_step(1, 2)
    shortcut(window4d, name).activated.emit()
    assert window4d.viewer_1.dims.current_step[1] == 2 + step
    assert window4d.viewer_2.dims.current_step[1] == 2 + step


@pytest.mark.gui
def test_page_keys_are_not_app_wide_shortcuts(window4d):
    """No application-wide QShortcut is bound to PageUp or PageDown."""
    keys = [sc.key() for sc in window4d.findChildren(QShortcut)]
    assert QKeySequence("PgUp") not in keys
    assert QKeySequence("PgDown") not in keys


@pytest.mark.gui
def test_shift_up_down_are_not_bound(window4d):
    """No application-wide QShortcut is bound to Shift+Up or Shift+Down."""
    keys = [sc.key() for sc in window4d.findChildren(QShortcut)]
    assert QKeySequence("Shift+Up") not in keys
    assert QKeySequence("Shift+Down") not in keys


@pytest.mark.gui
def test_page_keys_step_the_plane_on_a_viewer(window4d):
    """PageUp and PageDown bound on a viewer move the plane by one and stop at the ends."""
    from SECQUOIA.gui.main_window.key_bindings import (
        setup_key_bindings_curation,
    )

    setup_key_bindings_curation(window4d)
    v1 = window4d.viewer_1
    keymap = {str(k): cb for k, cb in v1.keymap.items()}
    up = keymap["PageUp"]
    down = keymap["PageDown"]
    v1.dims.set_current_step(1, 2)
    up(v1)
    assert v1.dims.current_step[1] == 3
    down(v1)
    down(v1)
    assert v1.dims.current_step[1] == 1
    v1.dims.set_current_step(1, 4)
    up(v1)
    assert v1.dims.current_step[1] == 4
    v1.dims.set_current_step(1, 0)
    down(v1)
    assert v1.dims.current_step[1] == 0


@pytest.mark.gui
def test_plane_keys_stop_at_the_ends(window4d):
    """Next plane at the last plane and previous plane at the first plane change nothing."""
    v1 = window4d.viewer_1
    v1.dims.set_current_step(1, 4)
    shortcut(window4d, "Ctrl+Shift+Up").activated.emit()
    assert v1.dims.current_step[1] == 4
    v1.dims.set_current_step(1, 0)
    shortcut(window4d, "Ctrl+Shift+Down").activated.emit()
    assert v1.dims.current_step[1] == 0


@pytest.mark.gui
def test_plane_keys_do_nothing_in_2d(window2d):
    """With (T, Y, X) layers the plane keys leave current_step unchanged."""
    before = tuple(window2d.viewer_1.dims.current_step)
    for name in ("Ctrl+Shift+Up", "Ctrl+Shift+Down"):
        shortcut(window2d, name).activated.emit()
    assert tuple(window2d.viewer_1.dims.current_step) == before


@pytest.mark.gui
def test_plane_keys_ignored_while_typing(window4d, monkeypatch):
    """While a QLineEdit has focus, the plane keys do nothing."""
    edit = QLineEdit()
    monkeypatch.setattr(
        QApplication, "focusWidget", staticmethod(lambda: edit)
    )
    window4d.viewer_1.dims.set_current_step(1, 2)
    shortcut(window4d, "Ctrl+Shift+Up").activated.emit()
    assert window4d.viewer_1.dims.current_step[1] == 2


def test_help_lists_the_plane_keys():
    """The F1 help's Position Navigation section lists both plane keys."""
    rows = {t: r for t, _, r in HelpDocs.HOTKEY_SECTIONS}[
        "Position Navigation"
    ]
    assert (
        None,
        ("action:plane.next", "action:plane.next_viewer"),
        "Next plane (3D)",
    ) in rows
    assert (
        None,
        ("action:plane.previous", "action:plane.previous_viewer"),
        "Previous plane (3D)",
    ) in rows


def test_help_renders_the_two_plane_keys_in_one_cell():
    """The help HTML shows both keys of a plane row, separated by a comma."""
    html = HelpDocs.hotkeys_html()
    assert "<b>Ctrl+Shift+Up</b>, <b>PgUp</b>" in html
    assert "<b>Ctrl+Shift+Down</b>, <b>PgDown</b>" in html


# ---------------------------------------------------------------------------
# Module 8, Task 2: tracks drawn in their plane
# ---------------------------------------------------------------------------


class TrackHost(TracksLayer):
    """Minimal host for the TracksLayer point-array and layer helpers."""

    def __init__(self, viewer=None, planes=5):
        self.z_values = list(range(1, planes + 1))
        self.tracks_cfg = TracksViewConfig()
        self.viewer_fluorescence = [viewer] if viewer is not None else []


def _track_df(**extra):
    """Return a two-row track table; extra keyword arguments add columns."""
    df = pd.DataFrame(
        {
            "track_id": [1, 2],
            "t": [0, 1],
            "YMorphology": [10.0, 20.0],
            "XMorphology": [11.0, 21.0],
            "track_label": ["1_1", "2_1"],
        }
    )
    for name, values in extra.items():
        df[name] = values
    return df


@pytest.fixture
def track_viewer():
    """A hidden napari viewer, closed afterwards."""
    v = napari.Viewer(show=False)
    yield v
    v.close()


def test_track_array_has_a_plane_column_in_3d():
    """In 3D each row is (track_id, t, z, y, x) with z = ZMorphology."""
    arr = TrackHost()._track_point_array(_track_df(ZMorphology=[0, 3]))
    assert arr.shape == (2, 5) and arr[:, 2].tolist() == [0.0, 3.0]


def test_track_plane_falls_back_to_zindex():
    """Without ZMorphology, z is the 0-based plane of ZIndex; no ZIndex column means plane 0."""
    host = TrackHost()
    arr = host._track_point_array(_track_df(ZIndex=[1, 4]))
    assert arr[:, 2].tolist() == [0.0, 3.0]
    arr = host._track_point_array(_track_df())
    assert arr[:, 2].tolist() == [0.0, 0.0]


def test_unknown_track_plane_is_drawn_on_plane_0():
    """A NaN ZMorphology, or a ZIndex not among z_values, gives plane 0."""
    host = TrackHost()
    arr = host._track_point_array(_track_df(ZMorphology=[np.nan, 2]))
    assert arr[:, 2].tolist() == [0.0, 2.0]
    arr = host._track_point_array(_track_df(ZIndex=[9, np.nan]))
    assert arr[:, 2].tolist() == [0.0, 0.0]


def test_track_array_without_ids_in_3d():
    """With with_id=False the rows are (t, z, y, x)."""
    arr = TrackHost()._track_point_array(
        _track_df(ZMorphology=[1, 2]), with_id=False
    )
    assert arr.shape == (2, 4) and arr[:, 1].tolist() == [1.0, 2.0]


def test_track_array_is_unchanged_in_2d():
    """In 2D the array equals today's df[[track_id, t, YMorphology, XMorphology]] as floats."""
    df = _track_df(ZMorphology=[0, 0])
    np.testing.assert_array_equal(
        TrackHost(planes=1)._track_point_array(df),
        df[["track_id", "t", "YMorphology", "XMorphology"]]
        .to_numpy()
        .astype(float),
    )


@pytest.mark.gui
def test_tracks_layer_is_replaced_when_its_size_is_wrong(track_viewer):
    """A 3-dim Tracks layer is replaced by a 4-dim one in 3D, and the reverse in 2D."""
    track_viewer.add_tracks(np.zeros((1, 4)), name="Tracks")
    layer = TrackHost(track_viewer)._ensure_tracks_layer(track_viewer)
    assert layer.ndim == 4 and track_viewer.layers["Tracks"] is layer
    layer = TrackHost(track_viewer, planes=1)._ensure_tracks_layer(
        track_viewer
    )
    assert layer.ndim == 3 and track_viewer.layers["Tracks"] is layer


@pytest.mark.gui
def test_track_labels_have_a_plane_in_3d(track_viewer):
    """TrackLabels points are (t, z, y, x) in 3D and (t, y, x) in 2D."""
    df = _track_df(ZMorphology=[0, 3])
    host = TrackHost(track_viewer)
    # No copies on nearby planes (Module 17).
    host.tracks_cfg.id_plane_depth = 0
    host._update_track_label_layer(track_viewer, df)
    assert track_viewer.layers["TrackLabels"].data.shape == (2, 4)
    TrackHost(track_viewer, planes=1)._update_track_label_layer(
        track_viewer, df
    )
    assert track_viewer.layers["TrackLabels"].data.shape == (2, 3)


# ---- Task 3: edits in the plane shown ----


class EditHost(LabelsEditing, MouseBindings):
    """Host with the edit engine; re-measuring and view refresh are stubbed (Module 9)."""

    _mask_index_from_binding = MeasurementPicking._mask_index_from_binding

    def update_mask_measurements_for_current_track(self, *a, **k):
        """No-op stand-in for the re-measure step (Module 9)."""

    def _refresh_lineage_after_edit(self):
        """No-op stand-in for the lineage refresh."""

    def _lasso_refresh_views(self):
        """No-op stand-in for the lasso view refresh."""


def _edit_setup(ndim):
    """Return (host, viewer, layer) for 4D (ndim=4) or 3D (ndim=3) labels, object 7 at t=1."""
    if ndim == 4:
        labels = np.zeros((2, 5, 32, 32), np.int32)
        labels[1, 1:4, 10:20, 10:20] = 7
    else:
        labels = np.zeros((2, 32, 32), np.int32)
        labels[1, 10:20, 10:20] = 7
    viewer = napari.Viewer(show=False)
    viewer.add_image(np.zeros(labels.shape, np.uint8))
    layer = viewer.add_labels(labels.copy(), name="Segmentation1")
    host = EditHost()
    host.labels = [labels]
    host.current_time_index = 1
    host.viewer_fluorescence = [viewer]
    host.viewer_1 = viewer
    host._corrected_slices = set()
    return host, viewer, layer


@pytest.fixture
def edit3d():
    """(host, viewer, layer) on 4D labels, viewer at (t=1, z=2); viewer closed afterwards."""
    host, viewer, layer = _edit_setup(4)
    viewer.dims.set_current_step(0, 1)
    viewer.dims.set_current_step(1, 2)
    yield host, viewer, layer
    viewer.close()


@pytest.fixture
def edit2d():
    """(host, viewer, layer) on (T, Y, X) labels; viewer closed afterwards."""
    host, viewer, layer = _edit_setup(3)
    yield host, viewer, layer
    viewer.close()


def _paint(host, layer, idx, value=9, mode="paint"):
    """Paint like the brush: edit_begin, data_setitem at idx (tuple of index arrays), finish."""
    host._edit_begin(layer)
    layer.data_setitem(idx, value)
    host._finish_labels_edit(layer, mode)


def _idx4(t, z):
    """Index arrays for a small 3x3 patch at (t, z)."""
    ys, xs = np.meshgrid(np.arange(2, 5), np.arange(2, 5), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    return (np.full(ys.shape, t), np.full(ys.shape, z), ys, xs)


@pytest.mark.gui
def test_paint_in_one_plane_records_mask_t_z(edit3d):
    """A paint at t=1 in plane 2 records exactly {(1, 1, 2)} and writes the plane back to labels."""
    host, viewer, layer = edit3d
    _paint(host, layer, _idx4(1, 2))
    assert host._corrected_slices == {(1, 1, 2)}
    np.testing.assert_array_equal(host.labels[0][1], layer.data[1])


def test_edit_bbox_uses_the_last_two_axes():
    """_edit_bbox on a (Z, H, W) diff returns the (y0, x0, y1, x1) box of the changed pixels."""
    host = EditHost()
    diff = np.zeros((5, 32, 32), bool)
    diff[2, 4:6, 10:13] = True
    assert host._edit_bbox(diff) == (4, 10, 6, 13)


@pytest.mark.gui
def test_edit_without_change_records_nothing_in_3d(edit3d):
    """A 3D edit that changes no voxel adds no corrected slice."""
    host, viewer, layer = edit3d
    host._edit_begin(layer)
    host._finish_labels_edit(layer, "paint")
    assert host._corrected_slices == set()


@pytest.mark.gui
def test_unknown_pre_edit_volume_records_every_plane(edit3d):
    """Without a cached pre-edit volume, every plane of the time point is recorded (D9)."""
    host, viewer, layer = edit3d
    host._edit_begin(layer)
    host._edit_cache.clear()
    host._finish_labels_edit(layer, "paint")
    assert host._corrected_slices == {(1, 1, z) for z in range(5)}


@pytest.mark.gui
def test_undo_restores_the_mask_and_shows_the_edit_plane(edit3d):
    """After a paint in plane 2, moving to plane 4 and undoing restores labels exactly and shows plane 2."""
    host, viewer, layer = edit3d
    before = layer.data.copy()
    _paint(host, layer, _idx4(1, 2))
    viewer.dims.set_current_step(1, 4)
    host._goto_time_for_history(
        host._last_labels_layer_t, host._last_labels_layer_z
    )
    host.undo_labels_edit(layer)
    np.testing.assert_array_equal(layer.data, before)
    assert viewer.dims.current_step[1] == 2
    assert (1, 1, 2) in host._corrected_slices


@pytest.mark.gui
def test_nudge_acts_on_the_plane_shown(edit3d, monkeypatch):
    """']' grows label 7 by 1 px in the plane shown only; other planes are unchanged."""
    host, viewer, layer = edit3d
    monkeypatch.setattr(host, "_nudge_target_layer", lambda: layer)
    layer.selected_label = 7
    before = layer.data.copy()
    assert host._nudge_selected_mask(True)
    changed = np.argwhere(layer.data != before)
    assert set(changed[:, 0]) == {1} and set(changed[:, 1]) == {2}
    assert host._corrected_slices == {(1, 1, 2)}


@pytest.mark.gui
def test_lasso_changes_only_its_plane(edit3d):
    """_lasso_replace on a 4D layer clears label 7 everywhere in the drawn (t, z) plane (even outside the shape) and leaves other planes alone."""
    host, viewer, layer = edit3d
    layer.data[1, 1:4, 10:30, 10:30] = 7
    pts = np.array(
        [[1, 2, 4, 4], [1, 2, 4, 16], [1, 2, 16, 16], [1, 2, 16, 4]], float
    )
    before = layer.data.copy()
    new = MouseBindings._lasso_replace(layer, pts)
    changed = np.argwhere(layer.data != before)
    assert set(map(tuple, changed[:, :2])) == {(1, 2)}
    assert not (layer.data[1, 2] == 7).any()
    assert (layer.data[1, 2, 10:30, 10:30] == 0).sum() > 0
    assert (layer.data[1, 1] == 7).any() and (layer.data[1, 3] == 7).any()
    assert new not in (0, 7)


@pytest.mark.gui
def test_2d_edits_record_mask_t_as_before(edit2d, monkeypatch):
    """With (T, Y, X) labels: paint records {(1, t)}, nudge and lasso act on frame t, undo restores."""
    host, viewer, layer = edit2d
    before = layer.data.copy()
    ys, xs = np.meshgrid(np.arange(2, 5), np.arange(2, 5), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    _paint(host, layer, (np.full(ys.shape, 1), ys, xs))
    assert host._corrected_slices == {(1, 1)}
    assert host._last_labels_layer_z is None
    host.undo_labels_edit(layer)
    np.testing.assert_array_equal(layer.data, before)

    monkeypatch.setattr(host, "_nudge_target_layer", lambda: layer)
    layer.selected_label = 7
    assert host._nudge_selected_mask(True)
    changed = np.argwhere(layer.data != before)
    assert set(changed[:, 0]) == {1}

    pts = np.array([[1, 4, 4], [1, 4, 28], [1, 28, 28], [1, 28, 4]], float)
    before = layer.data.copy()
    MouseBindings._lasso_replace(layer, pts)
    assert set(np.argwhere(layer.data != before)[:, 0]) == {1}


def test_undo_in_2d_keeps_todays_behaviour():
    """In 2D, _goto_time_for_history only sets current_time_index, as today."""
    host = EditHost()
    host.current_time_index = 0
    host._goto_time_for_history(1, None)
    assert host.current_time_index == 1
    host._goto_time_for_history(0)
    assert host.current_time_index == 0


def _undo_like_ctrl_z(host, layer):
    """Do what the Ctrl+Z shortcut does: go to the last edit's time and plane, then undo."""
    host._goto_time_for_history(
        host._last_labels_layer_t, host._last_labels_layer_z
    )
    host.undo_labels_edit(layer)


def _redo_like_ctrl_y(host, layer):
    """Do what the Ctrl+Y shortcut does: go to the last edit's time and plane, then redo."""
    host._goto_time_for_history(
        host._last_labels_layer_t, host._last_labels_layer_z
    )
    host.redo_labels_edit(layer)


@pytest.mark.gui
def test_each_undo_in_a_row_shows_its_plane(edit3d):
    """Two edits in planes 1 and 3, viewer on plane 0: undo shows plane 3 then 1 and restores the mask; redo shows 1 then 3."""
    host, viewer, layer = edit3d
    before = layer.data.copy()
    viewer.dims.set_current_step(1, 1)
    _paint(host, layer, _idx4(1, 1), value=8)
    viewer.dims.set_current_step(1, 3)
    _paint(host, layer, _idx4(1, 3), value=9)
    after = layer.data.copy()
    viewer.dims.set_current_step(1, 0)

    _undo_like_ctrl_z(host, layer)
    assert viewer.dims.current_step[1] == 3
    _undo_like_ctrl_z(host, layer)
    assert viewer.dims.current_step[1] == 1
    np.testing.assert_array_equal(layer.data, before)

    _redo_like_ctrl_y(host, layer)
    assert viewer.dims.current_step[1] == 1
    _redo_like_ctrl_y(host, layer)
    assert viewer.dims.current_step[1] == 3
    np.testing.assert_array_equal(layer.data, after)


@pytest.mark.gui
def test_ctrl_z_passes_the_edit_plane(window4d, monkeypatch):
    """Activating the Ctrl+Z shortcut calls _goto_time_for_history with the last edit's time and plane."""
    seen = []
    dummy = object()
    monkeypatch.setattr(window4d, "_last_labels_layer_t", 1, raising=False)
    monkeypatch.setattr(window4d, "_last_labels_layer_z", 4, raising=False)
    monkeypatch.setattr(window4d, "_labels_target_for_history", lambda: dummy)
    monkeypatch.setattr(
        window4d,
        "_goto_time_for_history",
        lambda t, z=None: seen.append((t, z)),
    )
    monkeypatch.setattr(window4d, "undo_labels_edit", lambda layer: None)
    shortcut(window4d, "Ctrl+Z").activated.emit()
    assert seen == [(1, 4)]


@pytest.mark.gui
def test_full_refresh_draws_tracks_in_4d(track_viewer, monkeypatch):
    """A full refresh in a 4D viewer leaves a (n, 5) Tracks layer and a 4D TrackLabels layer."""
    host = TrackHost(track_viewer)
    monkeypatch.setattr(host, "_sync_tracks_menu_state", lambda: None)
    host.filtered_df = _track_df(
        ZIndex=[1, 4], ZMorphology=[0, 3], TrackNumber=[1, 1]
    )
    host.update_display_track_id(track_ids=None)
    assert track_viewer.layers["Tracks"].data.shape == (2, 5)
    assert track_viewer.layers["TrackLabels"].ndim == 4


@pytest.mark.gui
def test_full_refresh_replaces_a_stale_track_label_layer(
    track_viewer, monkeypatch
):
    """A 4D TrackLabels layer left in a 2D experiment is replaced by a 3-dim one, even with no tracks."""
    host = TrackHost(track_viewer, planes=1)
    monkeypatch.setattr(host, "_sync_tracks_menu_state", lambda: None)
    track_viewer.add_points(np.empty((0, 4)), name="TrackLabels")
    host.update_display_track_id(track_ids=None)
    assert track_viewer.layers["TrackLabels"].ndim == 3
