"""Cell Inspector in 3D: tiles cut from one plane, the Z slider row, and the
plane each panel shows."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication

from SECQUOIA.core import zstack
from SECQUOIA.core.zstack import ZRange
from SECQUOIA.gui.cell_inspector.controller import (
    CellInspectorController,
    opening_plane,
)
from SECQUOIA.gui.cell_inspector.frame_source import CropRequest, FrameSource
from SECQUOIA.gui.cell_inspector.geometry import crop_window
from SECQUOIA.gui.cell_inspector.pane import InspectorPane
from SECQUOIA.gui.cell_inspector.panel import CellInspectorPanel


@pytest.fixture(scope="module")
def qapp():
    """One offscreen QApplication for the module."""
    return QApplication.instance() or QApplication([])


@pytest.fixture
def pane(qapp):
    """A pane built on a main window stand-in with one mask."""
    pane = InspectorPane(SimpleNamespace(n_masks=1))
    yield pane
    pane.deleteLater()


def _volume(value):
    """Build a (2, 5, 32, 32) stack where ``value(t, z)`` fills each plane."""
    stack = np.zeros((2, 5, 32, 32), dtype=np.int32)
    for t in range(2):
        for z in range(5):
            stack[t, z] = value(t, z)
    return stack


def test_tile_is_cut_from_the_requested_plane():
    """A 3D request gives the image and mask crops of the chosen plane."""
    window = SimpleNamespace(
        images={"w00": _volume(lambda t, z: 10 * t + z)},
        labels=[_volume(lambda t, z: z + 1)],
    )
    result = FrameSource(window).read(
        CropRequest("w00", 1, (16, 16), 8, 8, (1,), z_index=3)
    )
    assert result.image.shape == (8, 8)
    assert np.all(result.image == 13)
    assert len(result.labels) == 1
    assert np.all(result.labels[0][1] == 4)


def test_3d_tile_reads_only_its_plane():
    """A 3D request indexes the stack with (t, z), never with t alone."""

    class Recorder:
        def __init__(self, data):
            self.data = data
            self.keys = []

        def __len__(self):
            return len(self.data)

        def __getitem__(self, key):
            self.keys.append(key)
            return self.data[key]

    recorder = Recorder(_volume(lambda t, z: z))
    window = SimpleNamespace(images={"w00": recorder}, labels=None)
    FrameSource(window).read(
        CropRequest("w00", 1, (16, 16), 8, 8, (), z_index=3)
    )
    assert recorder.keys == [(1, 3)]


def test_2d_tiles_are_unchanged():
    """A request without z_index gives the same crops as a direct 2D crop."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (2, 32, 32)).astype(np.uint16)
    mask = rng.integers(0, 4, (2, 32, 32)).astype(np.int32)
    window = SimpleNamespace(images={"w00": image}, labels=[mask])
    result = FrameSource(window).read(
        CropRequest("w00", 1, (10, 12), 8, 8, (1,))
    )
    crop = crop_window(10, 12, 8, 8, 32, 32)
    rows, cols = crop.valid.slices()
    assert np.array_equal(result.image, image[1][rows, cols])
    assert result.image.dtype == image.dtype
    assert np.array_equal(result.labels[0][1], mask[1][rows, cols])
    assert result.labels[0][1].dtype == np.int32


def test_z_slider_is_hidden_until_set(pane):
    """A new pane has its Z row hidden."""
    assert pane._z_row.isHidden()


def test_set_z_controls_sets_range_and_value_without_emitting(pane):
    """Setting the controls covers the whole stack and stays silent."""
    emitted = []
    pane.z_changed.connect(emitted.append)
    pane.set_z_controls(15, 8, ZRange(5, 13, (8,)))
    assert pane.z_slider.minimum() == 0
    assert pane.z_slider.maximum() == 14
    assert pane.z_slider.value() == 8
    assert emitted == []
    assert not pane._z_row.isHidden()
    assert pane.z_info.text() == "plane 9 | object 6-14 | gap 9"


def test_label_shows_the_file_plane_numbers(pane):
    """With plane numbers 2..16 the label names file planes, not positions."""
    pane.set_z_controls(
        15, 8, ZRange(5, 13, (8,)), plane_numbers=list(range(2, 17))
    )
    assert pane.z_info.text() == "plane 10 | object 7-15 | gap 10"
    assert pane.z_slider.value() == 8
    assert (pane.z_slider.minimum(), pane.z_slider.maximum()) == (0, 14)


def test_label_without_an_object_shows_only_the_plane(pane):
    """Without an object range the label holds just the plane number."""
    pane.set_z_controls(15, 3)
    assert pane.z_info.text() == "plane 4"
    pane.set_z_controls(15, 3, plane_numbers=list(range(2, 17)))
    assert pane.z_info.text() == "plane 5"


def test_moving_the_slider_emits_z_changed(pane):
    """Moving the slider reports the new plane once."""
    pane.set_z_controls(15, 8, ZRange(5, 13, (8,)))
    emitted = []
    pane.z_changed.connect(emitted.append)
    pane.z_slider.setValue(10)
    assert emitted == [10]


def test_set_z_controls_none_hides_the_row(pane):
    """Passing None for the number of planes hides the row again."""
    pane.set_z_controls(15, 8)
    assert not pane._z_row.isHidden()
    pane.set_z_controls(None)
    assert pane._z_row.isHidden()


def test_first_plane_is_the_track_plane():
    """With an object, the panel opens on the track point's plane."""
    assert opening_plane(ZRange(5, 13, ()), 8.0, None, 15) == 8
    assert opening_plane(ZRange(5, 13, ()), 2.0, None, 15) == 2
    assert opening_plane(ZRange(5, 13, ()), 8.6, None, 15) == 9


def test_track_plane_above_the_stack_is_clipped():
    """A track plane beyond the last plane opens on the last plane."""
    assert opening_plane(ZRange(5, 13, ()), 20.0, None, 15) == 14


def test_first_plane_is_the_middle_without_a_track_plane():
    """With an object but no track plane, the panel opens on its middle."""
    assert opening_plane(ZRange(5, 13, ()), float("nan"), None, 15) == 9


def test_without_an_object_the_viewer_plane_is_followed():
    """Without an object, the panel opens on the viewer's plane, else 0."""
    assert opening_plane(ZRange(None, None, ()), 8.0, 6, 15) == 6
    assert opening_plane(ZRange(None, None, ()), None, None, 15) == 0


N_PLANES = 15
N_TIMES = 5


def _cell_window():
    """A 3D main window: nucleus (mask 1) on planes 6-8, cell (mask 2) on 5-13 without 8.

    Mask 2 also holds a second object, label 9, on plane indices 0-2.
    """
    image = np.zeros((N_TIMES, N_PLANES, 32, 32), dtype=np.uint16)
    nucleus = np.zeros(image.shape, dtype=np.int32)
    cell = np.zeros(image.shape, dtype=np.int32)
    nucleus[:, 6:9, 12:20, 12:20] = 3
    cell[:, 5:14, 8:24, 8:24] = 7
    cell[:, 8] = 0
    cell[:, 0:3, 0:4, 0:4] = 9
    track_df = pd.DataFrame(
        {
            "Identification": ["A", "A"],
            "TrackNumber": [1, 1],
            "t": [2, 3],
            "ZMorphology": [8.0, 10.0],
            "label_id_m1": [3, 3],
            "label_id_m2": [7, 7],
        }
    )
    viewer = SimpleNamespace(
        dims=SimpleNamespace(ndim=4, current_step=(2, 4, 16, 16))
    )
    return SimpleNamespace(
        images={"w00": image},
        labels=[nucleus, cell],
        n_masks=2,
        z_values=list(range(1, N_PLANES + 1)),
        track_df=track_df,
        ident="A",
        current_TrackNumber_plot=1,
        viewer_1=viewer,
    )


@pytest.fixture
def make_inspector(qapp, monkeypatch):
    """Build a shown inspector whose pane draws the given masks and records requests."""
    built = []

    def make(window, masks):
        panel = CellInspectorPanel(window)
        controller = CellInspectorController(window, panel)
        monkeypatch.setattr(
            controller._camera,
            "state",
            lambda: SimpleNamespace(
                center_x=16.0,
                center_y=16.0,
                visible_width=16.0,
                visible_height=16.0,
            ),
        )
        pane = panel.panes[0]
        pane.current_channel = lambda: "w00"
        pane.current_masks = lambda: masks
        calls = []
        state = controller._states[pane]
        monkeypatch.setattr(
            state.dispatcher,
            "request",
            lambda request, prefetch=(): calls.append(
                (request, list(prefetch))
            ),
        )
        panel.show()
        built.append((controller, panel))
        return controller, pane, calls

    yield make
    for controller, panel in built:
        controller.shutdown()
        panel.hide()
        panel.deleteLater()


def test_panel_shows_the_track_plane_and_the_gap(make_inspector):
    """A panel drawing the cell opens on the track plane and lists the gap."""
    controller, pane, calls = make_inspector(_cell_window(), (2,))
    controller.render()
    assert calls[-1][0].z_index == 8
    assert (pane.z_slider.minimum(), pane.z_slider.maximum()) == (0, 14)
    assert "object 6-14" in pane.z_info.text()
    assert "gap 9" in pane.z_info.text()


def test_all_masks_describe_the_taller_cell(make_inspector):
    """With all masks, the listed planes are the cell's, with no gap."""
    controller, pane, _calls = make_inspector(_cell_window(), (1, 2))
    controller.render()
    assert "object 6-14" in pane.z_info.text()
    assert "gap" not in pane.z_info.text()


def test_manual_plane_is_kept_then_reset_when_the_time_point_changes(
    make_inspector,
):
    """A slider plane survives camera moves and is reset at a new time point."""
    window = _cell_window()
    controller, pane, calls = make_inspector(window, (2,))
    controller.render()
    pane.z_slider.setValue(3)
    assert calls[-1][0].z_index == 3
    controller.render()
    assert calls[-1][0].z_index == 3
    window.viewer_1.dims.current_step = (3, 4, 16, 16)
    controller.render()
    assert calls[-1][0].z_index == 10


def test_mask_change_keeps_the_chosen_plane(make_inspector):
    """Changing the drawn mask keeps the slider plane, as the key ignores masks."""
    controller, pane, calls = make_inspector(_cell_window(), (2,))
    controller.render()
    pane.z_slider.setValue(3)
    state = controller._states[pane]
    assert state.z_choice == 3
    pane.current_masks = lambda: (1,)
    controller.render()
    assert pane.z_slider.value() == 3
    assert state.z_choice == 3
    assert calls[-1][0].z_index == 3


def test_prefetched_tiles_keep_the_plane(make_inspector):
    """Every prefetched neighbouring tile asks for the shown plane."""
    controller, _pane, calls = make_inspector(_cell_window(), (2,))
    controller.render()
    request, prefetch = calls[-1]
    assert request.z_index == 8
    assert prefetch
    assert all(ahead.z_index == request.z_index for ahead in prefetch)


def test_object_planes_are_not_recomputed_on_camera_moves(
    make_inspector, monkeypatch
):
    """The object's planes are computed once per cell and again after an edit."""
    counted = []
    original = zstack.object_z_range

    def counting(objects):
        counted.append(1)
        return original(objects)

    monkeypatch.setattr(zstack, "object_z_range", counting)
    controller, _pane, _calls = make_inspector(_cell_window(), (2,))
    for _ in range(3):
        controller.render()
    assert len(counted) == 1
    controller._apply_label_edit()
    assert len(counted) == 2


def test_2d_slider_is_hidden_and_requests_have_no_plane(make_inspector):
    """With 2D data the request has no plane and the Z row stays hidden."""
    window = SimpleNamespace(
        images={"w00": np.zeros((N_TIMES, 32, 32), dtype=np.uint16)},
        labels=[np.zeros((N_TIMES, 32, 32), dtype=np.int32)],
        n_masks=1,
        z_values=[1],
        track_df=None,
        ident=None,
        current_TrackNumber_plot=None,
        viewer_1=SimpleNamespace(
            dims=SimpleNamespace(ndim=3, current_step=(2, 16, 16))
        ),
    )
    controller, pane, calls = make_inspector(window, (1,))
    controller.render()
    assert calls[-1][0].z_index is None
    assert pane._z_row.isHidden()


def test_relinked_track_point_gets_the_new_objects_planes(
    make_inspector, monkeypatch
):
    """Relinking the track point to another object shows that object's planes."""
    counted = []
    original = zstack.object_z_range

    def counting(objects):
        counted.append(1)
        return original(objects)

    monkeypatch.setattr(zstack, "object_z_range", counting)
    window = _cell_window()
    controller, pane, _calls = make_inspector(window, (2,))
    controller.render()
    assert "object 6-14" in pane.z_info.text()
    window.track_df.loc[window.track_df["t"] == 2, "label_id_m2"] = 9
    controller.render()
    controller.render()
    assert "object 1-3" in pane.z_info.text()
    assert len(counted) == 2


def test_missing_track_number_keeps_the_slider_plane(
    make_inspector, monkeypatch
):
    """A track row without a TrackNumber keeps the slider plane and the cached planes."""
    counted = []
    original = zstack.object_z_range

    def counting(objects):
        counted.append(1)
        return original(objects)

    monkeypatch.setattr(zstack, "object_z_range", counting)
    window = _cell_window()
    window.track_df["TrackNumber"] = np.nan
    controller, pane, calls = make_inspector(window, (2,))
    controller.render()
    pane.z_slider.setValue(3)
    controller.render()
    assert calls[-1][0].z_index == 3
    assert len(counted) == 1


def test_after_a_division_the_selected_track_gives_the_plane(make_inspector):
    """With two tracks of the tree at t, the selected track's row is used."""
    window = _cell_window()
    window.track_df = pd.DataFrame(
        {
            "Identification": ["A", "A"],
            "TrackNumber": [2, 3],
            "t": [2, 2],
            "ZMorphology": [8.0, 1.0],
            "label_id_m1": [3, np.nan],
            "label_id_m2": [7, 9],
        }
    )
    window.current_TrackNumber_plot = 3
    controller, pane, calls = make_inspector(window, (2,))
    controller.render()
    assert calls[-1][0].z_index == 1
    assert "object 1-3" in pane.z_info.text()
    window.current_TrackNumber_plot = 2
    controller.render()
    assert calls[-1][0].z_index == 8
    assert "object 6-14" in pane.z_info.text()
