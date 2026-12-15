"""Module 11: the real SECQUOIA window on a small 3D experiment, end to end.

The module-scoped fixture ``loaded`` writes a 3D experiment in the documented
tTt layout (3 time points, 8 planes, 48 x 48 px, two cells with a nucleus
each), builds the real ``MainWindow`` offscreen, loads the experiment through
``run_loading`` and yields the loaded window. The first 10 tests then check, in
order, that the 3D modules work together in that window. Four more tests check
that a click on a cell shows the plane of its track point.
"""

import hashlib
import re
import time
import types
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QLineEdit,
    QMessageBox,
    QShortcut,
)

from SECQUOIA.core.tatexp_xml import write_z_step

EXP = "20261207TE01"
N_TIMES, N_PLANES, SIZE = 3, 8, 48
LOAD_TIMEOUT_S = 50

# Nucleus (mask 1) and cell (mask 2) of each tree: centre (y, x), radius, and
# 0-based plane indices. Labels equal the tree number.
NUCLEI = {1: ((14, 14), 5, (2, 3, 4)), 2: ((34, 34), 5, (4, 5, 6))}
CELLS = {1: ((14, 14), 9, (1, 2, 3, 4, 5)), 2: ((34, 34), 9, (3, 4, 5, 6, 7))}

# Track points written in the .clt files: tree -> (1-based time points,
# pixel (x, y), 1-based ZIndex). Tree 2 has no point at time point 3.
TRACKS = {1: ((1, 2, 3), (14, 14), 4), 2: ((1, 2), (34, 34), 6)}

TATEXP = """<TATSettings>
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
</TATSettings>
"""

CLT_HEADER = (
    '%% CellLineageTree Version="0.0.5" Encoding="UTF-8" '
    'MinParserVersion="0.0.5"\n'
    "\n%% FrameIndex\n\tTimePoint\n\tFieldOfView\n\tZIndex\n"
    "\tImagingChannel\n"
    '\n%% TrackingData Units="LocalPixel"\n\t% Columns\n\t\t% Frame\n'
    "\t\t\tTimePoint\n\t\t\tFieldOfView\n\t\t\tZIndex\n"
    "\t\t\tImagingChannel\n\t\t% Data\n\t\t\tdouble x\n\t\t\tdouble y\n"
)


def _volume(objects):
    """Return a (Z, Y, X) uint16 volume holding each object's disk in its planes."""
    volume = np.zeros((N_PLANES, SIZE, SIZE), np.uint16)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for label, ((cy, cx), radius, planes) in objects.items():
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2
        for z in planes:
            volume[z][disk] = label
    return volume


def _write_experiment(root):
    """Write the 3D test experiment in the documented tTt layout; return its folder."""
    experiment = root / EXP
    position = f"{EXP}_p0001"
    analysis = experiment / "Analysis"
    (experiment / position).mkdir(parents=True)
    (experiment / f"{EXP}_TATexp.xml").write_text(TATEXP, encoding="utf-8")

    nuclei, cells = _volume(NUCLEI), _volume(CELLS)
    images = {
        "w00": (100 + 400 * (cells > 0)).astype(np.uint16),
        "w01": (100 + 900 * (nuclei > 0)).astype(np.uint16),
    }
    masks = {"Segmentation_nuclei": nuclei, "Segmentation_cells": cells}
    for folder in masks:
        (analysis / folder / position).mkdir(parents=True)
    for t in range(1, N_TIMES + 1):
        for z in range(1, N_PLANES + 1):
            stem = f"{position}_t{t:05d}_z{z:03d}"
            for channel, volume in images.items():
                imageio.imwrite(
                    experiment / position / f"{stem}_{channel}.png",
                    volume[z - 1],
                )
            for folder, volume in masks.items():
                imageio.imwrite(
                    analysis / folder / position / f"{stem}_w00_m00_mask.png",
                    volume[z - 1],
                )

    tracking = analysis / "Tracking_tTt" / EXP / position
    tracking.mkdir(parents=True)
    for tree, (times, (x, y), z_index) in TRACKS.items():
        body = '\t% Cell id=1 cellFate=""\n' + "".join(
            f"\t\t{t};1;{z_index};0;{x * 0.5:.3f};{y * 0.5:.3f}\n"
            for t in times
        )
        (tracking / f"{position}-{tree:03d}PC.clt").write_text(
            CLT_HEADER + body + "\n", encoding="utf-8"
        )
    return experiment


def _build_window(experiment):
    """Create the real main window with what the loading window would set."""
    from SECQUOIA.core.tracking.clt_io import CLTParser
    from SECQUOIA.gui.main_window.main_window import MainWindow

    analysis = experiment / "Analysis"
    tatexp = experiment / f"{EXP}_TATexp.xml"
    parser = CLTParser(tat_xml_path=str(tatexp))
    tracks = parser.load_folder(
        str(analysis / "Tracking_tTt"), str(analysis), cp_tracking=False
    )
    project_dir = analysis / "SECQUOIA_files_tTt" / "Smoke"
    project_dir.mkdir(parents=True, exist_ok=True)

    window = MainWindow()
    settings = {
        "folder": str(experiment),
        "experiment_name": EXP,
        "project_name": "Smoke",
        "project_dir": str(project_dir),
        "tracking_format": "tTt",
        "xml_path": str(tatexp),
        "image_format": "png",
        "n_channels": 2,
        "ids_channels": ["w00", "w01"],
        "available_channels": ["w00", "w01"],
        "n_masks": 2,
        "segmentation_paths": [
            str(analysis / "Segmentation_nuclei"),
            str(analysis / "Segmentation_cells"),
        ],
        "position_folders": [str(experiment / f"{EXP}_p0001")],
        "current_position_index": 0,
        "current_position_number": 1,
        "position_min": 1,
        "position_max": 1,
        "time_min_selected": 1,
        "time_max_selected": N_TIMES,
        "threshold": 30,
        "min_mask_size": 1,
        "dt_seconds": 60,
        "loading_format": "Positions",
        "cp_tracking": False,
        "clt_parser": parser,
        "track_df": tracks,
        "filtered_df": tracks.copy(),
        "df_subset": tracks.copy(),
    }
    for name, value in settings.items():
        setattr(window, name, value)
    window.FL_inputs = [QLineEdit("w00"), QLineEdit("w01")]
    window.create_napari_viewers()
    window.add_viewers_to_layout2()
    window.add_plot_widgets()
    return window


def _close_window(window):
    """Release the viewers and the window without its exit confirmation dialog.

    Like the window's own close, it first detaches the Cell Inspector, stops
    the position preloader and the autosave, and releases the memmaps.
    """
    from SECQUOIA.core.memmap_store import cleanup_memmaps
    from SECQUOIA.gui.cell_inspector.integration import detach_cell_inspector
    from SECQUOIA.gui.loading_pipeline import stop_position_preloader

    detach_cell_inspector(window)
    stop_position_preloader(window)
    window.stop_autosave()
    cleanup_memmaps(window)
    for viewer in (window.viewer_1, window.viewer_2):
        viewer.close()
    window.deleteLater()


def _process(app, rounds=20):
    """Let Qt handle pending events."""
    for _ in range(rounds):
        app.processEvents()


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    """The real window with the 3D test experiment loaded through run_loading."""
    experiment = _write_experiment(tmp_path_factory.mktemp("e2e"))
    write_z_step(experiment / f"{EXP}_TATexp.xml", 2.0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("QT_QPA_PLATFORM", "offscreen")
        for kind in ("warning", "information", "critical", "question"):
            mp.setattr(
                QMessageBox,
                kind,
                staticmethod(lambda *args, **kwargs: QMessageBox.Yes),
            )
        mp.setattr(QMessageBox, "exec", lambda self, *a, **k: QMessageBox.Yes)
        mp.setattr(QDialog, "exec", lambda self, *a, **k: 0)

        from SECQUOIA.gui.loading_pipeline import run_loading

        app = QApplication.instance() or QApplication([])
        window = _build_window(experiment)
        try:
            run_loading(window)
            start = time.time()
            while getattr(window, "_loading_in_progress", False):
                if time.time() - start > LOAD_TIMEOUT_S:
                    pytest.fail("loading did not finish in 50 s")
                app.processEvents()
                time.sleep(0.02)
            _process(app, 50)
            yield window, app, experiment
        finally:
            _close_window(window)


def _row(window, tree, t):
    """Return the index of the track_df row of this tree at time index t."""
    df = window.track_df
    ident = f"{EXP}_p0001-{tree:03d}"
    rows = df.index[
        (df["Identification"].astype(str) == ident) & (df["t"] == t)
    ]
    assert len(rows) == 1, (tree, t)
    return rows[0]


def select(window, tree, t):
    """Select this tree at time index t, as a click in the window would."""
    row = _row(window, tree, t)
    window.ident = str(window.track_df.at[row, "Identification"])
    window.current_TrackNumber_plot = window.track_df.at[row, "TrackNumber"]
    window.viewer_1.dims.set_current_step(0, t)


def erase_block(window, t, z, label, half=1):
    """Erase the centre block of this nucleus in mask 1 at (t, z); return the voxels erased."""
    layer = window.viewer_1.layers["Segmentation1"]
    plane = np.asarray(layer.data[t, z])
    ys, xs = np.nonzero(plane == label)
    cy, cx = int(ys.mean()), int(xs.mean())
    yy, xx = np.mgrid[cy - half : cy + half + 1, cx - half : cx + half + 1]
    inside = plane[yy, xx] == label
    yy, xx = yy[inside], xx[inside]
    window._edit_begin(layer)
    layer.data_setitem((np.full(yy.size, t), np.full(yy.size, z), yy, xx), 0)
    window._finish_labels_edit(layer, "erase")
    return int(yy.size)


def _bound_key(viewer, name):
    """Return the callback napari bound to this key name, or None."""
    for key, callback in viewer.keymap.items():
        if str(key) == name:
            return callback
    return None


def _shortcut(window, name):
    """Return the one QShortcut of the window bound to this key."""
    found = [
        sc
        for sc in window.findChildren(QShortcut)
        if sc.key() == QKeySequence(name)
    ]
    assert len(found) == 1, name
    return found[0]


def _hashes(folder):
    """SHA-256 of every file in the folder, by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.iterdir())
        if path.is_file()
    }


@pytest.mark.gui
def test_every_layer_of_both_viewers_is_4d(loaded):
    """Both viewers and every one of their layers are 4D with (t, z) as first axes."""
    window, _, _ = loaded
    for viewer in (window.viewer_1, window.viewer_2):
        assert viewer.dims.ndim == 4
        assert tuple(viewer.dims.axis_labels)[:2] == ("t", "z")
        assert all(layer.ndim == 4 for layer in viewer.layers)
    names = {
        layer.name
        for v in (window.viewer_1, window.viewer_2)
        for layer in v.layers
    }
    assert {"Segmentation1", "Segmentation2", "Tracks"} <= names


@pytest.mark.gui
def test_every_track_point_is_linked_to_its_object(loaded):
    """Each track point written in a .clt file keeps its pixel and plane and carries its tree's labels."""
    window, _, _ = loaded
    written = [
        (tree, t - 1) for tree, (times, _, _) in TRACKS.items() for t in times
    ]
    rows = [window.track_df.loc[_row(window, tree, t)] for tree, t in written]
    assert len(rows) == 5
    for (tree, _), row in zip(written, rows, strict=True):
        _, (x, y), z_index = TRACKS[tree]
        assert row["XMorphology"] == x
        assert row["YMorphology"] == y
        assert row["ZIndex"] == z_index
        assert row["ZMorphology"] == z_index - 1
        assert int(row["label_id_m1"]) == tree
        assert int(row["label_id_m2"]) == tree


@pytest.mark.gui
def test_moving_the_plane_in_one_viewer_moves_the_other(loaded):
    """A plane change in either viewer is mirrored in the other and keeps the time point."""
    window, app, _ = loaded
    v1, v2 = window.viewer_1, window.viewer_2
    t_before = v1.dims.current_step[0]
    v1.dims.set_current_step(1, 5)
    app.processEvents()
    assert v2.dims.current_step[1] == 5
    v2.dims.set_current_step(1, 2)
    app.processEvents()
    assert v1.dims.current_step[1] == 2
    assert v1.dims.current_step[0] == t_before
    assert v2.dims.current_step[0] == t_before


@pytest.mark.gui
def test_plane_keys_change_the_plane_by_one(loaded):
    """PageUp/PageDown and Ctrl+Shift+Up/Down move the plane by one and viewer_2 follows."""
    window, app, _ = loaded
    v1, v2 = window.viewer_1, window.viewer_2
    up, down = _bound_key(v1, "PageUp"), _bound_key(v1, "PageDown")
    assert up is not None and down is not None

    v1.dims.set_current_step(1, 4)
    up(v1)
    app.processEvents()
    assert (v1.dims.current_step[1], v2.dims.current_step[1]) == (5, 5)
    down(v1)
    down(v1)
    app.processEvents()
    assert (v1.dims.current_step[1], v2.dims.current_step[1]) == (3, 3)

    _shortcut(window, "Ctrl+Shift+Up").activated.emit()
    app.processEvents()
    assert (v1.dims.current_step[1], v2.dims.current_step[1]) == (4, 4)
    _shortcut(window, "Ctrl+Shift+Down").activated.emit()
    app.processEvents()
    assert (v1.dims.current_step[1], v2.dims.current_step[1]) == (3, 3)


@pytest.mark.gui
def test_an_edit_in_one_plane_remeasures_the_object(loaded):
    """Erasing part of a nucleus in one plane records that plane and re-measures its volume."""
    window, app, _ = loaded
    select(window, 1, 1)
    window.viewer_1.dims.set_current_step(1, 3)
    app.processEvents()
    row = _row(window, 1, 1)
    before = float(window.track_df.at[row, "AreaMorphologyM1"])
    window._corrected_slices = set()

    assert erase_block(window, 1, 3, 1) > 0

    assert window._corrected_slices == {(1, 1, 3)}
    measured = float(window.track_df.at[row, "AreaMorphologyM1"])
    expected = int((np.asarray(window.labels[0])[1] == 1).sum())
    assert measured == expected
    assert measured < before


@pytest.mark.gui
def test_saving_rewrites_only_the_edited_plane_file(loaded, monkeypatch):
    """Saving after an edit in one plane writes and changes only that plane's mask file."""
    from SECQUOIA.core.segmentation import mask_io

    window, _, experiment = loaded
    mask_io.save_masks_incremental(window)
    folders = [
        experiment / "Analysis" / name / f"{EXP}_p0001"
        for name in ("Segmentation_nuclei", "Segmentation_cells")
    ]
    before = _hashes(folders[0])
    mtimes = {p: p.stat().st_mtime_ns for f in folders for p in f.iterdir()}

    # Record every file the save writes, then write it as usual.
    written = []
    real_imwrite = mask_io.imageio.imwrite

    def spy(path, *args, **kwargs):
        written.append(Path(path).name)
        return real_imwrite(path, *args, **kwargs)

    monkeypatch.setattr(mask_io.imageio, "imwrite", spy)

    # half=2: the 3 x 3 centre block was already erased by the previous test.
    assert erase_block(window, 1, 3, 1, half=2) > 0
    mask_io.save_masks_incremental(window)

    edited = f"{EXP}_p0001_t00002_z004_w00_m00_mask.png"
    assert written == [edited]
    touched = {
        p.name for p, mtime in mtimes.items() if p.stat().st_mtime_ns != mtime
    }
    assert touched <= {edited}
    assert {len(list(f.iterdir())) for f in folders} == {N_TIMES * N_PLANES}
    after = _hashes(folders[0])
    assert set(after) == set(before)
    changed = [name for name in after if after[name] != before[name]]
    assert changed == [edited]
    assert not window._corrected_slices


@pytest.mark.gui
def test_lasso_changes_only_its_plane(loaded):
    """A lasso drawn at (t=0, z=2) changes mask 1 in that plane only."""
    from SECQUOIA.gui.main_window.mouse_bindings import MouseBindings

    window, _, _ = loaded
    layer = window.viewer_1.layers["Segmentation1"]
    corners = np.array(
        [[0, 2, 20, 20], [0, 2, 20, 28], [0, 2, 28, 28], [0, 2, 28, 20]], float
    )
    before = np.asarray(layer.data).copy()
    MouseBindings._lasso_replace(layer, corners)
    changed = np.argwhere(np.asarray(layer.data) != before)[:, :2]
    assert {(int(t), int(z)) for t, z in changed} == {(0, 2)}


@pytest.mark.gui
def test_cell_inspector_opens_on_the_track_plane_and_keeps_a_chosen_plane(
    loaded,
):
    """The Cell Inspector opens on the track point's plane and keeps a plane picked by hand."""
    from SECQUOIA.gui.cell_inspector.integration import open_cell_inspector

    window, app, _ = loaded
    select(window, 1, 1)
    window.viewer_1.dims.set_current_step(1, 0)
    app.processEvents()
    controller = open_cell_inspector(window)
    _process(app)
    assert controller is not None
    pane = window.cell_inspector_panel.panes[0]
    controller.render_pane(pane)

    assert pane.z_slider.value() == 3
    assert not pane._z_row.isHidden()

    pane.z_slider.setValue(1)
    _process(app)
    controller.render()
    assert pane.z_slider.value() == 1
    assert controller._states[pane].z_choice == 1


@pytest.mark.gui
def test_arithmetic_preview_shows_the_displayed_plane(loaded):
    """The mask arithmetic dialog previews the plane shown in the viewer."""
    from SECQUOIA.gui.dialogs.arithmetic_dialog import MaskArithmeticDialog

    window, app, _ = loaded
    window.viewer_1.dims.set_current_step(1, 5)
    app.processEvents()
    dialog = MaskArithmeticDialog(window)
    try:
        dialog.update_preview()
        assert dialog.z == 5
        pixmap = dialog.preview_label.pixmap()
        assert pixmap is not None and not pixmap.isNull()
    finally:
        dialog.deleteLater()


@pytest.mark.gui
def test_3d_features_are_offered_and_2d_only_columns_are_empty(loaded):
    """The 3D features are offered and the 2D-only columns hold no value, gap rows included."""
    window, _, _ = loaded
    df = window.track_df
    gap = (df["Identification"].astype(str) == f"{EXP}_p0001-002") & (
        df["t"] == 2
    )
    assert gap.sum() == 1, "gap filling did not add tree 2 at t index 2"

    wanted = {
        "VolumeMorphology",
        "SphericityMorphology",
        "ZExtentMorphology",
        "TouchesZEdge",
    }
    assert wanted <= set(window._feature_defs)
    assert not {"PerimeterMorphology", "Eccentricity", "Orientation"} & set(
        window._feature_defs
    )

    pattern = re.compile(r"(PerimeterMorphology|Eccentricity|Orientation)M\d+")
    columns = [c for c in df.columns if pattern.fullmatch(str(c))]
    assert columns, "no 2D-only column in track_df"
    for column in columns:
        assert df[column].isna().all(), column


def _planes(window):
    """Return the plane shown in viewer_1 and viewer_2."""
    return (
        window.viewer_1.dims.current_step[1],
        window.viewer_2.dims.current_step[1],
    )


def _plane_zero(window, app):
    """Show plane 0 in both viewers and give the window the folder list the loader sets."""
    window.folder_list = [str(window.folder)]
    window.viewer_1.dims.set_current_step(1, 0)
    app.processEvents()
    assert _planes(window) == (0, 0)


@pytest.mark.gui
def test_a_plot_click_shows_the_track_point_plane(loaded, monkeypatch):
    """A click in a dynamics plot moves both viewers to the clicked cell's plane."""
    from qtpy.QtCore import Qt

    from SECQUOIA.gui.main_window import mouse_bindings

    window, app, _ = loaded
    select(window, 2, 0)
    _plane_zero(window, app)
    monkeypatch.setattr(
        mouse_bindings, "_map_click_to_data_coords", lambda *a: (1.0, 0.0)
    )
    event = types.SimpleNamespace(button=lambda: Qt.LeftButton)
    mouse_bindings.on_plot_single_click(window, window.plot_widget_1, 1, event)
    app.processEvents()
    assert _planes(window) == (5, 5)


@pytest.mark.gui
def test_a_lineage_tree_click_shows_the_track_point_plane(loaded, monkeypatch):
    """A click in the lineage tree moves both viewers to the clicked cell's plane."""
    from qtpy.QtCore import QPointF, Qt

    from SECQUOIA.gui.lineage_tree.lineage_tree import lineage_tree

    window, app, _ = loaded
    select(window, 2, 0)
    _plane_zero(window, app)
    lineage_tree(window)
    view = window.graph3_view
    monkeypatch.setattr(
        view.plot.vb, "mapSceneToView", lambda point: QPointF(0, 0)
    )
    monkeypatch.setattr(view, "_nearest_track", lambda *a: 1)
    monkeypatch.setattr(view, "_frame_at", lambda *a: 1)
    event = types.SimpleNamespace(
        button=lambda: Qt.LeftButton,
        double=lambda: False,
        scenePos=lambda: QPointF(0, 0),
        modifiers=lambda: Qt.NoModifier,
        accept=lambda: None,
    )
    view._on_plot_click(event)
    app.processEvents()
    assert _planes(window) == (5, 5)


@pytest.mark.gui
def test_a_curation_tree_click_shows_the_track_point_plane(loaded):
    """A click on a track in the curation tree moves both viewers to its plane."""
    from qtpy.QtWidgets import QTreeWidgetItem

    from SECQUOIA.gui.track_selection import handle_item_click

    window, app, _ = loaded
    select(window, 2, 0)
    _plane_zero(window, app)
    parent = QTreeWidgetItem(["001"])
    child = QTreeWidgetItem(["1"])
    parent.addChild(child)
    handle_item_click(window, child)
    app.processEvents()
    assert _planes(window) == (3, 3)


@pytest.mark.gui
def test_changing_time_with_the_keyboard_keeps_the_plane(loaded):
    """Moving in time without a click keeps a plane chosen by hand (decision D1)."""
    from SECQUOIA.utils.helpers import change_time_point

    window, app, _ = loaded
    select(window, 1, 0)
    _plane_zero(window, app)
    change_time_point(window, 1)
    app.processEvents()
    assert _planes(window) == (0, 0)


@pytest.mark.gui
def test_the_lineage_heatmap_offers_no_flat_only_feature(loaded, monkeypatch):
    """The lineage tree's heatmap catalog is built without the flat-only columns in 3D."""
    from SECQUOIA.gui.lineage_tree import lineage_view

    window, app, _ = loaded
    captured = []
    real = lineage_view.FeatureCatalog.from_columns

    def spy(columns, *args, **kwargs):
        captured.extend(columns)
        return real(columns, *args, **kwargs)

    monkeypatch.setattr(lineage_view.FeatureCatalog, "from_columns", spy)
    view = lineage_view.LineageTreeView(
        window.track_df,
        window.ident,
        render_mode="heatmap",
        main_window=window,
    )
    view._build_heatmap_mode()
    app.processEvents()
    assert captured
    assert "VolumeMorphologyM1" in captured
    pattern = re.compile(r"(PerimeterMorphology|Eccentricity|Orientation)M\d+")
    assert not [c for c in captured if pattern.fullmatch(str(c))]
