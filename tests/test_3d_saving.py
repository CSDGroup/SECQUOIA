"""Module 9: saving edited 3D mask planes, re-measuring in 3D, distances and candidates after an edit."""

import hashlib
import logging
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import pytest
from conftest import make_fake_main_window
from test_mask_measurement_update import FakeLabelsLayer

from SECQUOIA.core import zstack
from SECQUOIA.core.quantification import FeatureNaming, quantify
from SECQUOIA.core.quantification.measure import measure_frame
from SECQUOIA.core.quantification.remeasure_object import (
    image_2d,
    measure_edit,
    measurement_columns,
    resolve_edit_target,
    write_measurements,
)
from SECQUOIA.core.segmentation.mask_io import (
    find_exact_mask,
    load_masks,
    save_masks_incremental,
)
from SECQUOIA.core.zstack import PIXEL_SIZE_ENV, Z_STEP_ENV
from SECQUOIA.gui import loading_pipeline

POS = "exp_p0001"


def write_experiment(root, n_t=2, z_values=(1, 2, 3), shape=(12, 12)):
    """Write one uint16 PNG per (t, z) with two objects, return (seg, stack)."""
    seg = root / "seg"
    pos_dir = seg / POS
    pos_dir.mkdir(parents=True)
    for t in range(1, n_t + 1):
        for z in z_values:
            plane = np.zeros(shape, dtype=np.uint16)
            plane[1:6, 1:6] = 1
            plane[7:11, 7:11] = 2
            imageio.imwrite(
                pos_dir / f"{POS}_t{t:05d}_z{z:03d}_w00_m00_mask.png", plane
            )
    return seg, load_masks(str(seg), POS, "png", always_4d=False)


def fingerprints(folder):
    """Map each file name of the folder to the SHA-256 of its bytes."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.iterdir()
    }


def changed_files(before, after):
    """Names whose bytes differ between two fingerprint maps."""
    return sorted(n for n in before if before[n] != after.get(n))


def make_window(fake_main_window, seg, stack, entries, **extra):
    """Fake main window holding the stack and the recorded corrections."""
    attrs = {
        "segmentation_paths": [str(seg)],
        "position_selection": POS,
        "labels": stack,
        "n_masks": 1,
        "image_format": "png",
        "z_values": [1, 2, 3],
        "time_min_selected": 1,
        "time_max_selected": stack.shape[0],
        "_corrected_slices": set(entries),
    }
    attrs.update(extra)
    return fake_main_window(**attrs)


def test_only_the_edited_plane_file_changes(tmp_path, fake_main_window):
    """Saving one edited plane rewrites only that plane's file."""
    seg, stack = write_experiment(tmp_path)
    folder = seg / POS
    stack[1, 1, 1:4, 1:4] = 0
    window = make_window(fake_main_window, seg, stack, {(1, 1, 1)})
    before = fingerprints(folder)

    save_masks_incremental(window)

    after = fingerprints(folder)
    assert set(after) == set(before)
    assert changed_files(before, after) == [
        "exp_p0001_t00002_z002_w00_m00_mask.png"
    ]
    assert window._corrected_slices == set()


def test_the_saved_plane_reloads_exactly(tmp_path, fake_main_window):
    """After saving, reloading the folder gives the edited stack."""
    seg, stack = write_experiment(tmp_path)
    stack[1, 1, 1:4, 1:4] = 0
    save_masks_incremental(
        make_window(fake_main_window, seg, stack, {(1, 1, 1)})
    )

    reloaded = load_masks(str(seg), POS, "png", always_4d=False)

    assert np.array_equal(reloaded, stack)


def test_find_exact_mask_with_z_file(tmp_path):
    """z_file picks the file of that plane; without it the first plane wins."""
    seg, _ = write_experiment(tmp_path)
    pos_dir = str(seg / POS)

    with_z = find_exact_mask(pos_dir, POS, 2, "png", z_file=2)
    without_z = find_exact_mask(pos_dir, POS, 2, "png")

    assert with_z.endswith("exp_p0001_t00002_z002_w00_m00_mask.png")
    assert without_z.endswith("exp_p0001_t00002_z001_w00_m00_mask.png")


def test_a_missing_plane_file_is_created_with_its_name(
    tmp_path, fake_main_window
):
    """A plane whose file is gone is written back under the documented name."""
    seg, stack = write_experiment(tmp_path)
    folder = seg / POS
    name = "exp_p0001_t00001_z003_w00_m00_mask.png"
    (folder / name).unlink()
    before = fingerprints(folder)

    save_masks_incremental(
        make_window(fake_main_window, seg, stack, {(1, 0, 2)})
    )

    after = fingerprints(folder)
    assert set(after) - set(before) == {name}
    assert changed_files(before, after) == []
    assert np.array_equal(imageio.imread(folder / name), stack[0, 2])


def test_deleting_an_object_removes_it_from_every_saved_plane(
    tmp_path, fake_main_window
):
    """Deleting label 2 in all planes of one time point leaves the other intact."""
    seg, stack = write_experiment(tmp_path)
    stack[0][stack[0] == 2] = 0
    entries = {(1, 0, z) for z in range(3)}
    save_masks_incremental(make_window(fake_main_window, seg, stack, entries))

    reloaded = load_masks(str(seg), POS, "png", always_4d=False)

    assert not (reloaded[0] == 2).any()
    assert (reloaded[0] == 1).any()
    assert (reloaded[1] == 2).any()


def test_an_edit_on_a_plane_without_mask_files_is_saved_to_its_own_file(
    tmp_path, fake_main_window
):
    """An edit on a plane that had no mask file creates that plane's file and leaves the other planes' files alone."""
    position_dir = tmp_path / "exp" / POS
    position_dir.mkdir(parents=True)
    seg = tmp_path / "exp" / "Analysis" / "Segmentation_nuclei"
    mask_dir = seg / POS
    mask_dir.mkdir(parents=True)
    for z in (1, 2, 3):
        name = f"{POS}_t00001_z{z:03d}_w00.png"
        imageio.imwrite(position_dir / name, np.full((12, 12), 5, np.uint16))
        if z > 1:
            plane = np.zeros((12, 12), np.uint16)
            plane[1:6, 1:6] = 1
            imageio.imwrite(
                mask_dir / f"{POS}_t00001_z{z:03d}_w00_m00_mask.png", plane
            )
    loader = SimpleNamespace(
        position_selection=str(position_dir),
        image_format="png",
        n_channels=1,
        ids_channels=["w00"],
        FL_identifiers_1="w00",
    )
    stack = loading_pipeline._load_masks_on_image_planes(
        loader, str(seg), 1, 1
    )
    assert stack.shape == (1, 3, 12, 12)
    stack[0, 0, 2:4, 2:4] = 7
    stack[0, 1, 1:3, 1:3] = 0
    window = make_window(
        fake_main_window,
        seg,
        stack,
        {(1, 0, 0), (1, 0, 1)},
        position_selection=str(position_dir),
        time_min_selected=1,
        time_max_selected=1,
    )
    before = fingerprints(mask_dir)

    save_masks_incremental(window)

    first = mask_dir / f"{POS}_t00001_z001_w00_m00_mask.png"
    second = mask_dir / f"{POS}_t00001_z002_w00_m00_mask.png"
    assert first.exists()
    assert np.array_equal(imageio.imread(first), stack[0, 0])
    assert np.array_equal(imageio.imread(second), stack[0, 1])
    after = fingerprints(mask_dir)
    assert set(after) == set(before) | {first.name}
    assert changed_files(before, after) == [second.name]
    assert after[first.name] != before.get(first.name)
    assert all(after[n] == before[n] for n in before if n != second.name)
    assert window._corrected_slices == set()


def test_planes_are_named_from_z_values_not_from_the_index(
    tmp_path, fake_main_window
):
    """With planes 1, 3, 5, editing plane index 1 rewrites the _z003_ file only."""
    seg, stack = write_experiment(tmp_path, z_values=(1, 3, 5))
    folder = seg / POS
    stack[0, 1, 1:4, 1:4] = 0
    window = make_window(
        fake_main_window, seg, stack, {(1, 0, 1)}, z_values=[1, 3, 5]
    )
    before = fingerprints(folder)

    save_masks_incremental(window)

    after = fingerprints(folder)
    assert set(after) == set(before)
    assert changed_files(before, after) == [
        "exp_p0001_t00001_z003_w00_m00_mask.png"
    ]


def test_2d_saving_writes_the_same_bytes_as_before(tmp_path, fake_main_window):
    """2D saving gives the bytes imageio writes for the uint16 frame."""
    seg, stack = write_experiment(tmp_path, z_values=(1,))
    folder = seg / POS
    assert stack.shape == (2, 12, 12)
    stack[1, 1:4, 1:4] = 0
    window = make_window(fake_main_window, seg, stack, {(1, 1)}, z_values=None)
    del window.z_values
    before = fingerprints(folder)

    save_masks_incremental(window)

    after = fingerprints(folder)
    name = "exp_p0001_t00002_z001_w00_m00_mask.png"
    assert changed_files(before, after) == [name]
    expected = tmp_path / "expected.png"
    imageio.imwrite(expected, stack[1].astype(np.uint16))
    assert after[name] == hashlib.sha256(expected.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Re-measuring the edited object in 3D (Module 9, Task 2)
# ---------------------------------------------------------------------------


def _remeasure_window(tmp_path, monkeypatch, *, track=None, units=True):
    """Fake 3D window: (1, 6, 20, 20) varying image, one track row, two stacked labels."""
    if units:
        monkeypatch.setenv(Z_STEP_ENV, "2")
        monkeypatch.setenv(PIXEL_SIZE_ENV, "0.325")
    else:
        monkeypatch.delenv(Z_STEP_ENV, raising=False)
        monkeypatch.setenv(PIXEL_SIZE_ENV, "0.325")
    mw = make_fake_main_window(tmp_path)
    rng = np.random.default_rng(1)
    mw.images = {"w01": rng.uniform(1, 100, (1, 6, 20, 20)).astype(np.float32)}
    mw.z_values = [1, 2, 3, 4, 5, 6]
    mw.current_TrackNumber_plot = 1
    row = {
        "Identification": "fake-001",
        "TrackNumber": 1,
        "t": 0,
        "XMorphology": 9,
        "YMorphology": 9,
        "ZMorphology": 1.0,
        "label_id_m1": 1,
    }
    row.update(track or {})
    mw.track_df = pd.DataFrame([row])
    labels = np.zeros((1, 6, 20, 20), np.uint16)
    labels[0, 0:3, 7:12, 7:12] = 1
    labels[0, 3:6, 7:12, 7:12] = 2
    layer = FakeLabelsLayer(name="Segmentation1", data=labels)
    return mw, layer


def _target(mw, layer):
    """Resolve the edit target of the single track row at t=0."""
    return resolve_edit_target(mw, layer, ident="fake-001", t=0)


def test_image_2d_returns_the_volume_of_a_4d_stack(tmp_path, monkeypatch):
    """A (T, Z, Y, X) stack gives the (Z, Y, X) volume, a (T, Y, X) stack still gives (Y, X)."""
    mw, _ = _remeasure_window(tmp_path, monkeypatch)
    volume = image_2d(mw, "NoBgCorrected", "w01", 0)
    assert volume.shape == (6, 20, 20)
    assert np.array_equal(volume, mw.images["w01"][0])
    mw.images = {"w01": np.ones((2, 20, 20), np.float32)}
    assert image_2d(mw, "NoBgCorrected", "w01", 0).shape == (20, 20)


def test_edit_target_reads_the_label_in_the_track_plane(tmp_path, monkeypatch):
    """Two objects stacked in Z: the target is the label found in the plane of the track."""
    mw, layer = _remeasure_window(tmp_path, monkeypatch)
    mw.track_df["ZMorphology"] = 4.0
    target = _target(mw, layer)
    assert target.label_id == 2
    assert target.labels2d.shape == (6, 20, 20)
    mw.track_df["ZMorphology"] = 1.0
    assert _target(mw, layer).label_id == 1


def test_anchor_plane_falls_back_to_the_object_plane_then_the_viewer(
    tmp_path, monkeypatch
):
    """Without ZMorphology the plane is round(ZMorphologyM1), then the viewer plane."""
    mw, layer = _remeasure_window(tmp_path, monkeypatch)
    mw.track_df = mw.track_df.drop(columns="ZMorphology")
    mw.track_df["ZMorphologyM1"] = 4.4
    assert _target(mw, layer).label_id == 2
    mw.track_df = mw.track_df.drop(columns="ZMorphologyM1")
    mw.track_df["label_id_m1"] = 0
    viewer = SimpleNamespace(
        layers=[layer], dims=SimpleNamespace(ndim=4, current_step=(0, 4, 0, 0))
    )
    mw.viewer_fluorescence = [viewer]
    assert _target(mw, layer).label_id == 2
    viewer.dims.current_step = (0, 1, 0, 0)
    assert _target(mw, layer).label_id == 1


def test_background_under_the_anchor_keeps_the_linked_label(
    tmp_path, monkeypatch
):
    """Erasing the label in the track plane keeps the linked label; erasing it everywhere gives 0."""
    mw, layer = _remeasure_window(tmp_path, monkeypatch)
    layer.data[0, 1][layer.data[0, 1] == 1] = 0
    assert _target(mw, layer).label_id == 1
    layer.data[layer.data == 1] = 0
    assert _target(mw, layer).label_id == 0


def test_remeasured_object_equals_a_full_measurement_of_the_time_point(
    tmp_path, monkeypatch
):
    """After an edit, the re-measured columns equal those of measure_frame on the volume."""
    mw, layer = _remeasure_window(tmp_path, monkeypatch)
    layer.data[0, 2, 7:10, 7:12] = 0
    target = _target(mw, layer)
    assert target.label_id == 1
    write_measurements(mw, target, measure_edit(mw, target))
    row = mw.track_df.iloc[0]

    volume = layer.data[0].astype(np.int32)
    full = measure_frame(
        volume,
        [mw.images["w01"][0]],
        **zstack.measurement_geometry(mw),
    )
    k = list(full.label_ids).index(1)
    naming = FeatureNaming.from_main_window(mw)
    expected = {
        naming.shape_column(prefix, 1): values[k]
        for prefix, values in full.shape.items()
        if values is not None
    }
    expected.update({f"{p}M1": v[k] for p, v in (full.extra or {}).items()})
    expected["ZMorphologyM1"] = full.z[k]
    expected["XMorphologyM1"] = full.x[k]
    expected["YMorphologyM1"] = full.y[k]
    for metric, values in full.intensity[0].items():
        expected[
            naming.intensity_column(f"{metric}NoBgCorrected", "w01", 1)
        ] = values[k]
    for column in (
        "AreaMorphologyM1",
        "VolumeMorphologyM1",
        "SphericityMorphologyM1",
        "ZExtentMorphologyM1",
        "TouchesZEdgeM1",
        "ZMorphologyM1",
        "XMorphologyM1",
        "YMorphologyM1",
    ):
        assert column in expected
    for column, value in expected.items():
        assert row[column] == pytest.approx(float(value)), column
    assert row["ZMorphology"] == 1.0  # the track plane is never overwritten


def test_3d_remeasure_without_units_names_the_variable(
    tmp_path, monkeypatch, caplog
):
    """Without the Z step, no target is resolved, the log names the variable and track_df is unchanged."""
    mw, layer = _remeasure_window(tmp_path, monkeypatch, units=False)
    before = mw.track_df.copy()
    with caplog.at_level(logging.ERROR):
        assert _target(mw, layer) is None
    assert Z_STEP_ENV in caplog.text
    assert mw.track_df.equals(before)


def test_2d_edit_target_unchanged(tmp_path, monkeypatch):
    """With (T, Y, X) labels the target is labels[y, x] and no units are needed."""
    monkeypatch.delenv(Z_STEP_ENV, raising=False)
    mw = make_fake_main_window(tmp_path)
    mw.current_TrackNumber_plot = 1
    layer = FakeLabelsLayer(name="Segmentation1", data=mw.labels[0])
    target = _target(mw, layer)
    assert target.label_id == int(mw.labels[0][0][3, 3]) == 1
    assert target.labels2d.shape == (10, 10)
    columns, _ = measurement_columns(mw, 1)
    assert not any(c.startswith("Volume") for c in columns)


# ---------------------------------------------------------------------------
# Distances and candidates after a 3D edit (Module 9, Task 3)
# ---------------------------------------------------------------------------

DISTANCE_COLUMNS = (
    "label_id_m1",
    "nn_dist_px_m1",
    "alt_label_id_m1",
    "alt_dist_px_m1",
)


@pytest.fixture
def patch_collaborators(monkeypatch):
    """Stub the Qt-side collaborators of the update, as the 2D update tests do."""
    from test_mask_measurement_update import (
        main_window_module,
        measurement_picking_module,
    )

    module = main_window_module()
    picking = measurement_picking_module()
    monkeypatch.setattr(
        picking, "resolve_current_ident", lambda mw: "fake-001"
    )
    monkeypatch.setattr(
        picking, "apply_outlier_selection_for_current_point", lambda mw: None
    )
    monkeypatch.setattr(picking, "update_plot", lambda mw: None)
    return module


def _cuboid_labels():
    """Volume (1, 6, 20, 20): object 1 on planes 0-2, a close object 2 on plane 2 only (the track point lies at the Z centroid of object 1, plane 1), object 3 far on planes 3-5."""
    labels = np.zeros((1, 6, 20, 20), np.uint16)
    labels[0, 0:3, 8:12, 8:12] = 1
    labels[0, 2, 8:12, 12:16] = 2
    labels[0, 3:6, 15:19, 2:5] = 3
    return labels


def _edit_window_3d(tmp_path, monkeypatch, labels):
    """Quantify a 3D fake experiment (two tracks, three objects) and add the edit-path attributes."""
    for name, value in ((Z_STEP_ENV, "2"), (PIXEL_SIZE_ENV, "0.325")):
        monkeypatch.setenv(name, value)
    mw = make_fake_main_window(tmp_path)
    mw.images = {"w01": np.ones((1, 6, 20, 20), np.float32)}
    mw.z_values = [1, 2, 3, 4, 5, 6]
    mw.threshold = 8
    first = mw.track_df.iloc[0]
    rows = []
    for number, (x, y, plane) in enumerate([(10, 10, 2), (3, 16, 5)], start=1):
        row = first.copy()
        row["t"] = 0
        row["TrackNumber"] = number
        row["ID"] = number
        row["XMorphology"] = x
        row["YMorphology"] = y
        row["ZIndex"] = plane
        rows.append(row)
    mw.track_df = pd.DataFrame(rows).reset_index(drop=True)
    mw.labels = [labels.copy()]
    mw.masks = mw.labels
    quantify(mw, progress_cb=lambda *a: None)
    mw.current_TrackNumber_plot = 1
    mw.current_ident_index = 0
    mw.unique_ids = ["fake-001"]
    mw.image_present = {c: np.array([True]) for c in mw.ids_channels}
    mw.current_time_index = 0
    mw.calls = []
    mw._recompute_derived_for_row = lambda *a, **k: None
    mw.update_tracks_for_ids = lambda ids: None
    mw._set_inspected_for_ident = lambda ident, v: None
    mw._find_tree_item_for = lambda ident, _: None
    mw._sync_children_visuals_from_df = lambda item: None
    return mw


def _track1_columns(df):
    """Columns compared for track 1: every column ending in M1 plus the distance and candidate columns."""
    return [c for c in df.columns if c.endswith("M1")] + list(DISTANCE_COLUMNS)


def _row_of_track(df, number):
    """Row of the track with this TrackNumber."""
    return df[df["TrackNumber"] == number].iloc[0]


def test_frame_centroids_of_a_volume_are_x_y_z():
    """frame_centroids on a volume gives ids, (x, y, z) as measure_frame stores them, and voxel counts."""
    from SECQUOIA.core.quantification.candidates import frame_centroids

    volume = np.zeros((6, 20, 20), np.int32)
    volume[0:3, 2:6, 3:8] = 1
    volume[2:6, 10:15, 11:14] = 2
    ids, coords, areas = frame_centroids(volume)
    full = measure_frame(volume, [], z_scale=6.15, voxel_um3=1.0)
    assert ids.tolist() == [1, 2]
    assert coords.shape == (2, 3)
    assert coords[:, 0].tolist() == [float(v) for v in full.x]
    assert coords[:, 1].tolist() == [float(v) for v in full.y]
    assert coords[:, 2].tolist() == [float(v) for v in full.z]
    assert areas.tolist() == [3 * 4 * 5, 4 * 5 * 3]


@pytest.mark.gui
def test_3d_edit_on_unchanged_masks_keeps_every_column(
    tmp_path, monkeypatch, patch_collaborators
):
    """Running the update on unchanged 3D labels leaves every measurement, distance and candidate of track 1 as quantify wrote it."""
    from test_mask_measurement_update import (
        make_layer,
        run_update,
        values_equal,
    )

    labels = _cuboid_labels()
    mw = _edit_window_3d(tmp_path, monkeypatch, labels)
    before = _row_of_track(mw.track_df, 1).copy()
    assert before["label_id_m1"] == 1
    assert before["alt_label_id_m1"] == 2
    run_update(
        mw, make_layer("Segmentation1", labels.copy()), patch_collaborators
    )
    after = _row_of_track(mw.track_df, 1)
    for column in _track1_columns(mw.track_df):
        assert values_equal(before[column], after[column]), (
            column,
            before[column],
            after[column],
        )


@pytest.mark.gui
def test_3d_edit_matches_a_full_recomputation(
    tmp_path, monkeypatch, patch_collaborators
):
    """After erasing part of the linked object in one plane, the update equals a full quantify of the edited labels for track 1."""
    from test_mask_measurement_update import (
        make_layer,
        run_update,
        values_equal,
    )

    original = _cuboid_labels()
    edited = original.copy()
    edited[0, 2, 8:12, 8:10] = 0  # erase half of object 1 in its last plane

    reference = _edit_window_3d(tmp_path / "reference", monkeypatch, edited)
    incremental = _edit_window_3d(
        tmp_path / "incremental", monkeypatch, original
    )
    run_update(
        incremental, make_layer("Segmentation1", edited), patch_collaborators
    )

    ref_row = _row_of_track(reference.track_df, 1)
    inc_row = _row_of_track(incremental.track_df, 1)
    assert (
        inc_row["VolumeMorphologyM1"]
        != _row_of_track(
            _edit_window_3d(
                tmp_path / "plain", monkeypatch, original
            ).track_df,
            1,
        )["VolumeMorphologyM1"]
    )
    ys, xs = np.nonzero(edited[0, 2] == 2)
    for row in (inc_row, ref_row):
        flat = float(
            np.hypot(
                xs.mean() - row["XMorphology"], ys.mean() - row["YMorphology"]
            )
        )
        assert row["alt_label_id_m1"] == 2
        assert np.isfinite(row["alt_dist_px_m1"])
        assert row["alt_dist_px_m1"] != pytest.approx(flat)
        assert row["alt_dist_px_m1"] > flat  # the Z gap adds to the distance
    for column in _track1_columns(reference.track_df):
        a, b = inc_row[column], ref_row[column]
        if pd.isna(a) or pd.isna(b):
            assert values_equal(a, b), column
        else:
            assert float(a) == pytest.approx(float(b)), (column, a, b)


def test_2d_candidates_unchanged():
    """frame_centroids on a 2D frame still gives ids, (rint(c1), rint(c0)) and areas."""
    from SECQUOIA.core.quantification.candidates import frame_centroids

    frame = np.zeros((10, 10), np.int32)
    frame[1:4, 2:6] = 1  # centroid (y, x) = (2, 3.5)
    frame[6:9, 6:9] = 3  # centroid (7, 7)
    ids, xy, areas = frame_centroids(frame)
    assert ids.tolist() == [1, 3]
    assert xy.tolist() == [[4.0, 2.0], [7.0, 7.0]]
    assert areas.tolist() == [12.0, 9.0]
