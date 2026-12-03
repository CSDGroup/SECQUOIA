"""Tests of the 3D (Z, Y, X) measuring engine in measure.py."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import make_fake_main_window
from skimage.measure import regionprops_table

from SECQUOIA.core.quantification import quantify
from SECQUOIA.core.quantification.image_layers import _collect_label_stacks
from SECQUOIA.core.quantification.measure import (
    SHAPE_PROP_TO_PREFIX,
    measure_frame,
    measure_objects,
    measure_single_object,
)
from SECQUOIA.core.quantification.naming import (
    FeatureNaming,
    centroid_columns,
    label_column,
)
from SECQUOIA.core.quantification.progress import ProgressReporter
from SECQUOIA.core.zstack import PIXEL_SIZE_ENV, Z_STEP_ENV


def _two_object_volume():
    """Return a (5, 8, 9) label volume with two objects and its image."""
    labels = np.zeros((5, 8, 9), dtype=np.int32)
    labels[1:3, 1:4, 1:3] = 1
    labels[2:5, 4:7, 5:9] = 2
    image = (np.arange(360).reshape(5, 8, 9) % 17 + 1).astype(np.float32)
    return labels, image


def _main_window_3d(images, labels, z_values):
    """Return the smallest main_window-like object measure_objects needs."""
    return SimpleNamespace(
        images=images,
        labels=labels,
        z_values=z_values,
        basic=SimpleNamespace(flag=False),
        image_present=None,
        ids_channels=list(images),
        n_channels=len(images),
    )


def _measure_rows(main_window):
    """Run measure_objects on `main_window` and return its rows."""
    return measure_objects(
        main_window,
        _collect_label_stacks(main_window.labels),
        FeatureNaming.for_config(main_window.ids_channels, basic=False),
        position=1,
        min_area_pixels=0,
        progress=ProgressReporter(None, 0),
    )


def test_3d_frame_matches_numpy():
    """Voxel count, intensities and (z, y, x) centroid equal NumPy values."""
    labels, image = _two_object_volume()
    m = measure_frame(labels, [image])
    for k, lab in enumerate(m.label_ids):
        inside = labels == lab
        zz, yy, xx = np.nonzero(inside)
        values = image[inside].astype(float)
        assert m.shape["AreaMorphology"][k] == inside.sum()
        assert m.z[k] == pytest.approx(zz.mean())
        assert m.y[k] == np.rint(yy.mean())
        assert m.x[k] == np.rint(xx.mean())
        layer = m.intensity[0]
        assert layer["Mean"][k] == pytest.approx(values.mean())
        assert layer["Sum"][k] == pytest.approx(values.sum())
        assert layer["Min"][k] == values.min()
        assert layer["Max"][k] == values.max()
        assert layer["Std"][k] == pytest.approx(values.std())
        assert layer["CV"][k] == pytest.approx(
            values.std() / values.mean() * 100
        )


def test_3d_frame_leaves_2d_only_shapes_empty():
    """Perimeter, orientation and eccentricity are not measured in 3D, and
    the axis lengths count a plane as z_scale pixels."""
    labels, image = _two_object_volume()
    m = measure_frame(labels, [image])
    assert m.shape["PerimeterMorphology"] is None
    assert m.shape["Orientation"] is None
    assert m.shape["Eccentricity"] is None
    assert len(m.shape["AxisMajorLength"]) == 2
    assert len(m.shape["AxisMinorLength"]) == 2

    properties = ["axis_major_length", "axis_minor_length"]
    plain = regionprops_table(labels, properties=properties)
    scaled = regionprops_table(
        labels, properties=properties, spacing=(6.0, 1.0, 1.0)
    )
    m = measure_frame(labels, [image], z_scale=6.0)
    for key, prefix in (
        ("axis_major_length", "AxisMajorLength"),
        ("axis_minor_length", "AxisMinorLength"),
    ):
        np.testing.assert_allclose(m.shape[prefix], scaled[key])
    # Z is the longest direction at z_scale 6, so the major axis grows
    # (the minor axis lies in the plane and stays the same here).
    assert not np.allclose(
        m.shape["AxisMajorLength"], plain["axis_major_length"]
    )
    area = m.shape["AreaMorphology"]
    np.testing.assert_array_equal(area, [12, 36])


def test_measure_objects_measures_volumes(monkeypatch):
    """measure_objects() measures (T, Z, Y, X) data and writes Z columns."""
    monkeypatch.delenv(Z_STEP_ENV, raising=False)
    monkeypatch.delenv(PIXEL_SIZE_ENV, raising=False)
    labels, image = _two_object_volume()
    window = _main_window_3d(
        {"w01": np.stack([image, image])},
        [np.stack([labels, labels])],
        [1, 2, 3, 4, 5],
    )
    rows = _measure_rows(window)
    assert len(rows) == 4
    row = next(r for r in rows if r["t"] == 0 and r[label_column(1)] == 1)
    assert row["ZMorphology"] == row["ZMorphologyM1"] == pytest.approx(1.5)
    assert row["XMorphology"] == 2  # rint(1.5): half values round to even
    assert row["YMorphology"] == 2
    assert row["AreaMorphologyM1"] == 12.0
    expected = image[labels == 1].astype(float).mean()
    assert row["MeanNoBgCorrectedCh01M1"] == pytest.approx(expected)


def test_single_object_centroid_in_whole_volume():
    """measure_single_object() shifts the crop's centroid back in z, y, x."""
    labels, image = _two_object_volume()
    whole = measure_frame(labels, [image])
    k = int(np.flatnonzero(whole.label_ids == 2)[0])
    single = measure_single_object(labels, [image], 2)
    assert single.z[0] == pytest.approx(whole.z[k])
    # The crop centroid is rounded before the shift, as in 2D, so a half
    # value (x = 6.5) may differ by one pixel from the whole-volume one.
    assert abs(single.y[0] - whole.y[k]) <= 1
    assert abs(single.x[0] - whole.x[k]) <= 1
    assert single.shape["AreaMorphology"][0] == (
        whole.shape["AreaMorphology"][k]
    )
    assert single.intensity[0]["Mean"][0] == pytest.approx(
        whole.intensity[0]["Mean"][k]
    )


def test_2d_frame_unchanged():
    """A 2D frame gives the same shape values, keys and columns as before."""
    labels, image = _two_object_volume()
    labels2d, image2d = labels[2], image[2]
    m = measure_frame(labels2d, [image2d])
    assert m.z is None
    assert m.extra is None
    assert set(m.shape) == set(SHAPE_PROP_TO_PREFIX.values())
    expected = regionprops_table(
        labels2d, properties=["perimeter", "orientation", "eccentricity"]
    )
    np.testing.assert_allclose(
        m.shape["PerimeterMorphology"], expected["perimeter"]
    )
    np.testing.assert_allclose(m.shape["Orientation"], expected["orientation"])
    np.testing.assert_allclose(
        m.shape["Eccentricity"], expected["eccentricity"]
    )

    window = _main_window_3d({"w01": image2d[None]}, [labels2d[None]], [1])
    rows = _measure_rows(window)
    x_col, y_col = centroid_columns(1)
    keys = {
        "Position",
        "t",
        "XMorphology",
        "YMorphology",
        x_col,
        y_col,
        label_column(1),
        "__mask_idx__",
        "AreaMorphologyM1",
        "PerimeterMorphologyM1",
        "OrientationM1",
        "EccentricityM1",
        "AxisMajorLengthM1",
        "AxisMinorLengthM1",
    } | {
        f"{name}NoBgCorrectedCh01M1"
        for name in ("Mean", "Min", "Max", "Sum", "Std", "CV")
    }
    assert rows
    for row in rows:
        assert not any(key.startswith("ZMorphology") for key in row)
        assert set(row) == keys


@pytest.mark.parametrize(
    ("image_shape", "mask_shape"),
    [
        ((2, 4, 8, 9), (2, 5, 8, 9)),
        ((2, 8, 9), (2, 5, 8, 9)),
        ((2, 5, 8, 9), (2, 8, 9)),
    ],
    ids=["other_planes", "2d_image_3d_mask", "3d_image_2d_mask"],
)
def test_mismatched_image_volume_is_skipped(
    monkeypatch, caplog, image_shape, mask_shape
):
    """In a 3D dataset, a channel whose frame shape differs from the mask
    (other planes, 2D image, or 2D mask) is skipped with one warning."""
    monkeypatch.delenv(Z_STEP_ENV, raising=False)
    monkeypatch.delenv(PIXEL_SIZE_ENV, raising=False)
    labels, _ = _two_object_volume()
    if len(mask_shape) == 3:
        labels = labels[2]
    window = _main_window_3d(
        {"w01": np.zeros(image_shape, dtype=np.float32)},
        [np.stack([labels, labels])],
        [1, 2, 3, 4, 5],
    )
    with caplog.at_level(logging.WARNING):
        rows = _measure_rows(window)
    assert len(rows) == 4
    assert all("AreaMorphologyM1" in row for row in rows)
    assert not any("MeanNoBgCorrectedCh01M1" in row for row in rows)
    named = [r for r in caplog.records if "w01" in r.getMessage()]
    assert len(named) == 1


def _edge_volume():
    """Return a (6, 6, 6) label volume with objects at and off the edges."""
    labels = np.zeros((6, 6, 6), dtype=np.int32)
    labels[0:2, 1:4, 1:4] = 1
    labels[2:4, 1:4, 1:4] = 2
    labels[5, 1:4, 1:4] = 3
    return labels


def test_volume_in_cubic_micrometres():
    """Volume is voxels x Z step x pixel size squared, else empty."""
    labels, image = _two_object_volume()
    m = measure_frame(
        labels, [image], z_scale=2 / 0.325, voxel_um3=2 * 0.325**2
    )
    np.testing.assert_allclose(
        m.extra["VolumeMorphology"],
        m.shape["AreaMorphology"] * 0.21125,
    )
    m = measure_frame(labels, [image], z_scale=2 / 0.325, voxel_um3=None)
    assert np.isnan(m.extra["VolumeMorphology"]).all()
    assert np.isfinite(m.extra["SphericityMorphology"]).all()


def test_ball_is_round_and_slab_is_flat():
    """A ball has sphericity in [0.8, 1.0] and a flat slab a lower one."""
    zz, yy, xx = np.indices((15, 15, 15)) - 7
    ball = np.where(xx**2 + yy**2 + zz**2 <= 36, 1, 0).astype(np.int32)
    slab = np.zeros((4, 30, 30), dtype=np.int32)
    slab[1:3, 5:25, 5:25] = 2
    ball_value = measure_frame(ball, [], z_scale=1.0).extra[
        "SphericityMorphology"
    ][0]
    slab_value = measure_frame(slab, [], z_scale=1.0).extra[
        "SphericityMorphology"
    ][0]
    assert 0.8 <= ball_value <= 1.0
    assert slab_value < 0.6


def test_z_extent_and_stack_edge():
    """Planes spanned and edge contact are right for each object."""
    m = measure_frame(_edge_volume(), [])
    np.testing.assert_array_equal(m.extra["ZExtentMorphology"], [2, 2, 1])
    np.testing.assert_array_equal(m.extra["TouchesZEdge"], [1, 0, 1])
    assert np.isfinite(m.extra["SphericityMorphology"]).all()


def test_single_object_uses_the_whole_stack():
    """measure_single_object() checks edge contact in the whole stack."""
    labels = _edge_volume()
    middle = measure_single_object(labels, [], 2)
    np.testing.assert_array_equal(middle.extra["TouchesZEdge"], [0.0])
    np.testing.assert_array_equal(middle.extra["ZExtentMorphology"], [2.0])
    first = measure_single_object(labels, [], 1)
    np.testing.assert_array_equal(first.extra["TouchesZEdge"], [1.0])


def test_rows_carry_3d_columns(monkeypatch):
    """measure_objects() writes the four 3D values per mask."""
    monkeypatch.setenv(Z_STEP_ENV, "2")
    monkeypatch.setenv(PIXEL_SIZE_ENV, "0.325")
    labels, image = _two_object_volume()
    window = _main_window_3d(
        {"w01": np.stack([image, image])},
        [np.stack([labels, labels])],
        [1, 2, 3, 4, 5],
    )
    rows = _measure_rows(window)
    assert rows
    for row in rows:
        for name in (
            "VolumeMorphologyM1",
            "SphericityMorphologyM1",
            "ZExtentMorphologyM1",
            "TouchesZEdgeM1",
        ):
            assert name in row
        assert row["VolumeMorphologyM1"] == pytest.approx(
            row["AreaMorphologyM1"] * 0.21125
        )


def test_quantify_3d_leaves_2d_only_columns_empty(
    tmp_path, no_progress, monkeypatch
):
    """After quantify() on 3D data the perimeter, eccentricity and
    orientation columns are empty, while 2D data keeps its values."""
    monkeypatch.delenv(Z_STEP_ENV, raising=False)
    monkeypatch.delenv(PIXEL_SIZE_ENV, raising=False)
    main_window = make_fake_main_window(tmp_path / "3d")
    image = np.zeros((2, 3, 10, 10), dtype=np.float32)
    image[0, :, 2:5, 2:5] = 10
    image[1, :, 2:5, 2:5] = 20
    mask_1 = np.zeros((2, 3, 10, 10), dtype=np.uint16)
    mask_2 = np.zeros((2, 3, 10, 10), dtype=np.uint16)
    mask_1[:, :, 2:5, 2:5] = 1
    mask_2[:, :, 2:4, 2:4] = 1
    main_window.images = {"w01": image}
    main_window.labels = [mask_1, mask_2]
    main_window.z_values = [1, 2, 3]

    quantify(main_window, progress_cb=no_progress, max_pixel_distance=5)

    df = main_window.track_df
    for mask_idx in (1, 2):
        for prefix in ("PerimeterMorphology", "Eccentricity", "Orientation"):
            assert df[f"{prefix}M{mask_idx}"].isna().all()
    assert df["AreaMorphologyM1"].tolist() == [27, 27]

    main_window_2d = make_fake_main_window(tmp_path / "2d")
    quantify(main_window_2d, progress_cb=no_progress, max_pixel_distance=5)
    assert not main_window_2d.track_df["PerimeterMorphologyM1"].isna().any()
