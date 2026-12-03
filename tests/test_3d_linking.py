"""Module 4 tests: 3D distances, label lookup and direct hits in matching.py.

Coordinates are rows of (x, y) or (x, y, z), with z a 0-based plane.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import make_fake_main_window

from SECQUOIA.core.quantification import quantify
from SECQUOIA.core.quantification.matching import (
    _distance_matrix,
    _prepare_track_columns,
    assign_objects_to_tracks,
    assign_with_direct_hits,
    greedy_nearest_assign,
    lookup_labels_at_points,
    second_nearest_within,
)
from SECQUOIA.core.quantification.naming import FeatureNaming
from SECQUOIA.core.zstack import PIXEL_SIZE_ENV, Z_STEP_ENV


def test_3d_distance_example_is_13_3_px():
    """Δx=3, Δy=4 px and Δz=2 planes with z_scale 6.15 give 13.3 px (4.3 µm)."""
    d = _distance_matrix(
        np.array([[3.0, 4.0, 2.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        axis_scale=(1.0, 1.0, 6.15),
    )
    assert d.shape == (1, 1)
    assert round(float(d[0, 0]), 1) == 13.3
    assert round(float(d[0, 0]) * 0.325, 1) == 4.3


def test_2d_distances_are_bit_identical_to_hypot():
    """Without a scale, 2D distances equal the old np.hypot values exactly."""
    rng = np.random.default_rng(0)
    tracks = rng.uniform(0, 2304, (40, 2))
    objects = np.round(rng.uniform(0, 2304, (50, 2)))
    expected = np.hypot(
        tracks[:, [0]] - objects[:, 0][None, :],
        tracks[:, [1]] - objects[:, 1][None, :],
    )
    assert np.array_equal(_distance_matrix(tracks, objects), expected)


def test_stacked_cells_link_by_plane():
    """Two cells stacked in Z link to the cell of each point's plane; X/Y alone swaps them."""
    objects = np.array([[10.0, 10.0, 1.0], [11.0, 10.0, 6.0]])  # A low, B high
    tracks = np.array(
        [[11.0, 10.0, 1.0], [10.0, 10.0, 6.0]]
    )  # clicks in A, in B
    flat, _ = greedy_nearest_assign(tracks[:, :2], objects[:, :2], 20.0)
    assert flat.tolist() == [1, 0]  # X/Y only: swapped
    idx, _ = greedy_nearest_assign(
        tracks, objects, 20.0, axis_scale=(1.0, 1.0, 6.15)
    )
    assert idx.tolist() == [0, 1]


def test_second_nearest_uses_the_scale():
    """The second candidate is measured in 3D when a scale is given."""
    objects = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 3.0], [4.0, 0.0, 0.0]])
    idx, dist = second_nearest_within(
        np.array([[0.0, 0.0, 0.0]]),
        objects,
        np.array([0]),
        10.0,
        axis_scale=(1.0, 1.0, 6.15),
    )
    assert idx.tolist() == [2]
    assert dist.tolist() == [4.0]


def test_lookup_labels_at_points():
    """The label under each (z, y, x) point is read in its own plane, rounding to the voxel."""
    volume = np.zeros((3, 5, 5), dtype=np.uint16)
    volume[0, 1, 1] = 4
    volume[2, 3, 2] = 7
    points = np.array([[0.0, 1.2, 0.8], [2.0, 3.0, 2.0], [1.0, 3.0, 2.0]])
    assert lookup_labels_at_points(volume, points).tolist() == [4, 7, 0]


def test_lookup_labels_outside_or_nan_is_zero():
    """Points outside the volume or with a NaN or infinite coordinate get label 0."""
    volume = np.ones((2, 4, 4), dtype=np.uint16)
    points = np.array(
        [
            [-1.0, 1.0, 1.0],
            [0.0, 4.0, 1.0],
            [np.nan, 1.0, 1.0],
            [1.0, 3.4, 3.4],
            [np.inf, 1.0, 1.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = lookup_labels_at_points(volume, points)
    assert labels.tolist() == [0, 0, 0, 1, 0]


def test_unknown_depth_never_matches_without_one_to_one():
    """A track with a NaN depth gets no object and an inf distance, even when objects may be shared."""
    idx, dist = greedy_nearest_assign(
        np.array([[0.0, 0.0, np.nan]]),
        np.array([[50.0, 0.0, 0.0]]),
        5.0,
        one_to_one=False,
        axis_scale=(1.0, 1.0, 6.15),
    )
    assert idx.tolist() == [-1]
    assert np.isinf(dist).all()


def test_direct_hit_wins_beyond_max_distance():
    """A track inside an object keeps it even when the centroid is beyond max_dist."""
    objects = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    tracks = np.array([[2.0, 0.0, 0.0]])
    idx, dist = assign_with_direct_hits(
        tracks, objects, np.array([1]), 5.0, axis_scale=(1.0, 1.0, 6.15)
    )
    assert idx.tolist() == [1]
    assert dist.tolist() == [28.0]


def test_two_direct_hits_on_one_object():
    """Two tracks inside one object: the closer keeps it, the other is matched by distance."""
    objects = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    tracks = np.array([[4.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    idx, _ = assign_with_direct_hits(
        tracks, objects, np.array([0, 0]), 10.0, axis_scale=(1.0, 1.0, 6.15)
    )
    assert idx.tolist() == [1, 0]


def test_no_direct_hit_falls_back_to_distance():
    """Without any direct hit the result equals greedy_nearest_assign."""
    rng = np.random.default_rng(1)
    tracks = rng.uniform(0, 50, (8, 3))
    objects = rng.uniform(0, 50, (6, 3))
    scale = (1.0, 1.0, 6.15)
    expected = greedy_nearest_assign(tracks, objects, 15.0, axis_scale=scale)
    got = assign_with_direct_hits(
        tracks, objects, np.full(8, -1), 15.0, axis_scale=scale
    )
    assert got[0].tolist() == expected[0].tolist()
    assert np.array_equal(got[1], expected[1])


def test_point_beyond_max_distance_links_to_nothing():
    """A track farther than max_dist from every object, with no direct hit, stays unmatched."""
    idx, dist = assign_with_direct_hits(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 2.0]]),
        np.array([-1]),
        10.0,
        axis_scale=(1.0, 1.0, 6.15),
    )
    assert idx.tolist() == [-1]
    assert np.isinf(dist).all()


def _window_3d(tmp_path, track_points, *, threshold=5, drop_zindex=False):
    """Fake main window with (1, 6, 20, 20) images and one track row per (x, y, plane) point."""
    main_window = make_fake_main_window(tmp_path)
    main_window.images = {"w01": np.ones((1, 6, 20, 20), np.float32)}
    main_window.z_values = [1, 2, 3, 4, 5, 6]
    main_window.threshold = threshold
    first = main_window.track_df.iloc[0]
    rows = []
    for number, (x, y, plane) in enumerate(track_points, start=1):
        row = first.copy()
        row["t"] = 0
        row["TrackNumber"] = number
        row["ID"] = number
        row["XMorphology"] = x
        row["YMorphology"] = y
        row["ZIndex"] = plane
        rows.append(row)
    track_df = pd.DataFrame(rows).reset_index(drop=True)
    if drop_zindex:
        track_df = track_df.drop(columns="ZIndex")
    main_window.track_df = track_df
    return main_window


def _quantify_3d(
    tmp_path,
    labels,
    track_points,
    *,
    threshold=5,
    z_step="2",
    pixel="0.325",
    monkeypatch,
    drop_zindex=False,
    main_window=None,
):
    """Run quantify() on 3D label stacks and tracks given as (x, y, plane) points."""
    for name, value in ((Z_STEP_ENV, z_step), (PIXEL_SIZE_ENV, pixel)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    if main_window is None:
        main_window = _window_3d(
            tmp_path,
            track_points,
            threshold=threshold,
            drop_zindex=drop_zindex,
        )
    main_window.labels = list(labels)
    main_window.masks = list(labels)
    quantify(main_window, progress_cb=lambda *a: None)
    return main_window.track_df.sort_values("TrackNumber").reset_index(
        drop=True
    )


def test_quantify_links_stacked_cells_by_plane(tmp_path, monkeypatch):
    """Two cells stacked in Z at the same X/Y link to the cell of each point's plane."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 0:2, 8:12, 8:12] = 1  # low cell, planes 1-2
    mask[0, 4:6, 8:12, 9:13] = 2  # high cell, planes 5-6
    df = _quantify_3d(
        tmp_path, [mask], [(11, 10, 1), (10, 10, 6)], monkeypatch=monkeypatch
    )
    assert df["label_id_m1"].tolist() == [1, 2]
    assert df["ZMorphology"].tolist() == [0.0, 5.0]
    assert df["ZMorphologyM1"].tolist() == [0.5, 4.5]


def test_point_outside_nucleus_links_by_3d_distance(tmp_path, monkeypatch):
    """A point inside a cell but outside its nucleus links to that nucleus by 3D distance."""
    nuclei = np.zeros((1, 6, 20, 20), np.uint16)
    cells = np.zeros((1, 6, 20, 20), np.uint16)
    cells[0, 0:3, 4:16, 4:16] = 1
    nuclei[0, 0:3, 8:11, 8:11] = 1  # nucleus of cell 1, planes 1-3
    cells[0, 3:6, 4:16, 4:16] = 2
    nuclei[0, 3:6, 11:14, 11:14] = 2  # nucleus of cell 2, planes 4-6
    # Clicked on plane 2, outside both nuclei, nearer nucleus 2 in X/Y.
    df = _quantify_3d(
        tmp_path,
        [nuclei, cells],
        [(12, 12, 2)],
        threshold=10,
        monkeypatch=monkeypatch,
    )
    assert df["label_id_m2"].tolist() == [1]  # direct hit on the cell
    assert df["label_id_m1"].tolist() == [1]  # nucleus by 3D distance


def test_quantify_point_beyond_max_distance_links_to_nothing(
    tmp_path, monkeypatch
):
    """A point outside every object and farther than the threshold gets no link."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 4:6, 8:12, 8:12] = 1
    df = _quantify_3d(
        tmp_path, [mask], [(10, 10, 1)], threshold=5, monkeypatch=monkeypatch
    )
    assert df["label_id_m1"].tolist() == [0]
    assert df["VolumeMorphologyM1"].isna().all()


def test_3d_columns_are_copied_to_tracks(tmp_path, monkeypatch):
    """The matched object's Z centroid and four 3D-only values reach its track row."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 1:4, 8:12, 8:12] = 1
    df = _quantify_3d(tmp_path, [mask], [(10, 10, 3)], monkeypatch=monkeypatch)
    row = df.iloc[0]
    assert row["ZMorphologyM1"] == 2.0
    assert row["ZExtentMorphologyM1"] == 3
    assert row["TouchesZEdgeM1"] == 0
    assert row["VolumeMorphologyM1"] == pytest.approx(48 * 2 * 0.325**2)
    assert np.isfinite(row["SphericityMorphologyM1"])


def test_unmatched_track_gets_no_3d_values(tmp_path, monkeypatch):
    """A second quantify run leaves a now unmatched track with NaN 3D values."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 1:4, 8:12, 8:12] = 1
    points = [(10, 10, 3)]
    main_window = _window_3d(tmp_path, points)
    df = _quantify_3d(
        tmp_path,
        [mask],
        points,
        monkeypatch=monkeypatch,
        main_window=main_window,
    )
    assert df["label_id_m1"].tolist() == [1]
    assert df["VolumeMorphologyM1"].notna().all()

    moved = np.zeros((1, 6, 20, 20), np.uint16)
    moved[0, 1:4, 1:3, 1:3] = 1  # far away from the track point
    df = _quantify_3d(
        tmp_path,
        [moved],
        points,
        monkeypatch=monkeypatch,
        main_window=main_window,
    )
    for prefix in (
        "ZMorphology",
        "VolumeMorphology",
        "SphericityMorphology",
        "ZExtentMorphology",
        "TouchesZEdge",
    ):
        assert df[f"{prefix}M1"].isna().all()


def test_strategy_comparison_uses_direct_hits(tmp_path, monkeypatch, caplog):
    """With the comparison switch on, the other strategies also use direct hits, so none differs."""
    monkeypatch.setenv("SECQUOIA_COMPARE_MATCHING", "1")
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 0:3, 2:14, 2:14] = 1  # wide cell
    mask[0, 0:3, 8:12, 15:18] = (
        2  # small cell, nearer to the point by centroid
    )
    with caplog.at_level(logging.INFO):
        df = _quantify_3d(
            tmp_path,
            [mask],
            [(13, 10, 2)],
            threshold=10,
            monkeypatch=monkeypatch,
        )
    assert df["label_id_m1"].tolist() == [1]  # direct hit, not the nearer one
    assert "0 under legacy" in caplog.text
    assert "0 under optimal" in caplog.text


def test_track_with_unknown_plane_stays_unmatched(tmp_path, monkeypatch):
    """A track whose ZIndex is not in z_values is left unmatched without an error."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 1:4, 8:12, 8:12] = 1
    df = _quantify_3d(tmp_path, [mask], [(10, 10, 9)], monkeypatch=monkeypatch)
    assert df["ZMorphology"].isna().all()
    assert df["label_id_m1"].tolist() == [0]


@pytest.mark.parametrize(
    ("unknown", "variable"),
    [("z_step", Z_STEP_ENV), ("pixel", PIXEL_SIZE_ENV)],
)
def test_3d_quantify_without_units_measures_nothing(
    tmp_path, monkeypatch, caplog, unknown, variable
):
    """Without a Z step or pixel size, quantify() on 3D data measures nothing and asks for the variable."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 0:2, 8:12, 8:12] = 1
    main_window = _window_3d(tmp_path, [(11, 10, 1)])
    before = main_window.track_df.copy()
    with caplog.at_level(logging.ERROR):
        _quantify_3d(
            tmp_path,
            [mask],
            [],
            monkeypatch=monkeypatch,
            main_window=main_window,
            **{unknown: None},
        )
    pd.testing.assert_frame_equal(main_window.track_df, before)
    assert variable in caplog.text


def test_2d_quantify_needs_no_z_step(tmp_path, monkeypatch, caplog):
    """2D data is measured as before when no Z step or pixel size is set."""
    monkeypatch.delenv(Z_STEP_ENV, raising=False)
    monkeypatch.delenv(PIXEL_SIZE_ENV, raising=False)
    main_window = make_fake_main_window(tmp_path)
    with caplog.at_level(logging.ERROR):
        quantify(main_window, progress_cb=lambda *a: None)
    assert main_window.track_df["AreaMorphologyM1"].tolist() == [9, 9]
    assert Z_STEP_ENV not in caplog.text


def test_tracks_without_zindex_column_are_on_plane_1(tmp_path, monkeypatch):
    """With 3D masks, a track table without ZIndex (all points on plane 1) is read as plane 1 (D3)."""
    mask = np.zeros((1, 6, 20, 20), np.uint16)
    mask[0, 0:2, 8:12, 8:12] = 1
    mask[0, 4:6, 8:12, 9:13] = 2
    df = _quantify_3d(
        tmp_path,
        [mask],
        [(11, 10, 1)],
        monkeypatch=monkeypatch,
        drop_zindex=True,
    )
    assert df["ZMorphology"].tolist() == [0.0]
    assert df["label_id_m1"].tolist() == [1]


def test_2d_links_unchanged(tmp_path):
    """2D quantify adds no 3D column, and z_scale without ZMorphology changes nothing."""
    main_window = make_fake_main_window(tmp_path)
    quantify(main_window, progress_cb=lambda *a: None)
    df = main_window.track_df
    assert "ZMorphology" not in df.columns
    assert not [c for c in df.columns if c.startswith("VolumeMorphology")]
    assert not [c for c in df.columns if c.startswith("TouchesZEdge")]

    naming_inputs = pd.DataFrame(
        {
            "t": [0, 0],
            "__mask_idx__": [1, 1],
            "XMorphology": [3.0, 20.0],
            "YMorphology": [3.0, 20.0],
            "label_id_m1": [1, 2],
            "AreaMorphologyM1": [9.0, 4.0],
        }
    )
    tracks = pd.DataFrame(
        {
            "t": [0, 0],
            "XMorphology": [3.5, 19.0],
            "YMorphology": [3.0, 21.0],
        }
    )
    naming = FeatureNaming.from_main_window(main_window)

    def run(**kwargs):
        merged = _prepare_track_columns(
            tracks.copy(), naming_inputs, [1], naming
        )
        return assign_objects_to_tracks(
            merged,
            naming_inputs,
            [1],
            naming,
            max_pixel_distance=5.0,
            one_to_one=True,
            **kwargs,
        )

    plain = run(z_scale=None, label_stacks=None)
    with_scale = run(z_scale=6.15)
    pd.testing.assert_frame_equal(plain, with_scale)
    assert plain["label_id_m1"].tolist() == [1, 2]
