"""Tests for the shared 3D helpers of SECQUOIA.core.zstack."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import set_3d_units

from SECQUOIA.core import zstack


def test_plane_index_scalar_and_array():
    """Plane numbers map to 0-based indices, as an int for one number and as an
    array for several.
    """
    z_values = [3, 4, 5]
    assert zstack.plane_index(3, z_values) == 0
    assert zstack.plane_index(5, z_values) == 2
    assert isinstance(zstack.plane_index(4, z_values), int)
    out = zstack.plane_index(np.array([5, 3, 4]), z_values)
    np.testing.assert_array_equal(out, [2.0, 0.0, 1.0])


def test_plane_index_unknown_plane():
    """A plane that is not loaded, NaN or an empty plane list gives None, or
    NaN in an array.
    """
    z_values = [1, 2, 3]
    assert zstack.plane_index(7, z_values) is None
    assert zstack.plane_index(float("nan"), z_values) is None
    assert zstack.plane_index(2, []) is None
    out = zstack.plane_index([1, 9, np.nan], z_values)
    assert out[0] == 0
    assert np.isnan(out[1]) and np.isnan(out[2])


def test_plane_number_round_trip():
    """plane_number() turns indices, including plane_index() array results,
    back into plane numbers and rejects bad indices.
    """
    z_values = [3, 4, 5]
    for number in z_values:
        index = zstack.plane_index(number, z_values)
        assert zstack.plane_number(index, z_values) == number
    assert zstack.plane_number(3, z_values) is None
    assert zstack.plane_number(-1, z_values) is None
    idx = zstack.plane_index(np.array([5, 3]), [3, 4, 5])
    assert [zstack.plane_number(i, [3, 4, 5]) for i in idx] == [5, 3]
    assert zstack.plane_number(np.nan, [3, 4, 5]) is None


def test_filename_z_number():
    """The plane number is read from the _z007 token of a file name or path."""
    name = "240323MA35_p0001_t00001_z007_w00.png"
    assert zstack.filename_z_number(name) == 7
    assert zstack.filename_z_number(f"/data/{name}") == 7


def test_filename_without_z_is_none():
    """A file name without a _z token (2D data) gives None."""
    assert zstack.filename_z_number("240323MA35_p0001_t00001_w00.png") is None


def test_z_scale_from_tatexp():
    """z_scale is Z step / pixel size, both read from the loaded TATexp.xml."""
    window = SimpleNamespace()
    set_3d_units(window)
    assert zstack.z_scale(window) == pytest.approx(6.1538, abs=1e-4)


def test_the_units_come_from_tatexp():
    """The Z step and the pixel size come from the loaded TATexp.xml, and are None without one."""
    assert zstack.z_step_um(SimpleNamespace()) is None
    assert zstack.pixel_size_um(SimpleNamespace()) is None
    window = SimpleNamespace()
    set_3d_units(window, z_step=2.0, pixel=0.5)
    assert zstack.z_step_um(window) == 2.0
    assert zstack.pixel_size_um(window) == 0.5
    assert zstack.z_scale(window) == pytest.approx(4.0)


def test_z_scale_unknown_returns_one_and_warns(caplog):
    """An unknown Z step gives a z_scale of 1.0 and exactly one warning naming MicrometerPerZStep."""
    window = SimpleNamespace()
    set_3d_units(window, z_step=None)
    with caplog.at_level(logging.WARNING, logger=zstack.__name__):
        assert zstack.z_scale(window) == 1.0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "MicrometerPerZStep" in warnings[0].getMessage()


def test_z_scale_ignores_invalid_values(caplog):
    """Zero, negative and infinite units count as unknown, so z_scale falls
    back to 1.0 with one warning.
    """
    window = SimpleNamespace(
        clt_parser=SimpleNamespace(
            tat=SimpleNamespace(um_per_z_step=-2.0, um_per_px=0)
        )
    )
    assert zstack.z_step_um(window) is None
    assert zstack.pixel_size_um(window) is None
    with caplog.at_level(logging.WARNING, logger=zstack.__name__):
        assert zstack.z_scale(window) == 1.0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    set_3d_units(window, z_step=float("inf"))
    assert zstack.z_step_um(window) is None


def test_voxel_volume():
    """The voxel volume is Z step x pixel size squared, in um3."""
    window = SimpleNamespace()
    set_3d_units(window)
    assert zstack.voxel_volume_um3(window) == pytest.approx(0.21125)


def test_voxel_volume_unknown():
    """The voxel volume is None when the units are unknown."""
    assert zstack.voxel_volume_um3(SimpleNamespace()) is None


def test_is_3d():
    """Data is 3D only with more than one plane, from z_values when set, else
    from the image stack shapes.
    """
    assert zstack.is_3d(SimpleNamespace(z_values=[1, 2]))
    assert not zstack.is_3d(SimpleNamespace(z_values=[1]))
    assert zstack.is_3d(
        SimpleNamespace(images={"w00": np.zeros((2, 3, 4, 4))})
    )
    assert not zstack.is_3d(
        SimpleNamespace(images={"w00": np.zeros((2, 1, 4, 4))})
    )
    assert not zstack.is_3d(
        SimpleNamespace(images={"w00": np.zeros((2, 4, 4))})
    )
    assert not zstack.is_3d(
        SimpleNamespace(z_values=[1], images={"w00": np.zeros((2, 3, 4, 4))})
    )
    assert not zstack.is_3d(SimpleNamespace(images=None))
    assert not zstack.is_3d(SimpleNamespace())


def test_measurement_geometry():
    """2D data gets no geometry, while 3D data gets z_scale and the voxel
    volume.
    """
    window_2d = SimpleNamespace(z_values=[1])
    set_3d_units(window_2d)
    assert zstack.measurement_geometry(window_2d) == {}
    window_3d = SimpleNamespace(z_values=[1, 2])
    set_3d_units(window_3d)
    geometry = zstack.measurement_geometry(window_3d)
    assert set(geometry) == {"z_scale", "voxel_um3"}
    assert geometry["z_scale"] == pytest.approx(6.1538, abs=1e-4)
    assert geometry["voxel_um3"] == pytest.approx(0.21125)


def _volume(n_planes, planes, label):
    """A (Z, 6, 6) label volume holding `label` on the given planes."""
    volume = np.zeros((n_planes, 6, 6), dtype=np.uint16)
    for z in planes:
        volume[z, 2:4, 2:4] = label
    return volume


def test_object_z_range_with_gap():
    """An object on planes 2, 3 and 5 spans planes 2 to 5 with plane 4 reported
    as a gap.
    """
    nucleus = _volume(12, [2, 3, 5], label=7)
    z_range = zstack.object_z_range([(nucleus, 7)])
    assert z_range == zstack.ZRange(first=2, last=5, gaps=(4,))


def test_object_z_range_ignores_other_labels():
    """Other labels in the same volume do not change the object's planes."""
    volume = _volume(6, [1, 2], label=7)
    volume[4, 0, 0] = 9  # another object on plane 4
    z_range = zstack.object_z_range([(volume, 7)])
    assert (z_range.first, z_range.last, z_range.gaps) == (1, 2, ())


def test_object_z_range_union_of_objects():
    """The planes of a nucleus and its taller cell form one range."""
    nucleus = _volume(20, [8, 9], label=7)
    cell = _volume(20, [7, 8, 9, 10, 17], label=3)
    z_range = zstack.object_z_range([(nucleus, 7), (cell, 3)])
    assert (z_range.first, z_range.last) == (7, 17)
    assert z_range.gaps == (11, 12, 13, 14, 15, 16)


def test_object_z_range_without_object():
    """An object on no plane, or a missing volume, gives an empty range."""
    empty = _volume(5, [], label=7)
    z_range = zstack.object_z_range([(empty, 7), (None, 3)])
    assert z_range == zstack.ZRange(None, None, ())


def test_object_z_range_skips_unusable_pairs():
    """Label 0, a NaN label or a 2D volume are skipped, while a list volume
    still works.
    """
    vol = _volume(5, [1, 2], label=7)
    empty = zstack.ZRange(None, None, ())
    assert zstack.object_z_range([(vol, 0)]) == empty
    assert zstack.object_z_range([(vol, np.nan)]) == empty
    assert zstack.object_z_range([(np.zeros((6, 6)), 7)]) == empty
    assert zstack.object_z_range([(vol.tolist(), 7)]) == zstack.ZRange(
        1, 2, ()
    )


def test_three_d_columns():
    """The 3D-only column prefixes are exactly the five the spec names."""
    assert set(zstack.THREE_D_PREFIXES) == {
        "VolumeMorphology",
        "SphericityMorphology",
        "ZExtentMorphology",
        "TouchesZEdge",
        "ZMorphology",
    }


@pytest.mark.gui
def test_current_z_on_offscreen_viewer():
    """current_z returns the shown plane of a (T, Z, Y, X) viewer and None for
    a 2D viewer.
    """
    napari = pytest.importorskip("napari")
    viewer = napari.Viewer(show=False)
    try:
        viewer.add_image(np.zeros((2, 5, 8, 8), dtype=np.uint8))
        viewer.dims.set_current_step(1, 3)
        assert zstack.current_z(viewer) == 3
        viewer.layers.clear()
        viewer.add_image(np.zeros((2, 8, 8), dtype=np.uint8))
        assert zstack.current_z(viewer) is None
    finally:
        viewer.close()


def test_missing_3d_units_names_the_tatexp_elements():
    """[] for 2D; for 3D, the missing TATexp.xml elements, Z step first; [] once both are known."""
    assert zstack.missing_3d_units(SimpleNamespace(z_values=[1])) == []
    window = SimpleNamespace(z_values=[1, 2, 3])
    assert zstack.missing_3d_units(window) == [
        "MicrometerPerZStep in TATexp.xml (Z step in µm)",
        "MicrometerPerPixel in TATexp.xml (pixel size in µm)",
    ]
    set_3d_units(window)
    assert zstack.missing_3d_units(window) == []
