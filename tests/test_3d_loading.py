"""Tests for loading 3D (Z-stack) images, masks and track points."""

import os
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pytest

from SECQUOIA.core.fluorescence_loading import load_fl_channels
from SECQUOIA.core.memmap_store import cleanup_memmaps
from SECQUOIA.core.segmentation.mask_io import load_masks
from SECQUOIA.core.tracking.clt_io import CLTParser

EXP = "20261014PC90"
H, W = 6, 8
CHANNELS = ("w00", "w01")
_WINDOWS: list[SimpleNamespace] = []


@pytest.fixture(autouse=True)
def release_memmaps():
    """Close the memmaps and locks each test opens, as the app does."""
    _WINDOWS.clear()
    yield
    while _WINDOWS:
        cleanup_memmaps(_WINDOWS.pop(), remove_viewer_image_layers=False)


def _image_value(channel: int, t: int, z: int) -> int:
    """The 16-bit value filling the image of one channel, time and plane."""
    return 1000 * (channel + 1) + 100 * t + z


def _write_images(tmp_path, n_planes, *, dtype=np.uint16):
    """Write 2 time points x n_planes planes x 2 channels; return the folder.

    8-bit images store each value modulo 255.
    """
    position_dir = tmp_path / EXP / f"{EXP}_p0001"
    position_dir.mkdir(parents=True)
    for c in range(len(CHANNELS)):
        for t in (1, 2):
            for z in range(1, n_planes + 1):
                name = f"{EXP}_p0001_t{t:05d}_z{z:03d}_w{c:02d}.png"
                value = _image_value(c, t, z) % np.iinfo(dtype).max
                imageio.imwrite(
                    position_dir / name, np.full((H, W), value, dtype)
                )
    return position_dir


def _fake_main_window(position_dir):
    """A stand-in for the main window holding what load_fl_channels reads."""
    window = SimpleNamespace(
        position_selection=str(position_dir),
        image_format="png",
        current_position_number=1,
        time_min_selected=1,
        time_max_selected=2,
        n_channels=2,
        ids_channels=list(CHANNELS),
        FL_identifiers_1="w00",
        FL_identifiers_2="w01",
    )
    _WINDOWS.append(window)
    return window


def test_3d_images_load_as_t_z_y_x_stacks(tmp_path):
    """Three planes per time point load into one (T, Z, Y, X) 16-bit stack."""
    window = _fake_main_window(_write_images(tmp_path, n_planes=3))
    load_fl_channels(window)
    assert window.z_values == [1, 2, 3]
    for c, channel in enumerate(CHANNELS):
        stack = window.images[channel]
        assert stack.shape == (2, 3, H, W)
        assert stack.dtype == np.uint16
        for t in (1, 2):
            for z in (1, 2, 3):
                assert np.all(stack[t - 1, z - 1] == _image_value(c, t, z))


def test_3d_images_flag_every_plane(tmp_path):
    """Each time point and each plane gets a presence flag."""
    window = _fake_main_window(_write_images(tmp_path, n_planes=3))
    load_fl_channels(window)
    for channel in CHANNELS:
        np.testing.assert_array_equal(
            window.image_present[channel], [True, True]
        )
        assert window.image_present_tz[channel].shape == (2, 3)
        assert window.image_present_tz[channel].all()


def test_missing_plane_loads_as_zeros(tmp_path, monkeypatch):
    """Deleted or undecodable planes load as zeros with flags False, rest intact."""
    import SECQUOIA.core.fluorescence_loading as fluorescence_loading

    real_read = fluorescence_loading.read_with_reload
    monkeypatch.setattr(
        fluorescence_loading,
        "read_with_reload",
        lambda *a, **k: real_read(*a, **{**k, "max_wait_s": 0}),
    )
    position_dir = _write_images(tmp_path, n_planes=3)
    (position_dir / f"{EXP}_p0001_t00002_z002_w01.png").unlink()
    for z in (1, 2, 3):
        bad = position_dir / f"{EXP}_p0001_t00002_z{z:03d}_w00.png"
        bad.write_bytes(b"not an image file")
    window = _fake_main_window(position_dir)
    load_fl_channels(window)
    stack = window.images["w01"]
    assert np.all(stack[1, 1] == 0)
    assert not window.image_present_tz["w01"][1, 1]
    assert window.image_present_tz["w01"].sum() == 5
    np.testing.assert_array_equal(window.image_present["w01"], [True, True])
    assert np.all(stack[1, 2] == _image_value(1, 2, 3))
    assert np.all(window.images["w00"][1] == 0)
    assert not window.image_present_tz["w00"][1, :].any()
    assert window.fl_failed_frames == 3
    np.testing.assert_array_equal(window.image_present["w00"], [True, False])


def test_2d_images_load_as_before(tmp_path):
    """One plane loads into (T, Y, X) stacks with the old flags and names."""
    window = _fake_main_window(_write_images(tmp_path, n_planes=1))
    load_fl_channels(window)
    assert window.z_values == [1]
    assert window.image_present_tz == {}
    for c, channel in enumerate(CHANNELS):
        stack = window.images[channel]
        assert stack.shape == (2, H, W)
        assert stack.dtype == np.uint16
        assert np.all(stack[1] == _image_value(c, 2, 1))
        np.testing.assert_array_equal(
            window.image_present[channel], [True, True]
        )
    names = sorted(os.path.basename(p) for p in window._memmap_files)
    assert names == [
        "p0001_ch1_t00001-00002.dat",
        "p0001_ch2_t00001-00002.dat",
    ]


def test_8bit_3d_images_keep_their_bit_depth(tmp_path):
    """8-bit images of a 3D experiment load into an 8-bit stack."""
    position_dir = _write_images(tmp_path, n_planes=3, dtype=np.uint8)
    window = _fake_main_window(position_dir)
    load_fl_channels(window)
    stack = window.images["w01"]
    assert stack.shape == (2, 3, H, W)
    assert stack.dtype == np.uint8
    assert np.all(stack[1, 2] == _image_value(1, 2, 3) % 255)


A = (slice(1, 3), slice(1, 3))  # pixels of object A
B = (slice(3, 5), slice(5, 7))  # pixels of object B


def _write_masks(tmp_path, n_planes):
    """Write the nuclei masks described in the plan; return the folder."""
    seg_root = tmp_path / EXP / "Analysis" / "Segmentation_nuclei"
    folder = seg_root / f"{EXP}_p0001"
    folder.mkdir(parents=True)
    planes = {}  # (t, z) -> 2D mask
    for t in (1, 2):
        for z in range(1, n_planes + 1):
            planes[(t, z)] = np.zeros((H, W), np.uint16)
    if n_planes == 1:
        planes[(1, 1)][A], planes[(1, 1)][B] = 5, 2
        planes[(2, 1)] = planes[(2, 1)].astype(np.uint8)
        planes[(2, 1)][A] = 255
    else:
        planes[(1, 1)][A] = 5
        planes[(1, 2)][A], planes[(1, 2)][B] = 5, 2
        planes[(1, 3)][A] = 9
        for z in (1, 2, 3):
            planes[(2, z)] = planes[(2, z)].astype(np.uint8)
        planes[(2, 1)][A] = planes[(2, 2)][A] = 255
        planes[(2, 3)][B] = 255
    for (t, z), mask in planes.items():
        name = f"{EXP}_p0001_t{t:05d}_z{z:03d}_w00_m00_mask.png"
        imageio.imwrite(folder / name, mask)
    return seg_root


def _load(seg_root, **kwargs):
    """load_masks over time points 1-2 of the test position."""
    return load_masks(
        str(seg_root),
        f"{EXP}_p0001",
        "png",
        t_file_min=1,
        t_file_max=2,
        **kwargs,
    )


def test_3d_masks_load_as_t_z_y_x(tmp_path):
    """Three mask planes per time point load into a (T, Z, Y, X) stack."""
    stack = _load(_write_masks(tmp_path, n_planes=3))
    assert stack.shape == (2, 3, H, W)
    assert stack.dtype == np.uint16


def test_3d_mask_labels_are_kept_across_planes(tmp_path):
    """Labels stay as stored, also on planes holding a single object."""
    stack = _load(_write_masks(tmp_path, n_planes=3))
    assert np.all(stack[0, 0][A] == 5)
    assert np.all(stack[0, 1][A] == 5)
    assert np.all(stack[0, 1][B] == 2)
    assert np.all(stack[0, 2][A] == 9)
    assert set(np.unique(stack[0])) == {0, 2, 5, 9}


def test_binary_time_point_is_numbered_in_3d(tmp_path):
    """A 0/255 time point is numbered in 3D: one label per object."""
    stack = _load(_write_masks(tmp_path, n_planes=3))
    label_a = int(stack[1, 0][A][0, 0])
    assert label_a > 0
    assert np.all(stack[1, 0][A] == label_a)
    assert np.all(stack[1, 1][A] == label_a)
    label_b = int(stack[1, 2][B][0, 0])
    assert label_b not in (0, label_a)
    assert set(np.unique(stack[1])) == {0, label_a, label_b}


def test_load_masks_follows_requested_planes(tmp_path):
    """z_values picks the planes to load; a plane not on disk is zeros."""
    seg_root = _write_masks(tmp_path, n_planes=3)
    stack = _load(seg_root, z_values=[1, 3, 4])
    assert stack.shape == (2, 3, H, W)
    assert np.all(stack[0, 0][A] == 5)
    assert np.all(stack[0, 1][A] == 9)
    assert not stack[:, 2].any()


def test_2d_masks_load_as_before(tmp_path):
    """One plane loads as (T, Y, X); a binary frame is numbered as before."""
    stack = _load(_write_masks(tmp_path, n_planes=1))
    assert stack.shape == (2, H, W)
    assert stack.dtype == np.uint16
    assert set(np.unique(stack[0])) == {0, 2, 5}
    assert np.all(stack[1][A] == 1)
    assert set(np.unique(stack[1])) == {0, 1}


def test_always_4d_keeps_the_plane_axis(tmp_path):
    """always_4d returns (T, 1, Y, X) for single-plane masks."""
    stack = _load(_write_masks(tmp_path, n_planes=1), always_4d=True)
    assert stack.shape == (2, 1, H, W)
    assert set(np.unique(stack[0, 0])) == {0, 2, 5}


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
      <WLInfo Name="00" Comment="BF" ImageType="png" width="8" height="6"/>
    </WavelengthInformation>
    <WavelengthInformation>
      <WLInfo Name="01" Comment="GFP" ImageType="png" width="8" height="6"/>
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


def _write_tatexp(tmp_path):
    """Write a TATexp.xml in the real structure; return its path."""
    path = tmp_path / EXP / f"{EXP}_TATexp.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TATEXP, encoding="utf-8")
    return path


def _write_clt(tmp_path, rows_by_cell):
    """Write one .clt file; rows are (t, z_text) at pixel (4, 3)."""
    root = tmp_path / EXP / "Analysis" / "Tracking_tTt"
    folder = root / EXP / f"{EXP}_p0001"
    folder.mkdir(parents=True)
    body = "".join(
        f'\t% Cell id={cell} cellFate=""\n'
        + "".join(f"\t\t{t};1;{z};0;2.000;1.500\n" for t, z in rows)
        for cell, rows in rows_by_cell.items()
    )
    clt = folder / f"{EXP}_p0001-001PC.clt"
    clt.write_text(CLT_HEADER + body + "\n", encoding="utf-8")
    return root


def _load_tracks(tmp_path, rows_by_cell):
    """Parse the .clt rows with a TATexp-aware parser; return the table."""
    parser = CLTParser(str(_write_tatexp(tmp_path)))
    root = _write_clt(tmp_path, rows_by_cell)
    return parser, parser.load_folder(str(root), "", False)


def test_3d_track_points_get_zindex(tmp_path):
    """Each 3D track point keeps the plane written in the file."""
    _, df = _load_tracks(tmp_path, {1: [(1, 2), (2, 3)], 2: [(1, 1)]})
    assert "ZIndex" in df.columns
    got = sorted(zip(df["TrackNumber"], df["t"], df["ZIndex"], strict=True))
    assert got == [(1, 0, 2.0), (1, 1, 3.0), (2, 0, 1.0)]
    assert df["XMorphology"].tolist() == [4, 4, 4]


def test_zindex_is_written_back(tmp_path):
    """Writing the table and reading it again gives the same ZIndex."""
    parser, df = _load_tracks(tmp_path, {1: [(1, 2), (2, 3)]})
    out = tmp_path / "written"
    out.mkdir()
    (out / f"{EXP}_p0001-001PC.clt").write_text(
        parser._new_clt_text(df, "tester"), encoding="utf-8"
    )
    again = parser.load_folder(str(out), "", False)
    assert sorted(again["ZIndex"]) == [2.0, 3.0]


def test_2d_tracks_keep_their_columns(tmp_path):
    """Tracks all on plane 1 get exactly the columns they had before."""
    _, df = _load_tracks(tmp_path, {1: [(1, 1), (2, 1)]})
    assert list(df.columns) == list(CLTParser._ROW_COLS)


def test_tracks_without_zindex_write_plane_1(tmp_path):
    """A table without ZIndex is written with plane 1, as before."""
    parser, df = _load_tracks(tmp_path, {1: [(1, 1), (2, 1)]})
    block = parser._build_trackingdata_block_from_df(df)
    rows = [line for line in block.splitlines() if line.count(";") == 5]
    assert len(rows) == 2
    assert all(line.split(";")[2] == "1" for line in rows)


def test_unreadable_zindex_becomes_nan(tmp_path):
    """A ZIndex that is not a number loads as NaN without losing the point."""
    _, df = _load_tracks(tmp_path, {1: [(1, "x"), (2, 3)]})
    assert len(df) == 2
    by_t = dict(zip(df["t"], df["ZIndex"], strict=True))
    assert np.isnan(by_t[0]) and by_t[1] == 3.0


def test_zindex_kept_when_all_points_share_another_plane(tmp_path):
    """Points all on plane 3 still get a ZIndex column."""
    _, df = _load_tracks(tmp_path, {1: [(1, 3), (2, 3)]})
    assert df["ZIndex"].tolist() == [3.0, 3.0]
