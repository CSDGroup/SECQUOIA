"""Tests that 3D masks load on the image plane list (loading correction)."""

import logging
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import pytest

from SECQUOIA.core import fluorescence_loading
from SECQUOIA.core.fluorescence_loading import load_fl_channels
from SECQUOIA.core.memmap_store import cleanup_memmaps
from SECQUOIA.core.quantification.image_layers import _collect_label_stacks
from SECQUOIA.core.quantification.measure import measure_objects
from SECQUOIA.core.quantification.naming import FeatureNaming
from SECQUOIA.core.quantification.progress import ProgressReporter
from SECQUOIA.core.segmentation.mask_io import load_masks
from SECQUOIA.core.zstack import PIXEL_SIZE_ENV, Z_STEP_ENV
from SECQUOIA.gui import loading_pipeline
from SECQUOIA.gui.dialogs import arithmetic_dialog
from SECQUOIA.gui.dialogs.arithmetic_dialog import (
    BitwiseOpConfig,
    _resolve_position_masks,
)

EXP = "20261204MP01"
H, W = 8, 8
CHANNELS = ("w00", "w01")
_WINDOWS: list[SimpleNamespace] = []


@pytest.fixture(autouse=True)
def release_memmaps():
    """Close the memmaps and locks each test opens, as the app does."""
    _WINDOWS.clear()
    yield
    while _WINDOWS:
        cleanup_memmaps(_WINDOWS.pop(), remove_viewer_image_layers=False)


def _write_images(tmp_path, times, planes_by_channel):
    """Write one 8 x 8 image per channel, time point and plane; return the folder.

    ``planes_by_channel`` maps a channel token (``w00``) to its plane numbers.
    """
    position_dir = tmp_path / EXP / f"{EXP}_p0001"
    position_dir.mkdir(parents=True)
    for channel, planes in planes_by_channel.items():
        for t in times:
            for z in planes:
                name = f"{EXP}_p0001_t{t:05d}_z{z:03d}_{channel}.png"
                image = np.full((H, W), 100 + t, np.uint16)
                imageio.imwrite(position_dir / name, image)
    return position_dir


def _write_masks(tmp_path, times, planes, position=1):
    """Write one mask per time point and plane, filled with 10 * t + z.

    Returns the segmentation folder (``Analysis/Segmentation_nuclei``).
    """
    seg_root = tmp_path / EXP / "Analysis" / "Segmentation_nuclei"
    folder = seg_root / f"{EXP}_p{position:04d}"
    folder.mkdir(parents=True)
    for t in times:
        for z in planes:
            name = f"{EXP}_p{position:04d}_t{t:05d}_z{z:03d}_w00_m00_mask.png"
            imageio.imwrite(
                folder / name, np.full((H, W), 10 * t + z, np.uint16)
            )
    return seg_root


def _window(position_dir, t_max):
    """A stand-in for the main window holding what the loaders read."""
    window = SimpleNamespace(
        position_selection=str(position_dir),
        image_format="png",
        current_position_number=1,
        time_min_selected=1,
        time_max_selected=t_max,
        n_channels=2,
        ids_channels=list(CHANNELS),
        FL_identifiers_1="w00",
        FL_identifiers_2="w01",
    )
    _WINDOWS.append(window)
    return window


def test_image_plane_numbers_lists_the_planes_of_all_channels(tmp_path):
    """The plane list joins the planes found in the image files of every channel."""
    position_dir = _write_images(
        tmp_path, (1,), {"w00": (1, 2, 3), "w01": (2, 3, 4)}
    )
    window = _window(position_dir, t_max=1)
    assert fluorescence_loading.image_plane_numbers(window, 1, 1) == [
        1,
        2,
        3,
        4,
    ]


def test_masks_follow_the_image_planes_and_time_points(tmp_path, caplog):
    """Masks get the image shape: planes and time points without image are dropped
    with a warning, and image planes without mask files stay empty."""
    times = range(1, 6)
    planes = range(1, 5)
    position_dir = _write_images(
        tmp_path, times, dict.fromkeys(CHANNELS, planes)
    )
    seg_root = _write_masks(tmp_path, range(4, 9), range(2, 7))
    window = _window(position_dir, t_max=5)
    with caplog.at_level(logging.WARNING):
        stack = loading_pipeline._load_masks_on_image_planes(
            window, str(seg_root), 1, 5
        )
    load_fl_channels(window)
    assert stack.shape == (5, 4, H, W)
    assert stack.shape == window.images["w00"].shape
    assert not stack[:, 0].any()
    assert [stack[3, z].max() for z in (1, 2, 3)] == [42, 43, 44]
    assert not stack[:3].any()
    assert any(
        record.levelno == logging.WARNING and "[5, 6]" in record.getMessage()
        for record in caplog.records
    )


def _load_missing_plane_experiment(tmp_path):
    """Images t1-t2 on planes 1-3, masks on planes 2-3 only; load both.

    Returns the window, with its images loaded, and the mask stack.
    """
    position_dir = _write_images(
        tmp_path, (1, 2), dict.fromkeys(CHANNELS, (1, 2, 3))
    )
    seg_root = _write_masks(tmp_path, (1, 2), (2, 3))
    window = _window(position_dir, t_max=2)
    load_fl_channels(window)
    stack = loading_pipeline._load_masks_on_image_planes(
        window, str(seg_root), 1, 2
    )
    return window, stack


def test_a_plane_without_any_mask_file_is_empty_and_aligned(tmp_path):
    """A plane with no mask file at any time point is an empty plane in its place."""
    window, stack = _load_missing_plane_experiment(tmp_path)
    assert stack.shape == window.images["w00"].shape == (2, 3, H, W)
    assert not stack[:, 0].any()
    assert stack[0, 1].max() == 12


def test_intensities_are_measured_when_a_mask_plane_is_missing(
    tmp_path, monkeypatch
):
    """Intensities are measured when a plane has no mask file at all."""
    monkeypatch.setenv(Z_STEP_ENV, "2")
    monkeypatch.setenv(PIXEL_SIZE_ENV, "0.325")
    window, stack = _load_missing_plane_experiment(tmp_path)
    window.labels = [stack]
    window.basic = SimpleNamespace(flag=False)
    rows = measure_objects(
        window,
        _collect_label_stacks(window.labels),
        FeatureNaming.for_config(window.ids_channels, basic=False),
        position=1,
        min_area_pixels=0,
        progress=ProgressReporter(None, 0),
    )
    assert rows
    assert all(
        np.isfinite(row.get("MeanNoBgCorrectedCh00M1", np.nan)) for row in rows
    )


def _record_load_masks(monkeypatch, module):
    """Wrap ``module.load_masks`` so each call's keyword arguments are kept."""
    calls: list[dict] = []
    real_load_masks = module.load_masks

    def recording_load_masks(*args, **kwargs):
        calls.append(kwargs)
        return real_load_masks(*args, **kwargs)

    monkeypatch.setattr(module, "load_masks", recording_load_masks)
    return calls


def test_2d_masks_load_exactly_as_before(tmp_path, monkeypatch):
    """In 2D the masks load without a plane list and give the same stack as before."""
    position_dir = _write_images(
        tmp_path, (1, 2), dict.fromkeys(CHANNELS, (1,))
    )
    seg_root = _write_masks(tmp_path, (1, 2), (1,))
    window = _window(position_dir, t_max=2)
    calls = _record_load_masks(monkeypatch, loading_pipeline)
    stack = loading_pipeline._load_masks_on_image_planes(
        window, str(seg_root), 1, 2
    )
    assert len(calls) == 1
    assert "z_values" not in calls[0]
    before = load_masks(
        str(seg_root), f"{EXP}_p0001", "png", t_file_min=1, t_file_max=2
    )
    assert stack.dtype == before.dtype
    assert stack.shape == before.shape == (2, H, W)
    assert np.array_equal(stack, before)


_ONLY_MASK_1 = BitwiseOpConfig(
    m1_idx_1based=1,
    m2_idx_1based=None,
    op_token="NONE",
    not_a=False,
    not_b=False,
    dil1v=0,
    dil2v=0,
)


def _resolve_position_2(window, seg_root):
    """Read the first mask of position 2 from disk, as the dialog does."""
    return _resolve_position_masks(
        window,
        2,
        1,
        f"{EXP}_p0002",
        [str(seg_root)],
        _ONLY_MASK_1,
        1,
        1,
    )


def test_arithmetic_loads_other_positions_on_the_plane_list(tmp_path):
    """Another position's masks load on the plane list, with an empty plane
    where that position has no mask file."""
    seg_root = _write_masks(tmp_path, (1,), (2, 3), position=2)
    window = SimpleNamespace(image_format="png", z_values=[1, 2, 3])
    mask_a, mask_b = _resolve_position_2(window, seg_root)
    assert mask_b is None
    assert mask_a.shape == (1, 3, H, W)
    assert not mask_a[:, 0].any()
    assert np.all(mask_a[0, 1] == 12)


def test_arithmetic_writes_other_positions_to_the_plane_files(tmp_path):
    """The stack loaded for another position is written one file per plane number, with the _zNNN token of that plane."""
    seg_root = _write_masks(tmp_path, (1,), (2, 3), position=2)
    z_values = [1, 2, 3]
    window = SimpleNamespace(
        image_format="png",
        z_values=z_values,
        time_min_selected=1,
        time_max_selected=1,
    )
    mask_a, _ = _resolve_position_2(window, seg_root)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    arithmetic_dialog._write_combined_stack(
        mask_a, window, str(out_dir), f"{EXP}_p0002", 0, 0
    )
    written = {p.name: p for p in out_dir.iterdir()}
    assert sorted(written) == [
        f"{EXP}_p0002_t00001_z{z:03d}_w01_m00_mask.png" for z in z_values
    ]
    first, second, _ = (written[n] for n in sorted(written))
    assert not imageio.imread(first).any()
    assert np.array_equal(imageio.imread(second), mask_a[0, 1])


def test_2d_arithmetic_loads_other_positions_as_before(tmp_path, monkeypatch):
    """In 2D another position's masks load without a plane list, as before."""
    seg_root = _write_masks(tmp_path, (1,), (1,), position=2)
    window = SimpleNamespace(image_format="png", z_values=[1])
    calls = _record_load_masks(monkeypatch, arithmetic_dialog)
    mask_a, _ = _resolve_position_2(window, seg_root)
    assert len(calls) == 1
    assert "z_values" not in calls[0]
    assert mask_a.shape == (1, H, W)
