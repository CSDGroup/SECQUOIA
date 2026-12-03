"""Module 5 tests: mask arithmetic on volumes (grow, shrink and labels in 3D)."""

import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from skimage.morphology import disk

from SECQUOIA.core import zstack
from SECQUOIA.core.segmentation.mask_arithmetic import (
    _footprint_3d,
    apply_mask_morphology,
    compute_bitwise_mask,
    relabel_separated,
)
from SECQUOIA.core.segmentation.mask_io import load_masks
from SECQUOIA.gui.dialogs import arithmetic_dialog
from SECQUOIA.gui.dialogs.arithmetic_dialog import (
    MaskArithmeticDialog,
    _write_combined_stack,
)

Z = 6.15


def box(shape, planes, rows, cols, value=1):
    """Return a (1, Z, Y, X) uint16 stack with `value` in the given slices."""
    out = np.zeros((1, *shape), dtype=np.uint16)
    out[0, planes, rows, cols] = value
    return out


def test_footprint_planes_follow_z_scale():
    """N px in Y/X gives round(N / z_scale) planes each side: 3→0, 4→1, 6→1, 10→2."""
    for n, planes in ((3, 0), (4, 1), (6, 1), (10, 2)):
        fp = _footprint_3d(n, Z)
        assert fp.shape == (2 * planes + 1, 2 * n + 1, 2 * n + 1)
        assert np.array_equal(fp[planes], disk(n).astype(bool))


def test_cytoplasm_has_a_hole_where_the_nucleus_is():
    """Cell AND NOT nucleus keeps the cell voxels outside the nucleus, as one object."""
    cell = box((7, 30, 30), slice(1, 6), slice(5, 25), slice(5, 25))
    nucleus = box((7, 30, 30), slice(2, 5), slice(11, 19), slice(11, 19))
    out = compute_bitwise_mask(
        cell, nucleus, "INT", False, True, 0, 0, z_scale=Z
    )
    assert out.shape == cell.shape
    assert np.array_equal(out > 0, (cell > 0) & ~(nucleus > 0))
    assert set(np.unique(out)) == {0, 1}


def test_grow_by_6_px_gives_a_ring_and_one_plane():
    """Cell grown by 6 px AND NOT cell is a 6 px ring in X/Y plus one plane above and below."""
    cell = box((9, 40, 40), slice(3, 6), slice(15, 25), slice(15, 25))
    ring = (
        compute_bitwise_mask(cell, cell, "INT", False, True, 6, 0, z_scale=Z)[
            0
        ]
        > 0
    )
    row = ring[4, 20]  # middle plane, middle row
    assert row[9:15].all() and not row[15:25].any() and row[25:31].all()
    assert not row[8] and not row[31]  # exactly 6 px wide
    assert np.array_equal(ring[2], cell[0, 3] > 0)  # one plane above: the cap
    assert np.array_equal(ring[6], cell[0, 5] > 0)  # one plane below
    assert not ring[1].any() and not ring[7].any()


def test_grow_by_3_px_adds_no_plane():
    """Growing by 3 px (0.98 µm, under half a plane) adds no plane."""
    cell = box((9, 40, 40), slice(3, 6), slice(15, 25), slice(15, 25))
    grown = (
        compute_bitwise_mask(
            cell, None, "NONE", False, False, 3, 0, z_scale=Z
        )[0]
        > 0
    )
    assert not grown[2].any() and not grown[6].any()
    assert grown[4, 20, 12] and not grown[4, 20, 11]


def test_shrink_in_3d_removes_planes_and_pixels():
    """Shrinking by 6 px removes one plane at each end and 6 px at each side."""
    cell = box((9, 40, 40), slice(2, 7), slice(10, 30), slice(10, 30))
    out = (
        compute_bitwise_mask(
            cell, None, "NONE", False, False, -6, 0, z_scale=Z
        )[0]
        > 0
    )
    assert (
        not out[2].any()
        and not out[6].any()
        and out[3:6].any(axis=(1, 2)).all()
    )
    assert out[4, 20, 16] and not out[4, 20, 15]


def test_shrink_keeps_objects_at_the_stack_edge():
    """An object filling the first planes is not eroded from the stack edge."""
    cell = box((5, 30, 30), slice(0, 3), slice(5, 25), slice(5, 25))
    out = (
        compute_bitwise_mask(
            cell, None, "NONE", False, False, -6, 0, z_scale=Z
        )[0]
        > 0
    )
    assert out[0].any() and out[1].any() and not out[2].any()


def test_touching_objects_stay_separate_in_3d():
    """Two objects touching in Z merge without keep-separate and stay apart with it."""
    a = box((6, 20, 20), slice(0, 3), slice(5, 15), slice(5, 15), value=1)
    b = box((6, 20, 20), slice(3, 6), slice(5, 15), slice(5, 15), value=1)
    merged = compute_bitwise_mask(a, b, "UNI", False, False, 0, 0, z_scale=Z)
    split = compute_bitwise_mask(
        a, b, "UNI", False, False, 0, 0, keep_separate=True, z_scale=Z
    )
    assert len(np.unique(merged)) == 2
    assert len(np.unique(split)) == 3
    assert len(np.unique(split[0, 0:3][split[0, 0:3] > 0])) == 1


def test_keep_separate_grow_matches_plain_grow_planes():
    """Keep-separate growth adds the same planes as plain growth and never merges labels (D2)."""
    a = box((9, 40, 40), slice(3, 6), slice(15, 25), slice(8, 16), value=1)
    a[0, 3:6, 15:25, 20:28] = 2  # second object 4 px away in X
    plain = compute_bitwise_mask(
        a, None, "NONE", False, False, 6, 0, z_scale=Z
    )
    sep = compute_bitwise_mask(
        a, None, "NONE", False, False, 6, 0, keep_separate=True, z_scale=Z
    )
    assert np.array_equal(sep > 0, plain > 0)
    assert set(np.unique(sep)) == {0, 1, 2}
    assert len(np.unique(plain)) == 2  # plain growth merges them


@pytest.mark.parametrize("op", ["NONE", "INT", "UNI", "ME"])
@pytest.mark.parametrize("dil", [-2, 0, 3])
@pytest.mark.parametrize("keep", [False, True])
def test_one_plane_volume_matches_2d(op, dil, keep):
    """A (T, 1, Y, X) stack gives the same labels as the same (T, Y, X) stack."""
    rng = np.random.default_rng(0)
    a = (rng.random((2, 30, 30)) > 0.6).astype(np.uint16) * np.arange(
        1, 31, dtype=np.uint16
    )[None, :, None]
    b = (rng.random((2, 30, 30)) > 0.6).astype(np.uint16)
    flat = compute_bitwise_mask(
        a, b, op, False, op == "INT", dil, 1, keep_separate=keep
    )
    vol = compute_bitwise_mask(
        a[:, None],
        b[:, None],
        op,
        False,
        op == "INT",
        dil,
        1,
        keep_separate=keep,
        z_scale=Z,
    )
    assert np.array_equal(vol[:, 0], flat)


def test_3d_grow_and_shrink_emit_no_deprecation_warning():
    """Growing and shrinking 3D masks raise no FutureWarning or DeprecationWarning (D1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apply_mask_morphology(np.ones((1, 3, 9, 9), bool), 2, Z)
        apply_mask_morphology(np.ones((1, 3, 9, 9), bool), -2, Z)


def _saving_window(z_values=None):
    """Return the smallest main window _write_combined_stack needs."""
    window = SimpleNamespace(
        time_min_selected=1, time_max_selected=2, image_format="png"
    )
    if z_values is not None:
        window.z_values = z_values
    return window


def test_saving_writes_one_file_per_plane(tmp_path):
    """A (T, Z, Y, X) result is written one PNG per plane with the tTt z token."""
    main_window = _saving_window([1, 2, 3])
    stack = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    _write_combined_stack(stack, main_window, str(tmp_path), "exp_p0001", 0, 1)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        f"exp_p0001_t{t:05d}_z{z:03d}_w01_m00_mask.png"
        for t in (1, 2)
        for z in (1, 2, 3)
    ]


def test_saving_2d_is_unchanged(tmp_path):
    """A (T, Y, X) result is still written one PNG per time point with z001."""
    main_window = _saving_window()
    stack = np.arange(2 * 4 * 5, dtype=np.uint16).reshape(2, 4, 5)
    _write_combined_stack(stack, main_window, str(tmp_path), "exp_p0001", 0, 1)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "exp_p0001_t00001_z001_w01_m00_mask.png",
        "exp_p0001_t00002_z001_w01_m00_mask.png",
    ]


def test_saved_planes_load_back_as_the_same_stack(tmp_path):
    """Planes written by the dialog load back through load_masks() as the same 4D stack."""
    main_window = _saving_window([1, 2, 3])
    stack = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5)
    pos_dir = tmp_path / "Seg" / "exp_p0001"
    pos_dir.mkdir(parents=True)
    _write_combined_stack(stack, main_window, str(pos_dir), "exp_p0001", 0, 1)
    loaded = load_masks(str(tmp_path / "Seg"), "exp_p0001", "png")
    loaded = loaded[0] if isinstance(loaded, list | tuple) else loaded
    assert np.array_equal(loaded, stack)


def _window_3d(
    window, tmp_path, monkeypatch, with_units, size=20, rows=None, cols=None
):
    """Turn the conftest dialog window into a 3D one (1 time point, 3 planes).

    The labels hold one object in rows/cols (default 5:12) on every plane; the
    track point is the image centre when `size` is not the default.
    """
    rows = rows or slice(5, 12)
    cols = cols or slice(5, 12)
    volume = np.zeros((1, 3, size, size), dtype=np.uint16)
    volume[0, :, rows, cols] = 1
    window.images = {
        "w00": np.zeros((1, 3, size, size), dtype=np.float32),
        "w01": np.zeros((1, 3, size, size), dtype=np.float32),
    }
    if size != 20:
        df = window.df_subset.copy()
        df["XMorphology"] = size // 2
        df["YMorphology"] = size // 2
        window.df_subset = df
    window.labels = [volume.copy(), volume.copy()]
    window.z_values = [1, 2, 3]
    window.time_min_selected = 1
    window.time_max_selected = 1
    window.current_time_index = 0
    window.viewer_1 = SimpleNamespace(
        dims=SimpleNamespace(ndim=4, current_step=(0, 2, 0, 0))
    )
    if with_units:
        monkeypatch.setenv(zstack.Z_STEP_ENV, "2.0")
        monkeypatch.setenv(zstack.PIXEL_SIZE_ENV, "1.0")
    else:
        monkeypatch.delenv(zstack.Z_STEP_ENV, raising=False)
        monkeypatch.delenv(zstack.PIXEL_SIZE_ENV, raising=False)
    return window


def test_3d_run_without_z_step_writes_nothing(
    qtbot, dialog_main_window, tmp_path, monkeypatch, caplog
):
    """With 3D masks and no Z step, Run writes no file and names SECQUOIA_Z_STEP_UM (D3)."""
    window = _window_3d(dialog_main_window, tmp_path, monkeypatch, False)
    paths_before = list(window.segmentation_paths)
    dialog = MaskArithmeticDialog(window)
    qtbot.addWidget(dialog)
    with caplog.at_level(logging.ERROR):
        dialog._on_run()
    assert not list(tmp_path.rglob("*.png"))
    assert not list(tmp_path.rglob("Segmentation_*"))
    assert window.segmentation_paths == paths_before
    assert "SECQUOIA_Z_STEP_UM" in caplog.text


def _drawn_masks(monkeypatch):
    """Record every mask the preview hands to to_pixmap_overlay and return the list."""
    seen = []
    real_overlay = arithmetic_dialog.to_pixmap_overlay

    def capture(img2d, mask2d):
        """Record the mask the preview draws, then render it as usual."""
        seen.append(mask2d)
        return real_overlay(img2d, mask2d)

    monkeypatch.setattr(arithmetic_dialog, "to_pixmap_overlay", capture)
    return seen


def test_preview_shows_the_viewer_plane(
    qtbot, dialog_main_window, tmp_path, monkeypatch
):
    """The 3D preview draws the plane shown in viewer 1: the object is on plane 2 only."""
    window = _window_3d(dialog_main_window, tmp_path, monkeypatch, True)
    window.labels = [np.zeros_like(v) for v in window.labels]
    for volume in window.labels:
        volume[0, 2, 5:12, 5:12] = 1
    seen = _drawn_masks(monkeypatch)
    dialog = MaskArithmeticDialog(window)
    qtbot.addWidget(dialog)
    dialog.update_preview()
    assert dialog.z == 2
    assert not dialog.preview_label.pixmap().isNull()
    assert "Preview unavailable" not in dialog.preview_label.text()
    assert seen[-1].any()

    window.viewer_1.dims.current_step = (0, 0, 0, 0)
    other = MaskArithmeticDialog(window)
    qtbot.addWidget(other)
    other.update_preview()
    assert other.z == 0
    assert not seen[-1].any()


def test_preview_without_units_names_the_variables(
    qtbot, dialog_main_window, tmp_path, monkeypatch
):
    """Without a Z step the 3D preview names the missing variable instead of drawing."""
    window = _window_3d(dialog_main_window, tmp_path, monkeypatch, False)
    dialog = MaskArithmeticDialog(window)
    qtbot.addWidget(dialog)
    dialog.update_preview()
    assert "SECQUOIA_Z_STEP_UM" in dialog.preview_label.text()


def test_preview_without_units_logs_no_z_scale_warning(
    qtbot, dialog_main_window, tmp_path, monkeypatch, caplog
):
    """Opening the dialog and drawing the preview without units logs no "Z step or pixel size unknown" warning."""
    window = _window_3d(dialog_main_window, tmp_path, monkeypatch, False)
    with caplog.at_level(logging.WARNING):
        dialog = MaskArithmeticDialog(window)
        qtbot.addWidget(dialog)
        dialog.update_preview()
    assert "Z step or pixel size unknown" not in caplog.text


def test_preview_margin_matches_the_full_computation(
    qtbot, dialog_main_window, tmp_path, monkeypatch
):
    """An object just outside the preview window, grown by 3, matches the full 3D result inside the window."""
    window = _window_3d(
        dialog_main_window,
        tmp_path,
        monkeypatch,
        True,
        size=300,
        rows=slice(140, 161),
        cols=slice(80, 84),
    )
    seen = _drawn_masks(monkeypatch)
    dialog = MaskArithmeticDialog(window)
    qtbot.addWidget(dialog)
    assert (dialog.left, dialog.top) == (86, 86)
    assert (dialog.right, dialog.bottom) == (214, 214)
    dialog.dil_m1.setValue(3)
    seen.clear()
    dialog.update_preview()
    full = compute_bitwise_mask(
        window.labels[0], None, "NONE", False, False, 3, 0, z_scale=2.0
    )[0, dialog.z, dialog.top : dialog.bottom, dialog.left : dialog.right]
    assert full.any()
    assert np.array_equal(seen[-1], full)


def test_saving_a_plane_count_mismatch_raises(tmp_path):
    """A (1, 4, Y, X) stack with z_values [1, 2, 3] raises ValueError instead of dropping a plane."""
    main_window = _saving_window([1, 2, 3])
    stack = np.ones((1, 4, 4, 5), dtype=np.uint16)
    with pytest.raises(ValueError):
        _write_combined_stack(
            stack, main_window, str(tmp_path), "exp_p0001", 0, 0
        )


def test_footprint_planes_round_half_up():
    """With z_scale 2.0, N=1 gives 1 plane each side and N=5 gives 3 (half up, not banker's rounding)."""
    assert _footprint_3d(1, 2.0).shape[0] == 3
    assert _footprint_3d(5, 2.0).shape[0] == 7


def test_keep_separate_split_uses_the_z_spacing():
    """A voxel 1 plane (6.15 px) from seed A and 3 px from seed B in its plane gets B's label."""
    a = np.zeros((1, 3, 9, 9), dtype=np.uint16)
    b = np.zeros_like(a)
    a[0, 0, 4, 4] = 1
    b[0, 1, 4, 7] = 1
    out = compute_bitwise_mask(
        a, b, "UNI", False, False, 0, 0, keep_separate=True, z_scale=Z
    )
    assert out[0, 1, 4, 7] == 2 and out[0, 0, 4, 4] == 1
    voxel = np.zeros_like(a, dtype=bool)
    voxel[0, 1, 4, 4] = True
    seeds = [a, b]
    assert (
        relabel_separated(voxel | (a > 0) | (b > 0), seeds, Z)[0, 1, 4, 4] == 2
    )
