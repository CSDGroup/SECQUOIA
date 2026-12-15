"""Shared helpers for 3D (Z-stack) data.

3D update: this module holds the rules every 3D-aware module shares, so
they live in one place:

- is_3d(): whether the loaded experiment has several Z planes.
- plane_index(), plane_number(), filename_z_number(): convert plane numbers
  (numbered from 1 in file names and in the ZIndex of .clt files) to 0-based
  array indices and back, and read a plane number from a file name.
- z_step_um(), pixel_size_um(), z_scale(): the units. The pixel size and
  the Z step both come from TATexp.xml; z_scale is the number of pixels one
  Z plane is worth (Z step / pixel size).
- missing_3d_units(): what is still missing in TATexp.xml before 3D data
  can be measured or combined ([] for 2D data).
- voxel_volume_um3(), measurement_geometry(): the geometry that
  measure_frame() needs to measure in 3D ({} for 2D data).
- current_z(): the Z plane a napari viewer is showing.
- object_z_range(), ZRange: the first and last plane holding an object and
  the planes in between that miss it (used by the Cell Inspector).
- THREE_D_PREFIXES: the measurement columns that exist only for 3D data.

3D update (Module 13): the Z step is read from the loaded TATexp.xml
(``MicrometerPerZStep``), through z_step_from_file(); the window of the
loading writes a typed value into that file, so nothing is kept on the main
window any more.

3D update (unit variables removed): the Z step and the pixel size come only
from TATexp.xml; the two environment variables that used to give them are no
longer read.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

import numpy as np

LOG = logging.getLogger(__name__)

DEFAULT_Z_SCALE = 1.0

_Z_TOKEN_RE = re.compile(r"_z(\d{3})")


def _positive_float(value) -> float | None:
    """``value`` as a float if it is a positive number, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def is_3d(main_window) -> bool:
    """True when the loaded experiment has several Z planes."""
    z_values = getattr(main_window, "z_values", None)
    if z_values is not None:
        return len(z_values) > 1
    images = getattr(main_window, "images", None) or {}
    return any(
        getattr(stack, "ndim", 0) == 4 and stack.shape[1] > 1
        for stack in images.values()
    )


def plane_index(plane_number, z_values) -> int | np.ndarray | None:
    """Convert plane number(s) to 0-based index(es) in ``z_values``.

    One number gives an int, or None when the plane is not in ``z_values``.
    An array gives a float array with NaN for unknown planes, so it can be
    stored in a pandas column. ``z_values`` must be sorted.
    """
    values = np.asarray(z_values, dtype=float)
    numbers = np.asarray(plane_number, dtype=float)
    index = np.searchsorted(values, numbers)
    found = np.zeros(numbers.shape, dtype=bool)
    if values.size:
        found = values[np.minimum(index, values.size - 1)] == numbers
    out = np.where(found, index, np.nan)
    if out.ndim == 0:
        return int(out) if found else None
    return out


def plane_number(index, z_values) -> int | None:
    """Plane number of the 0-based ``index``, None when out of range.

    Accepts what plane_index() returns, so None, NaN and floats are fine.
    """
    try:
        if index is None or not np.isfinite(index):
            return None
    except TypeError:
        return None
    index = int(index)
    if 0 <= index < len(z_values):
        return int(z_values[index])
    return None


def filename_z_number(path) -> int | None:
    """Plane number of a ``_z007_`` file name, None without that token."""
    match = _Z_TOKEN_RE.search(os.path.basename(str(path)))
    return int(match.group(1)) if match else None


def z_step_from_file(main_window) -> float | None:
    """Z step in um from the loaded TATexp.xml, or None when it has none."""
    tat = getattr(getattr(main_window, "clt_parser", None), "tat", None)
    return _positive_float(getattr(tat, "um_per_z_step", None))


def z_step_um(main_window) -> float | None:
    """Z step in µm from the loaded TATexp.xml, or None when it has none."""
    return z_step_from_file(main_window)


def pixel_size_um(main_window) -> float | None:
    """XY pixel size in µm from the loaded TATexp.xml, or None."""
    tat = getattr(getattr(main_window, "clt_parser", None), "tat", None)
    return _positive_float(getattr(tat, "um_per_px", None))


def z_scale(main_window) -> float:
    """Pixels per Z plane (Z step / pixel size) for 3D distances.

    Logs a warning and returns 1 when either value is unknown.
    """
    step, pixel = z_step_um(main_window), pixel_size_um(main_window)
    if step is not None and pixel is not None:
        return step / pixel
    LOG.warning(
        "[3D] Z step or pixel size unknown: one Z plane counts as %s pixel "
        "in 3D distances. Both come from TATexp.xml (MicrometerPerZStep, "
        "MicrometerPerPixel).",
        DEFAULT_Z_SCALE,
    )
    return DEFAULT_Z_SCALE


def missing_3d_units(main_window) -> list[str]:
    """What must be set before 3D data can be measured ([] for 2D)."""
    if not is_3d(main_window):
        return []
    missing = []
    if z_step_um(main_window) is None:
        missing.append("MicrometerPerZStep in TATexp.xml (Z step in µm)")
    if pixel_size_um(main_window) is None:
        missing.append("MicrometerPerPixel in TATexp.xml (pixel size in µm)")
    return missing


def voxel_volume_um3(main_window) -> float | None:
    """Volume of one voxel in um3 (Z step x pixel size^2), None if unknown."""
    step, pixel = z_step_um(main_window), pixel_size_um(main_window)
    if step is None or pixel is None:
        return None
    return step * pixel**2


def measurement_geometry(main_window) -> dict:
    """Keyword arguments of measure_frame() for 3D data ({} for 2D data).

    In 3D, ``voxel_um3`` is None when the Z step or the pixel size is
    unknown: callers must handle None.
    """
    if not is_3d(main_window):
        return {}
    return {
        "z_scale": z_scale(main_window),
        "voxel_um3": voxel_volume_um3(main_window),
    }


# Prefixes of the measurement columns that exist only for 3D data (one column
# per mask is written, e.g. VolumeMorphologyM1):
# - ZMorphology: Z centroid of the object.
# - VolumeMorphology: volume in um3.
# - SphericityMorphology: sphericity of the object.
# - ZExtentMorphology: Z extent of the object, in planes.
# - TouchesZEdge: 1 when the object touches the first or last plane.
THREE_D_PREFIXES: tuple[str, ...] = (
    "ZMorphology",
    "VolumeMorphology",
    "SphericityMorphology",
    "ZExtentMorphology",
    "TouchesZEdge",
)


def current_z(viewer) -> int | None:
    """Z plane shown by a napari viewer, None for data without Z."""
    dims = getattr(viewer, "dims", None)
    if dims is None or dims.ndim < 4:
        return None
    return int(dims.current_step[1])


@dataclass(frozen=True)
class ZRange:
    """Planes occupied by an object.

    ``first`` and ``last`` are the first and last plane holding the object
    (None when no plane does); ``gaps`` are the planes between them that do
    not hold it.
    """

    first: int | None
    last: int | None
    gaps: tuple[int, ...]


def object_z_range(objects) -> ZRange:
    """Planes holding an object, from (volume, label) pairs.

    Each volume is a (Z, Y, X) label array; the planes of all pairs are
    combined. Pairs with no volume, a volume that is not (Z, Y, X), or a
    label that is 0 or missing (NaN) are skipped.
    """
    planes: set[int] = set()
    for volume, label in objects:
        if volume is None:
            continue
        volume = np.asarray(volume)
        label = _positive_float(label)
        if volume.ndim != 3 or label is None:
            continue
        found = np.flatnonzero((volume == int(label)).any(axis=(1, 2)))
        planes.update(int(z) for z in found)
    if not planes:
        return ZRange(None, None, ())
    first, last = min(planes), max(planes)
    gaps = tuple(z for z in range(first, last + 1) if z not in planes)
    return ZRange(first, last, gaps)
