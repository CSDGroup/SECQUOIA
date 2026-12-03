"""Per (mask, channel, frame) regionprops measurement engine.

3D update (Module 3): a label frame can now be a (Z, Y, X) volume instead
of a (Y, X) image. It is measured against (Z, Y, X) image volumes with the
same intensity formulas as in 2D. The centroid is reported as (z, y, x);
the Z centroid is written to the ``ZMorphology`` columns. Perimeter,
orientation and eccentricity exist only in 2D, so they stay empty for
volumes. The axis lengths of a volume count one Z plane as `z_scale`
pixels (the Z step in pixels); the voxel count, centroid and intensities
do not use it. A channel whose frame has another shape than the labels
(another number of planes, a 2D frame against a volume, or a volume
against 2D masks in a 3D dataset) is skipped, with one warning per
channel. 2D data is measured as before.
Four values exist only for volumes: the volume in cubic micrometres, the
sphericity (1 for a perfect ball, lower for flat or elongated objects),
the number of Z planes the object spans, and whether it touches the first
or last plane. They are stored in ``FrameMeasurements.extra``.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects
from skimage.measure import (
    marching_cubes,
    mesh_surface_area,
    regionprops_table,
)

from SECQUOIA.config import FEATURES
from SECQUOIA.core import zstack
from SECQUOIA.core.quantification.image_layers import (
    ImageLayer,
    _ensure_int_labels,
    _image_layers,
    _is_frame_present,
    _presence_flags,
)
from SECQUOIA.core.quantification.naming import (
    FeatureNaming,
    centroid_columns,
    label_column,
)
from SECQUOIA.core.quantification.progress import ProgressReporter

LOG = logging.getLogger(__name__)

# Regionprops properties measured once per (mask, frame); channel independent.
SHAPE_PROPERTIES = (
    "centroid",
    "area",
    "perimeter",
    "orientation",
    "eccentricity",
    "label",
    "axis_major_length",
    "axis_minor_length",
)

# Shape properties for (Z, Y, X) volumes: no perimeter, orientation or
# eccentricity. "bbox" and "image" are used by the 3D-only values.
SHAPE_PROPERTIES_3D = (
    "centroid",
    "area",
    "label",
    "axis_major_length",
    "axis_minor_length",
    "bbox",
    "image",
)

# Regionprops properties measured against the intensity image. One
# regionprops call per (mask, frame) covers every channel at once; the
# results come back suffixed with the layer index.
INTENSITY_PROPERTIES = (
    "mean_intensity",
    "min_intensity",
    "max_intensity",
    "intensity_std",
)

# Metrics written per image layer; "Sum"/"CV" are derived, not measured.
INTENSITY_METRICS = tuple(FEATURES.METRIC_PREFIXES)

# Regionprops key -> SECQUOIA column prefix (see :class:`FeatureNaming`).
SHAPE_PROP_TO_PREFIX = {
    "area": "AreaMorphology",
    "perimeter": "PerimeterMorphology",
    "orientation": "Orientation",
    "eccentricity": "Eccentricity",
    "axis_major_length": "AxisMajorLength",
    "axis_minor_length": "AxisMinorLength",
}


def sum_intensity(region_mask, intensity_image) -> float:
    """Sum the intensities inside one region."""
    return float(np.sum(intensity_image[region_mask], dtype=np.float64))


@dataclass
class FrameMeasurements:
    """Regionprops results of a single (mask, frame), as arrays."""

    label_ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    shape: dict[str, np.ndarray | None]
    intensity: list[dict[str, np.ndarray | None]]
    z: np.ndarray | None = None
    extra: dict[str, np.ndarray] | None = None

    def select(self, keep: np.ndarray) -> "FrameMeasurements":
        """Return a copy restricted to the objects flagged in `keep`."""

        def _sub(values):
            return None if values is None else values[keep]

        return FrameMeasurements(
            label_ids=self.label_ids[keep],
            x=self.x[keep],
            y=self.y[keep],
            shape={k: _sub(v) for k, v in self.shape.items()},
            intensity=[
                {k: _sub(v) for k, v in layer.items()}
                for layer in self.intensity
            ],
            z=_sub(self.z),
            extra=(
                None
                if self.extra is None
                else {k: v[keep] for k, v in self.extra.items()}
            ),
        )


def _as_2d_image(image):
    """Return a 2-D view of `image`, or None if it cannot be interpreted."""
    if image is None:
        return None
    if image.ndim > 2:
        image = image[..., 0]
    return image if image.ndim == 2 else None


def _stack_intensity_images(images: list[np.ndarray]) -> np.ndarray | None:
    """Stack per layer 2-D frames into one ``(H, W, K)`` multichannel image."""
    if not images:
        return None
    return np.stack(images, axis=-1)


def _regionprops_for_frame(labels, intensity_stack):
    """Run regionprops once for one (mask, frame)."""
    shape_properties = (
        SHAPE_PROPERTIES_3D if labels.ndim == 3 else SHAPE_PROPERTIES
    )
    properties = list(shape_properties)
    if intensity_stack is None:
        props = regionprops_table(labels, properties=properties)
    else:
        props = regionprops_table(
            labels,
            intensity_image=intensity_stack,
            properties=properties + list(INTENSITY_PROPERTIES),
        )

    if len(props["label"]) == 0:
        return None
    return props


def _float_array(props: dict, key: str):
    if key not in props:
        return None
    return np.asarray(props[key], dtype=float)


def _coefficient_of_variation(std_values, mean_values):
    """CV in percent; NaN wherever the mean is zero."""
    if std_values is None or mean_values is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = std_values / mean_values * 100.0
    return np.where(mean_values == 0, np.nan, cv)


def _layer_intensity(props: dict, layer: int, areas):
    """Pull the metrics of one layer out of a multichannel regionprops dict."""
    mean_values = _float_array(props, f"mean_intensity-{layer}")
    std_values = _float_array(props, f"intensity_std-{layer}")
    sum_values = (
        None if (mean_values is None or areas is None) else mean_values * areas
    )
    return {
        "Mean": mean_values,
        "Min": _float_array(props, f"min_intensity-{layer}"),
        "Max": _float_array(props, f"max_intensity-{layer}"),
        "Sum": sum_values,
        "Std": std_values,
        "CV": _coefficient_of_variation(std_values, mean_values),
    }


def _measurements_from_props(props: dict, n_layers: int) -> FrameMeasurements:
    """Convert one multichannel regionprops dict into a `FrameMeasurements`."""
    label_ids = np.asarray(props["label"], dtype=int)
    zeros = np.zeros_like(label_ids)
    zs = None
    if "centroid-2" in props:
        zs = np.asarray(props["centroid-0"], dtype=float)
        ys = np.rint(props["centroid-1"]).astype(int)
        xs = np.rint(props["centroid-2"]).astype(int)
    else:
        ys = (
            np.rint(props["centroid-0"]).astype(int)
            if "centroid-0" in props
            else zeros
        )
        xs = (
            np.rint(props["centroid-1"]).astype(int)
            if "centroid-1" in props
            else zeros
        )

    shape = {
        prefix: _float_array(props, key)
        for key, prefix in SHAPE_PROP_TO_PREFIX.items()
    }
    areas = shape.get("AreaMorphology")

    return FrameMeasurements(
        label_ids=label_ids,
        x=xs,
        y=ys,
        z=zs,
        shape=shape,
        intensity=[
            _layer_intensity(props, layer, areas) for layer in range(n_layers)
        ],
    )


def _sphericity(mask: np.ndarray, z_scale: float) -> float:
    """Return the sphericity of one object, or NaN if it cannot be meshed.

    Sphericity is pi^(1/3) (6V)^(2/3) / A, with V the volume in voxels
    times `z_scale` and A the surface area of the marching-cubes mesh of
    the mask. It is about 1 for a ball and lower for flat or elongated
    objects. The computed value is kept even when above 1: the mesh of a
    very small object is smaller than its voxel volume suggests (a single
    voxel gives about 2.79), so such objects can exceed 1. On voxel data
    the value is also biased low by the staircase surface and depends on
    the Z step (a 4x5x5 um ellipsoid gives about 0.81 at a 2 um step,
    against about 0.99 analytically), so compare values only between
    acquisitions with the same settings.
    """
    padded = np.pad(mask, 1)
    try:
        verts, faces, _, _ = marching_cubes(
            padded, 0.5, spacing=(z_scale, 1.0, 1.0)
        )
    except (ValueError, RuntimeError):
        return float("nan")
    area = mesh_surface_area(verts, faces)
    if area == 0:
        return float("nan")
    volume = float(mask.sum()) * z_scale
    return float(np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area)


def _three_d_extras(
    props: dict,
    n_planes: int,
    z_scale: float,
    voxel_um3: float | None,
) -> dict[str, np.ndarray]:
    """Return the four 3D-only values of every object of one frame."""
    area = np.asarray(props["area"], dtype=float)
    z_start = np.asarray(props["bbox-0"], dtype=float)
    z_stop = np.asarray(props["bbox-3"], dtype=float)
    volume = (
        np.full_like(area, np.nan) if voxel_um3 is None else area * voxel_um3
    )
    return {
        "VolumeMorphology": volume,
        "SphericityMorphology": np.array(
            [_sphericity(image, z_scale) for image in props["image"]],
            dtype=float,
        ),
        "ZExtentMorphology": z_stop - z_start,
        "TouchesZEdge": ((z_start == 0) | (z_stop == n_planes)).astype(float),
    }


def measure_frame(
    labels,
    layer_images: list,
    *,
    z_scale: float = 1.0,
    voxel_um3: float | None = None,
) -> FrameMeasurements | None:
    """Measure every object of one (2D or 3D) frame against every layer.

    `z_scale` (Z step in pixels) and `voxel_um3` (voxel volume, or None
    when the units are unknown) describe the 3D geometry; they are used
    for the 3D-only values stored in `extra`. In 3D the axis lengths are
    measured with one plane worth `z_scale` pixels.
    """
    props = _regionprops_for_frame(
        labels, _stack_intensity_images(layer_images)
    )
    if props is None:
        return None
    measurements = _measurements_from_props(props, len(layer_images))
    if labels.ndim == 3:
        scaled = regionprops_table(
            labels,
            properties=["axis_major_length", "axis_minor_length"],
            spacing=(z_scale, 1.0, 1.0),
        )
        measurements.shape["AxisMajorLength"] = scaled["axis_major_length"]
        measurements.shape["AxisMinorLength"] = scaled["axis_minor_length"]
        measurements.extra = _three_d_extras(
            props, labels.shape[0], z_scale, voxel_um3
        )
    return measurements


def measure_single_object(
    labels,
    layer_images: list,
    label_id: int,
    *,
    z_scale: float = 1.0,
    voxel_um3: float | None = None,
) -> FrameMeasurements | None:
    """Measure exactly one label, without touching the rest of the frame."""
    label_id = int(label_id)
    if label_id <= 0 or labels is None:
        return None

    boxes = find_objects(labels, max_label=label_id)
    if len(boxes) < label_id:
        return None
    box = boxes[label_id - 1]
    if box is None:
        return None

    labels_crop = np.where(
        labels[box] == label_id, np.int32(label_id), np.int32(0)
    )
    measurements = measure_frame(
        labels_crop,
        [img[box] for img in layer_images],
        z_scale=z_scale,
        voxel_um3=voxel_um3,
    )
    if measurements is None:
        return None

    measurements.y = measurements.y + box[-2].start
    measurements.x = measurements.x + box[-1].start
    if measurements.z is not None:
        measurements.z = measurements.z + box[0].start
    if measurements.extra is not None:
        measurements.extra["TouchesZEdge"] = np.full(
            len(measurements.label_ids),
            float(box[0].start == 0 or box[0].stop == labels.shape[0]),
        )
    return measurements


def _drop_small_objects(
    measurements: FrameMeasurements, min_area_pixels: float
) -> FrameMeasurements | None:
    """Remove objects below `min_area_pixels`; None if nothing survives."""
    areas = measurements.shape.get("AreaMorphology")
    if areas is not None and areas.size:
        keep = areas >= float(min_area_pixels)
    else:
        keep = np.ones_like(measurements.label_ids, dtype=bool)
    if not np.any(keep):
        return None
    if keep.all():
        return measurements
    return measurements.select(keep)


def _rows_from_measurements(
    measurements: FrameMeasurements,
    *,
    mask_idx: int,
    t: int,
    position,
    shape_columns: dict[str, str],
    intensity_columns: list[dict[str, str]],
) -> list[dict]:
    """Turn one frame's measurements into one row dict per object."""
    x_col, y_col = centroid_columns(mask_idx)
    lab_col = label_column(mask_idx)

    shape_writes = [
        (shape_columns[prefix], values)
        for prefix, values in measurements.shape.items()
        if values is not None
    ]
    extra_writes = [
        (f"{prefix}M{mask_idx}", values)
        for prefix, values in (measurements.extra or {}).items()
    ]
    intensity_writes = [
        (columns[metric], values)
        for columns, layer in zip(
            intensity_columns, measurements.intensity, strict=False
        )
        for metric, values in layer.items()
        if values is not None and np.isfinite(values).all()
    ]

    rows = []
    for k, label_id in enumerate(measurements.label_ids):
        row = {
            "Position": position,
            "t": t,
            "XMorphology": int(measurements.x[k]),
            "YMorphology": int(measurements.y[k]),
            x_col: float(measurements.x[k]),
            y_col: float(measurements.y[k]),
            lab_col: int(label_id),
            "__mask_idx__": mask_idx,
        }
        if measurements.z is not None:
            row["ZMorphology"] = float(measurements.z[k])
            row[f"ZMorphologyM{mask_idx}"] = float(measurements.z[k])
        for column, values in extra_writes:
            row[column] = float(values[k])
        for column, values in shape_writes:
            row[column] = float(values[k])
        for column, values in intensity_writes:
            row[column] = float(values[k])
        rows.append(row)
    return rows


def _active_layers_at(
    layers: list[ImageLayer],
    *,
    t: int,
    layer_frames: list[int],
    layer_flags: list,
    labels_shape: tuple | None = None,
    dataset_3d: bool = False,
    warned: set | None = None,
) -> tuple[list[int], list[np.ndarray]]:
    """Which layers have a usable frame at `t`, and their images.

    When the labels are 3D or the dataset is 3D (`dataset_3d`), a layer
    whose frame shape differs from `labels_shape` (including a 2D frame
    against a volume) is skipped; its channel is named once in `warned`.
    Otherwise the frame is read as a 2D image.
    """
    check_shape = dataset_3d or (
        labels_shape is not None and len(labels_shape) == 3
    )
    active_idx: list[int] = []
    images: list[np.ndarray] = []

    for i, layer in enumerate(layers):
        if t >= layer_frames[i]:
            continue
        if not _is_frame_present(layer_flags[i], t, layer_frames[i]):
            continue
        image = layer.stack[t]
        if check_shape:
            mismatch = image is not None and np.shape(image) != tuple(
                labels_shape
            )
        else:
            image = _as_2d_image(image)
            mismatch = False
        if image is None:
            continue
        if mismatch:
            if warned is not None and layer.channel not in warned:
                warned.add(layer.channel)
                LOG.warning(
                    "[3D] Channel %s: image volume %s differs from "
                    "the mask volume %s. Skipping this channel.",
                    layer.channel,
                    image.shape,
                    tuple(labels_shape),
                )
            continue
        active_idx.append(i)
        images.append(image)

    return active_idx, images


def measure_objects(
    main_window,
    label_entries,
    naming: FeatureNaming,
    *,
    position,
    min_area_pixels: float,
    progress: ProgressReporter,
) -> list[dict]:
    """Measure every mask and frame, returning one row per segmented object."""
    layers = _image_layers(main_window)
    if not layers:
        return []

    layer_flags = [
        _presence_flags(main_window, layer.channel) for layer in layers
    ]
    rows: list[dict] = []
    geometry = zstack.measurement_geometry(main_window)
    warned_channels: set = set()

    for mask_idx, raw_stack in label_entries:
        label_stack = _ensure_int_labels(raw_stack)

        shape_columns = {
            prefix: naming.shape_column(prefix, mask_idx)
            for prefix in SHAPE_PROP_TO_PREFIX.values()
        }
        layer_columns = [
            {
                metric: naming.intensity_column(
                    f"{metric}{layer.variant}", layer.channel, mask_idx
                )
                for metric in INTENSITY_METRICS
            }
            for layer in layers
        ]
        layer_frames = [
            min(len(layer.stack), len(label_stack)) for layer in layers
        ]
        n_frames = max(layer_frames, default=0)

        for t in range(n_frames):
            try:
                labels = label_stack[t]
                if labels is None or labels.ndim not in (2, 3):
                    continue

                active_idx, images = _active_layers_at(
                    layers,
                    t=t,
                    layer_frames=layer_frames,
                    layer_flags=layer_flags,
                    labels_shape=labels.shape,
                    dataset_3d=bool(geometry),
                    warned=warned_channels,
                )

                measurements = measure_frame(labels, images, **geometry)
                if measurements is None:
                    continue

                measurements = _drop_small_objects(
                    measurements, min_area_pixels
                )
                if measurements is None:
                    continue

                rows.extend(
                    _rows_from_measurements(
                        measurements,
                        mask_idx=mask_idx,
                        t=t,
                        position=position,
                        shape_columns=shape_columns,
                        intensity_columns=[
                            layer_columns[i] for i in active_idx
                        ],
                    )
                )
            finally:
                progress.tick("Measuring frames…")

    return rows
