"""Bitwise combination and labelling of segmentation mask stacks.

3D update (Module 5): masks can be 4D ``(T, Z, Y, X)`` stacks.

- ``_footprint_3d`` builds the ellipsoid footprint: N px in Y/X and
  ``round(N / z_scale)`` planes in Z (``skimage.draw.ellipsoid``).
- 4D grow and shrink use ``scipy.ndimage`` (erosion with ``border_value=1`` so
  objects at the stack edge are not eaten); 2D and ``(T, Y, X)`` keep skimage.
- ``_label_volumes`` labels 4D results volume by volume;
  ``connected_components_stack`` still refuses 4D.
- ``relabel_separated`` and ``compute_bitwise_mask`` take ``z_scale``
  (default ``None``: a ball, one plane per pixel).
- Keep-separate grow of a 4D stack grows with the ellipsoid footprint, then
  gives each new voxel the label of the nearest object.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import ellipsoid
from skimage.measure import label
from skimage.morphology import binary_dilation, binary_erosion, disk
from skimage.segmentation import expand_labels

__all__ = [
    "compute_bitwise_mask",
    "connected_components_stack",
    "nudge_label_footprint",
    "relabel_separated",
]

_UNBOUNDED_DISTANCE = 1e9


def _footprint_3d(radius: int, z_scale: float | None) -> np.ndarray:
    """Ellipsoid footprint: `radius` px in Y/X and radius / z_scale planes (rounded half up) in Z."""
    planes = int(radius / (z_scale or 1.0) + 0.5)
    if planes == 0:
        return disk(radius).astype(bool)[None]
    return ellipsoid(planes, radius, radius)[1:-1, 1:-1, 1:-1]


def apply_mask_morphology(
    mask: np.ndarray, x: int, z_scale: float | None = None
) -> np.ndarray:
    """Dilate, erode, or no-op a mask depending on the sign of `x`.

    x > 0 → dilate by x pixels
    x < 0 → erode  by |x| pixels
    x = 0 → no-op

    A 4D ``(T, Z, Y, X)`` mask is grown or shrunk volume by volume with an
    ellipsoid footprint that uses `z_scale` (pixels per plane).
    """
    if x == 0:
        return mask.copy()

    if mask.ndim == 4:
        footprint = _footprint_3d(abs(x), z_scale)
        out = np.empty_like(mask, dtype=bool)
        for t in range(mask.shape[0]):
            if x > 0:
                out[t] = ndi.binary_dilation(mask[t], structure=footprint)
            else:
                out[t] = ndi.binary_erosion(
                    mask[t], structure=footprint, border_value=1
                )
        return out

    selem = disk(abs(x))
    op_morph = binary_dilation if x > 0 else binary_erosion

    if mask.ndim == 2:
        out = op_morph(mask, footprint=selem)
    elif mask.ndim == 3:
        out = np.empty_like(mask, dtype=bool)
        for i in range(mask.shape[0]):
            out[i] = op_morph(mask[i], footprint=selem)
    else:
        raise ValueError(
            "Unsupported mask ndim (only 2D, 3D or 4D supported)."
        )

    return out


def nudge_label_footprint(
    slice2d: np.ndarray, label_id: int, grow: bool
) -> np.ndarray:
    """Boolean footprint of `label_id` in `slice2d` after growing/shrinking by 1 px.

    Growing never encroaches on a neighboring label's pixels.
    """
    current = slice2d == label_id
    new = apply_mask_morphology(current, 1 if grow else -1)
    return new & ((slice2d == 0) | current) if grow else new


def connected_components_stack(binary_stack: np.ndarray) -> np.ndarray:
    """Label connected components in a 2D mask, or per time slice of a 3D ``(T, H, W)`` stack.

    Raises ``ValueError`` if `binary_stack` is neither 2D nor 3D.
    """
    if binary_stack.ndim == 2:
        return label(binary_stack)

    if binary_stack.ndim == 3:
        out = np.zeros_like(binary_stack, dtype=np.int32)
        for t in range(binary_stack.shape[0]):
            out[t] = label(binary_stack[t])
        return out

    raise ValueError("Input stack must be 2D or 3D.")


def _label_volumes(binary_stack: np.ndarray) -> np.ndarray:
    """Label a 4D ``(T, Z, Y, X)`` stack volume by volume (full 3D connectivity).

    Other dimensions go to `connected_components_stack`.
    """
    if binary_stack.ndim != 4:
        return connected_components_stack(binary_stack)

    out = np.zeros_like(binary_stack, dtype=np.int32)
    for t in range(binary_stack.shape[0]):
        out[t] = label(binary_stack[t])
    return out


def relabel_separated(
    binary_stack: np.ndarray,
    seed_stacks: list[np.ndarray],
    z_scale: float | None = None,
) -> np.ndarray:
    """Label a boolean result so that touching source objects stay separate.

    Assumes `binary_stack` and every array in `seed_stacks` are 3D
    ``(T, H, W)`` or 4D ``(T, Z, Y, X)`` stacks sharing the same shape. For 4D
    stacks, `z_scale` (pixels per plane) sets the Z spacing of the distances.
    """
    spacing = (
        (float(z_scale or 1.0), 1.0, 1.0) if binary_stack.ndim == 4 else None
    )
    extra = {} if spacing is None else {"spacing": spacing}
    out = np.zeros_like(binary_stack, dtype=np.int32)

    for t in range(binary_stack.shape[0]):
        seeds = np.zeros(binary_stack.shape[1:], dtype=np.int32)
        offset = 0
        for stack in seed_stacks:
            frame = stack[t]
            occupied = frame > 0
            seeds[occupied] = frame[occupied].astype(np.int32) + offset
            offset += int(frame.max())

        if seeds.max() == 0:
            out[t] = label(binary_stack[t])
            continue

        grown = expand_labels(seeds, distance=_UNBOUNDED_DISTANCE, **extra)
        out[t] = grown * binary_stack[t]
    return out


def compute_bitwise_mask(
    a: np.ndarray,
    b: np.ndarray | None,
    op: str,
    not_a: bool,
    not_b: bool,
    dil1v: int,
    dil2v: int,
    keep_separate: bool = False,
    z_scale: float | None = None,
) -> np.ndarray:
    """Combine two label stacks with a bitwise operator.

    `z_scale` (pixels per plane) is used only by 4D ``(T, Z, Y, X)`` stacks.
    """
    op = str(op).upper()

    if keep_separate and op == "NONE" and dil1v > 0 and not not_a:
        if a.ndim == 4:
            grown = apply_mask_morphology(a > 0, dil1v, z_scale)
            return relabel_separated(grown, [a], z_scale)
        return np.stack([expand_labels(sl, distance=dil1v) for sl in a])

    mask_a = a > 0
    if not_a:
        mask_a = ~mask_a
    mask_a = apply_mask_morphology(mask_a, dil1v, z_scale)

    if op == "NONE":
        return _label_volumes(mask_a)

    if b is None:
        raise ValueError("Second mask is required unless op is 'NONE'.")

    mask_b = b > 0
    if not_b:
        mask_b = ~mask_b
    mask_b = apply_mask_morphology(mask_b, dil2v, z_scale)

    if op == "INT":
        result = mask_a & mask_b
    elif op == "UNI":
        result = mask_a | mask_b
    elif op == "ME":
        result = mask_a ^ mask_b
    else:
        raise ValueError(f"Unsupported op: {op}")

    if keep_separate:
        seed_stacks = [
            stack
            for stack, inverted in ((a, not_a), (b, not_b))
            if stack is not None and not inverted
        ]
        return relabel_separated(result, seed_stacks, z_scale)

    return _label_volumes(result)
