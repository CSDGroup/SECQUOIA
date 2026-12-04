"""Disk I/O for segmentation mask files: loading, saving, and path resolution.

3D update: mask files are grouped by (time point, plane). A stack is
(T, Z, H, W) when several planes are loaded and (T, H, W) for one plane.
``load_masks`` has the new keyword-only arguments ``z_values`` and
``always_4d``. Labels are kept as stored; the "binary mask" test (only 0 and
one other value) runs once per time point over all its planes.

3D update (Module 9): saving understands the corrected slices of a 3D
experiment, ``(mask, t, z)`` with ``z`` the plane index. Only the file of the
edited plane (same ``_tNNNNN_`` and ``_zNNN_`` tokens) is written, or created
when missing; the plane number comes from ``main_window.z_values``. Masks are
loaded on the image planes, so a plane index always names the plane of the
images. A 2D entry ``(mask, t)`` behaves as before. ``find_exact_mask`` has
the optional ``z_file`` argument and ``labels_plane_from_container`` returns
the 2D plane to write.
"""

import concurrent.futures
import glob
import logging
import os
import re
import time

import imageio.v2 as imageio
import numpy as np
from skimage.measure import label

from SECQUOIA.core.zstack import (
    filename_z_number,
    plane_index,
    plane_number,
)
from SECQUOIA.utils.io_reload import (
    READ_ERRORS,
    raise_if_cancelled,
    read_with_reload,
)
from SECQUOIA.utils.timing import current_t_range as _current_t_range
from SECQUOIA.utils.timing import (
    filename_t_file_number as _filename_t_file_number,
)

LOG = logging.getLogger(__name__)


def _mask_worker_count(max_workers: int | None = None) -> int:
    """Return the number of reader threads for mask loading."""
    if max_workers:
        try:
            return max(1, min(8, int(max_workers)))
        except (TypeError, ValueError):
            pass

    n = None
    _process_cpu_count = getattr(os, "process_cpu_count", None)
    if _process_cpu_count is not None:
        n = _process_cpu_count()
    else:
        _sched_getaffinity = getattr(os, "sched_getaffinity", None)
        if _sched_getaffinity is not None:
            n = len(_sched_getaffinity(0))
    if not n:
        n = os.cpu_count()
    if not n:
        n = 1
    return max(1, min(8, max(2, n - 1)))


def mask_reader_for_format(image_format: str):
    """Return (read_fn, is_bgr) for the given image format.

    tif/tiff       -> tifffile (fast, keeps 16-bit)
    anything else  -> imageio
    fallback       -> imageio, if tifffile is unavailable
    """
    fmt = str(image_format or "").lower().lstrip(".")

    if fmt in ("tif", "tiff"):
        try:
            import tifffile

            return tifffile.imread, False
        except ImportError:
            pass
    return imageio.imread, False


def _mask_to_2d(arr: np.ndarray, is_bgr: bool) -> np.ndarray:
    """Collapse a possibly-multichannel image to a single 2-D plane."""
    if arr.ndim <= 2:
        return arr
    if is_bgr and arr.shape[-1] >= 3:
        return arr[..., 2]
    return arr[..., 0]


def _n_distinct_values(img: np.ndarray) -> int:
    """Exact count of distinct values, without np.unique's full sort.

    For non-negative integer images this is O(n + max) via bincount instead of
    O(n log n). Falls back to np.unique for anything else.
    """
    if img.dtype.kind not in ("u", "i"):
        return int(np.unique(img).size)

    flat = np.ravel(img)
    if flat.size == 0:
        return 0
    mn = int(flat.min())
    if mn < 0:
        return int(np.unique(img).size)
    mx = int(flat.max())
    if mx == 0:
        return 1
    if mx > 1 << 24:
        return int(np.unique(img).size)
    return int(np.count_nonzero(np.bincount(flat, minlength=mx + 1)))


def _plan_single_mask_stack(
    path_seg: str,
    pos_selection: str,
    image_format: str,
    dtype: np.dtype,
    recursive: bool,
    t_file_min: int | None,
    t_file_max: int | None,
    read_fn,
    is_bgr: bool,
    cancel=None,
    alloc=np.zeros,
    z_values: list[int] | None = None,
    always_4d: bool = False,
) -> tuple[np.ndarray | None, list]:
    """Allocate the output stack and build the per frame read tasks.

    Files are keyed by (time point, plane); a later file with the same key
    wins. The stack is (T, Z, H, W) when several planes are loaded (or
    ``always_4d``), else (T, H, W).
    """
    if not path_seg:
        LOG.warning("Segmentation path not set.")
        return None, []

    base = os.path.join(path_seg, os.path.basename(pos_selection))
    pattern = f"**/*.{image_format}" if recursive else f"*.{image_format}"
    search_glob = os.path.join(base, pattern)

    image_files = sorted(glob.glob(search_glob, recursive=recursive))

    use_range = t_file_min is not None and t_file_max is not None

    file_by_tz: dict[tuple[int, int], str] = {}
    for fp in image_files:
        t = _filename_t_file_number(fp)
        z = filename_z_number(fp)
        if t is None or z is None:
            continue
        if use_range and not t_file_min <= t <= t_file_max:
            continue
        file_by_tz[(t, z)] = fp

    if z_values is not None:
        planes = sorted(z_values)
        skipped = sorted({z for _, z in file_by_tz if z not in planes})
        if skipped:
            LOG.warning(
                "[%s] Ignoring mask planes %s: not in the requested planes.",
                path_seg,
                skipped,
            )
        file_by_tz = {k: v for k, v in file_by_tz.items() if k[1] in planes}
    else:
        planes = sorted({z for _, z in file_by_tz})

    if not file_by_tz:
        LOG.warning(
            "[%s] No segmentation masks found for position '%s'%s.",
            path_seg,
            os.path.basename(pos_selection),
            " in selected t range" if use_range else "",
        )
        return None, []

    keys = sorted(file_by_tz)
    try:
        probe = _mask_to_2d(
            read_with_reload(read_fn, file_by_tz[keys[0]], cancel=cancel),
            is_bgr,
        )
    except READ_ERRORS as e:
        LOG.error(
            "[%s] Giving up reading %s after reloading (%r); skipping this "
            "segmentation folder for this position.",
            path_seg,
            file_by_tz[keys[0]],
            e,
        )
        return None, []
    H, W = probe.shape[:2]

    if use_range:
        t_first = t_file_min
        T = max(0, t_file_max - t_file_min + 1)
    else:
        row_of_t = {t: i for i, t in enumerate(sorted({t for t, _ in keys}))}
        t_first = None
        T = len(row_of_t)

    four_d = always_4d or len(planes) > 1
    shape = (T, len(planes), H, W) if four_d else (T, H, W)
    stack = alloc(shape, dtype=dtype)

    tasks = []
    for t, z in keys:
        t_row = t - t_first if use_range else row_of_t[t]
        row = (t_row, plane_index(z, planes)) if four_d else t_row
        tasks.append((stack, row, file_by_tz[(t, z)]))
    if use_range:
        LOG.info(
            "[%s] Segmentation masks loaded into full T=%d frames.",
            path_seg,
            T,
        )
    else:
        LOG.info(
            "[%s] Segmentation masks loaded: %d images.", path_seg, len(tasks)
        )

    return stack, tasks


def _read_mask_into(
    task, read_fn, is_bgr: bool, dtype: np.dtype, cancel=None
) -> bool:
    """Decode one mask file into its row of the stack."""
    stack, row, fp = task
    raise_if_cancelled(cancel)
    try:
        img = _mask_to_2d(read_with_reload(read_fn, fp, cancel=cancel), is_bgr)
    except READ_ERRORS as e:
        LOG.error(
            "Giving up on mask frame after reloading: %s (%r). Leaving this "
            "frame's mask empty.",
            fp,
            e,
        )
        return False

    if img.dtype != dtype:
        img = img.astype(dtype, copy=False)

    stack[row] = img
    return True


def _label_binary_time_point(
    stack: np.ndarray, t_row: int, cancel=None
) -> bool:
    """Number the objects of one time point if it holds only 0 and one value.

    The test covers all planes of the time point together, so an object that
    spans planes gets one label. Returns True when the time point was binary.
    """
    raise_if_cancelled(cancel)
    frame = stack[t_row]
    if _n_distinct_values(frame) != 2:
        return False
    stack[t_row] = label(frame > 0).astype(stack.dtype, copy=False)
    return True


def load_masks(
    path_seg: str | list | tuple | dict,
    pos_selection: str,
    image_format: str,
    dtype: np.dtype = np.uint16,
    recursive: bool = False,
    t_file_min: int | None = None,
    t_file_max: int | None = None,
    max_workers: int | None = None,
    cancel=None,
    failed: list | None = None,
    alloc=np.zeros,
    *,
    z_values: list[int] | None = None,
    always_4d: bool = False,
) -> np.ndarray | list | dict | None:
    """Load segmentation masks for a position, optionally over a t-file range.

    All mask folders and all frames are decoded by a single bounded thread pool.
    The returned structure (array / list / dict) and the frame order are
    identical to the serial version. Labels are kept as stored, except that a
    binary time point (0 and one other value) is numbered object by object.

    ``z_values`` lists the plane numbers to load (increasing order); a plane
    with no file stays zero. ``always_4d`` returns (T, Z, H, W) stacks even
    for one plane. Without them, each stack is (T, Z, H, W) when its folder
    holds several planes, else (T, H, W).
    """
    read_fn, is_bgr = mask_reader_for_format(image_format)

    if isinstance(path_seg, (str | bytes)):
        paths, kind = [path_seg], "single"
    elif isinstance(path_seg, (list | tuple)):
        paths, kind = list(path_seg), "list"
    elif isinstance(path_seg, dict):
        paths, kind = list(path_seg.values()), "dict"
    else:
        LOG.error(
            "Unsupported type for path_seg. Provide a str, a list/tuple of str, "
            "or a dict[str, str]."
        )
        return None

    stacks: list = []
    all_tasks: list = []
    for p in paths:
        stack, tasks = _plan_single_mask_stack(
            p,
            pos_selection,
            image_format=image_format,
            dtype=dtype,
            recursive=recursive,
            t_file_min=t_file_min,
            t_file_max=t_file_max,
            read_fn=read_fn,
            is_bgr=is_bgr,
            cancel=cancel,
            alloc=alloc,
            z_values=z_values,
            always_4d=always_4d,
        )
        stacks.append(stack)
        all_tasks.extend(tasks)

    if all_tasks:
        workers = min(_mask_worker_count(max_workers), len(all_tasks))
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="mask_load"
        ) as ex:
            read_ok = ex.map(
                lambda t: _read_mask_into(t, read_fn, is_bgr, dtype, cancel),
                all_tasks,
            )
            bad = [
                t[2]
                for t, ok in zip(all_tasks, read_ok, strict=True)
                if not ok
            ]
        if failed is not None:
            failed.extend(bad)

        time_points = [
            (stack, t_row)
            for stack in stacks
            if stack is not None
            for t_row in range(stack.shape[0])
        ]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="mask_binary"
        ) as ex:
            n_binary = sum(
                ex.map(
                    lambda a: _label_binary_time_point(*a, cancel=cancel),
                    time_points,
                )
            )
        if n_binary:
            LOG.info("%d binary time point(s) numbered.", n_binary)

    if kind == "single":
        return stacks[0]
    if kind == "list":
        return stacks
    return dict(zip(path_seg.keys(), stacks, strict=False))


def t_file_from_idx(main_window, t_idx: int) -> int:
    """Map a rebased time index back to the original on disk t-file number."""
    t_file_min, _, _, _ = _current_t_range(main_window)
    return int(t_file_min + t_idx)


def position_name(main_window) -> str:
    """Return the position name derived from main_window.position_selection (e.g. '250615MA40_p0007')."""
    return (
        os.path.basename(
            os.path.normpath(getattr(main_window, "position_selection", ""))
        )
        or "pos"
    )


def position_dir_for_mask(mask_dir: str, pos_name: str) -> str:
    """Return the subfolder of `mask_dir` holding the given position."""
    return os.path.join(mask_dir, pos_name)


def labels2d_from_container(
    labels_container, mask_idx_1based: int, t_idx: int
) -> np.ndarray | None:
    """Extract a 2D labels slice for (mask_idx, t_idx) from a container."""
    if labels_container is None:
        return None

    try:
        if isinstance(labels_container, np.ndarray):
            arr = labels_container
            if arr.ndim == 2:
                return arr if t_idx == 0 else None
            if arr.ndim >= 3 and 0 <= t_idx < arr.shape[0]:
                return arr[t_idx]
            return None

        if isinstance(labels_container, (list | tuple)):
            k0 = int(mask_idx_1based) - 1
            if 0 <= k0 < len(labels_container):
                arr = np.asarray(labels_container[k0])
                if arr.ndim == 2:
                    return arr if t_idx == 0 else None
                if arr.ndim >= 3 and 0 <= t_idx < arr.shape[0]:
                    return arr[t_idx]
            return None

        if isinstance(labels_container, dict):
            key = str(mask_idx_1based)
            if key in labels_container:
                arr = np.asarray(labels_container[key])
            else:
                keys = sorted(labels_container.keys())
                k0 = int(mask_idx_1based) - 1
                if 0 <= k0 < len(keys):
                    arr = np.asarray(labels_container[keys[k0]])
                else:
                    return None
            if arr.ndim == 2:
                return arr if t_idx == 0 else None
            if arr.ndim >= 3 and 0 <= t_idx < arr.shape[0]:
                return arr[t_idx]
            return None
    except (RuntimeError, AttributeError, TypeError, ValueError):
        return None

    return None


def labels_plane_from_container(
    labels_container, mask_idx_1based: int, t_idx: int, z_idx: int | None
) -> np.ndarray | None:
    """Return the 2D plane to write for (mask, t, z), or None.

    A (H, W) frame is returned as is (``z_idx`` ignored). A (Z, H, W) volume
    gives plane ``z_idx`` when it is a valid index, else None: a whole volume
    is never written into one file.
    """
    frame = labels2d_from_container(labels_container, mask_idx_1based, t_idx)
    if frame is None:
        return None
    frame = np.asarray(frame)
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and z_idx is not None and 0 <= z_idx < frame.shape[0]:
        return frame[z_idx]
    return None


def find_exact_mask(
    dirpath: str,
    pos_name: str,
    t_file: int,
    image_format: str,
    z_file: int | None = None,
) -> str | None:
    """Locate the exact original mask file (of ``image_format``) matching pos_name and t_file.

    Matches names that:
    - start with '<pos_name>_'
    - contain '_tNNNNN_'
    - when ``z_file`` is given, have the plane number ``z_file`` in '_zNNN'

    Names are scanned in sorted order, so the result is deterministic.
    """
    patt_mid = f"_t{t_file:05d}_"
    try:
        for name in sorted(os.listdir(dirpath)):
            if not name.lower().endswith(f".{image_format}"):
                continue
            if not name.startswith(pos_name + "_"):
                continue
            if z_file is not None and filename_z_number(name) != z_file:
                continue
            if patt_mid in name:
                return os.path.join(dirpath, name)
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    return None


def infer_w_token(dirpath: str) -> str | None:
    """Infer a 'wNN' token from any file in the directory, e.g. 'w04'."""
    try:
        for name in os.listdir(dirpath):
            m = re.search(r"_w(\d+)", name)
            if m:
                return f"w{m.group(1)}"
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    return None


def fallback_mask_filename(
    dirpath: str,
    pos_name: str,
    t_file: int,
    image_format: str,
    z_token: str = "z001",
    m_token: str = "m00",
    default_w: str = "w01",
) -> str:
    """Build a filename when no exact original match exists: <pos_name>_tNNNNN_z###_wNN_m## _mask."""
    wtok = infer_w_token(dirpath) or default_w
    return os.path.join(
        dirpath,
        f"{pos_name}_t{t_file:05d}_{z_token}_{wtok}_{m_token}_mask.{image_format}",
    )


def save_masks_incremental(main_window) -> None:
    """Save only corrected mask slices into the copied segmentation folders under Analysis."""
    seg_dirs = getattr(main_window, "segmentation_paths", None)
    if not seg_dirs:
        LOG.warning(
            "No segmentation paths set. Did you copy them into Analysis?"
        )
        return

    corrected = sorted(
        set(getattr(main_window, "_corrected_slices", []) or [])
    )
    if not corrected:
        LOG.info("Nothing to save (no corrections tracked).")
        return

    pos_sel = getattr(main_window, "position_selection", None)
    if not pos_sel:
        LOG.warning("position_selection not set; load data first.")
        return

    started = time.perf_counter()
    pos = position_name(main_window)
    labels_container = getattr(main_window, "labels", None)
    n_masks = int(getattr(main_window, "n_masks", len(seg_dirs) or 1))

    saved_ok = set()
    saved = 0
    errors = 0

    z_values = list(getattr(main_window, "z_values", None) or [])

    for entry in corrected:
        mask_idx, t_idx, *rest = entry
        z_idx = rest[0] if rest else None
        where = f"t={t_idx}" if z_idx is None else f"t={t_idx}, z={z_idx}"
        # Validate mask index
        if mask_idx < 1 or mask_idx > n_masks:
            LOG.warning(
                "Skip invalid mask index %s (n_masks=%s).", mask_idx, n_masks
            )
            continue

        mask_root = seg_dirs[mask_idx - 1]
        if not mask_root:
            LOG.warning("Skip: no segmentation dir for mask %s.", mask_idx)
            continue

        pos_dir = position_dir_for_mask(mask_root, pos)
        if not os.path.isdir(pos_dir):
            try:
                os.makedirs(pos_dir, exist_ok=True)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                LOG.error("Cannot create position dir '%s': %s", pos_dir, e)
                continue

        # Labels slice
        labels2d = labels_plane_from_container(
            labels_container, mask_idx, t_idx, z_idx
        )
        if labels2d is None:
            LOG.warning(
                "Skip: no 2D labels plane for mask %s, %s.", mask_idx, where
            )
            continue

        # Plane number of the file (3D entries only)
        z_file = None
        if z_idx is not None:
            z_file = plane_number(z_idx, z_values)

        # Map to t-file number
        try:
            t_file = t_file_from_idx(main_window, t_idx)
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            LOG.warning("t-file mapping failed for t_idx=%s: %s", t_idx, e)
            continue

        image_format = str(getattr(main_window, "image_format", "png")).lstrip(
            "."
        )
        out_path = find_exact_mask(
            pos_dir, pos, t_file, image_format, z_file=z_file
        )
        if out_path is None:
            z_token = "z001" if z_file is None else f"z{z_file:03d}"
            out_path = fallback_mask_filename(
                pos_dir, pos, t_file, image_format, z_token=z_token
            )

        # Write image as uint16 labels
        try:
            arr = np.asarray(labels2d)
            if arr.dtype != np.uint16:
                arr = arr.astype(np.uint16, copy=False)
            read_with_reload(
                lambda p, _arr=arr: imageio.imwrite(p, _arr), out_path
            )
            LOG.debug(
                "Wrote corrected mask %s, %s (t_file=%s) -> %s",
                mask_idx,
                where,
                t_file,
                out_path,
            )
            saved_ok.add(entry)
            saved += 1
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            LOG.error("Error writing mask %s, %s: %s", mask_idx, where, e)
            errors += 1

    if hasattr(main_window, "_corrected_slices"):
        main_window._corrected_slices = set(corrected) - saved_ok

    if hasattr(main_window, "status_label") and main_window.status_label:
        main_window.status_label.setText(
            f"Status: Saved {saved} corrected slice(s), {errors} error(s)."
        )
    LOG.info(
        "Done. Saved=%d, Errors=%d, Remaining corrected=%d (%.1f s)",
        saved,
        errors,
        len(getattr(main_window, "_corrected_slices", [])),
        time.perf_counter() - started,
    )
