"""Utilities for working with time point indices in microscopy image filenames.

This module provides helpers to extract 1-based time point numbers from
filenames containing patterns like `_t00001_`, and to convert selected
time ranges from filename-based indexing to 0-based napari/track dataframe
indices. It also hosts the shared "imported real time" helpers.
"""

from __future__ import annotations

import os
import re

import pandas as pd

from SECQUOIA.config import TRACKING

_T_RE = re.compile(r"_t(\d{5})_")

# Prefix of the imported real-time columns, e.g. ``RealTimeMinutes_Ch1``.
RT_PREFIX = TRACKING.REALTIME_PREFIX
# Parses position / timepoint / wavelength out of an ``Image File`` entry.
_RT_NAME_RE = re.compile(
    r"[\\/_]p(?P<p>\d+).*?[\\/_]t(?P<t>\d+).*?(?:[\\/_]z\d+.*?)?[\\/_]w(?P<w>\d+)",
    re.IGNORECASE,
)


def filename_t_file_number(path: str) -> int | None:
    """The 1-based time point in a ``_t00001_`` filename, or ``None``.

    The ``t`` token must be exactly five digits.
    """
    m = _T_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def current_t_range(main_window) -> tuple[int, int, int, int]:
    """The selected time range, as file numbers and as 0-based indices.

    Returns ``(t_file_min, t_file_max, t_idx_min, t_idx_max)``: the file
    numbers are 1-based as in ``_t00001_``, the indices are what napari and
    ``track_df`` use.
    """
    t_file_min = int(getattr(main_window, "time_min_selected", 1))
    t_file_max = int(getattr(main_window, "time_max_selected", t_file_min))
    if t_file_max < t_file_min:
        t_file_max = t_file_min
    t_idx_min = t_file_min - 1
    t_idx_max = t_file_max - 1
    return t_file_min, t_file_max, t_idx_min, t_idx_max


def t_rebase_offset(main_window) -> int:
    """Frames that ``track_df['t']`` is shifted from the experiment's first frame.

    Loading a time interval rebases ``t`` to start at 0, so this is the amount
    to add back to get the original 0-based frame (``t_idx_min``); 0 when no
    interval is set.
    """
    try:
        return current_t_range(main_window)[2]
    except (TypeError, ValueError):
        return 0


ORIGINAL_T_COLUMN = "original_t"


def rebase_df_to_t_range(
    df: pd.DataFrame, t_file_min: int, t_file_max: int
) -> pd.DataFrame:
    """Rows of `df` in the 1-based file range, with ``t`` rebased to 0."""
    if ORIGINAL_T_COLUMN in df.columns:
        original = pd.to_numeric(df[ORIGINAL_T_COLUMN], errors="coerce")
    else:
        original = df["t"] + 1
    keep = (original >= t_file_min) & (original <= t_file_max)

    out = df[keep].drop(columns=[ORIGINAL_T_COLUMN], errors="ignore").copy()
    out["t"] = (original[keep] - t_file_min).astype(df["t"].dtype)
    return out


def rebase_track_df_to_t_range(main_window) -> None:
    """Keep the ``track_df`` rows of the selected time range and rebase ``t`` to 0."""
    df = getattr(main_window, "track_df", None)
    if df is None or "t" not in df.columns:
        return
    t_file_min, t_file_max, _, _ = current_t_range(main_window)
    main_window.track_df = rebase_df_to_t_range(df, t_file_min, t_file_max)


def with_original_t(main_window, df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` with ``original_t`` (1-based file number) right after ``t``."""
    if df is None or "t" not in df.columns:
        return df
    try:
        t_file_min = current_t_range(main_window)[0]
    except (TypeError, ValueError):
        t_file_min = 1
    out = df.drop(columns=[ORIGINAL_T_COLUMN], errors="ignore")
    out.insert(
        out.columns.get_loc("t") + 1,
        ORIGINAL_T_COLUMN,
        pd.to_numeric(out["t"], errors="coerce") + t_file_min,
    )
    return out


def calculate_time(main_window) -> None:
    """Fill ``Calculated_Time`` (minutes) from the saved Δt and the ``t`` column."""
    dt_sec = float(main_window.dt_seconds)
    main_window.time_interval = dt_sec

    df = main_window.track_df
    if "t" in df.columns:
        df = df.copy()
        df["Calculated_Time"] = (df["t"].astype(float) * dt_sec) / 60.0
        main_window.track_df = df


def realtime_columns(cols) -> list[str]:
    """Return the imported real-time columns present in ``cols``."""
    return [c for c in cols if isinstance(c, str) and c.startswith(RT_PREFIX)]


def build_realtime_lookup(
    main_window, force: bool = False
) -> pd.DataFrame | None:
    """Build (and cache) the wide ``(Position, t) -> per channel time`` table."""
    if not force:
        cached = getattr(main_window, "_rt_wide", None)
        if cached is not None:
            return cached

    rt_df = getattr(main_window, "import_rt_df", None)
    if not isinstance(rt_df, pd.DataFrame) or rt_df.empty:
        main_window._rt_wide = None
        return None
    if not {"Image File", "Measurement Time (ms)"}.issubset(rt_df.columns):
        main_window._rt_wide = None
        return None

    try:
        n_channels = int(getattr(main_window, "n_channels", 0) or 0)
    except (TypeError, ValueError):
        n_channels = 0

    t_offset = t_rebase_offset(main_window)
    rows = []
    for s, ms in zip(
        rt_df["Image File"].astype(str),
        rt_df["Measurement Time (ms)"],
        strict=False,
    ):
        m = _RT_NAME_RE.search(s)
        if not m:
            continue
        pos = int(m.group("p").lstrip("0") or "0")
        t_raw = int(m.group("t"))
        ch_orig = int(m.group("w"))
        # filenames are 1-based, track_df is 0-based and rebased to the interval
        t_adj = max(0, t_raw - 1) - t_offset
        if t_adj < 0:
            continue

        try:
            minutes = float(ms) / 60_000.0  # ms -> minutes
        except (TypeError, ValueError):
            continue

        rows.append((pos, t_adj, ch_orig, minutes))

    if not rows:
        main_window._rt_wide = None
        return None

    tidy = pd.DataFrame(
        rows, columns=["Position", "t", "_ch_orig", "_minutes"]
    ).drop_duplicates(subset=["Position", "t", "_ch_orig"])

    unique_ch = sorted(tidy["_ch_orig"].unique())
    ch_map = {orig: i + 1 for i, orig in enumerate(unique_ch)}
    tidy["_ch"] = tidy["_ch_orig"].map(ch_map)

    if n_channels > 0:
        tidy = tidy[tidy["_ch"] <= n_channels]
    if tidy.empty:
        main_window._rt_wide = None
        return None

    wide = tidy.pivot_table(
        index=["Position", "t"],
        columns="_ch",
        values="_minutes",
        aggfunc="first",
    ).reset_index()

    main_window._rt_wide = wide
    return wide


def apply_realtime(
    df: pd.DataFrame | None, wide: pd.DataFrame | None
) -> pd.DataFrame | None:
    """Left-join the real-time columns onto ``df`` by ``(Position, t)``."""
    if df is None or wide is None or getattr(df, "empty", True):
        return df
    if not {"Position", "t"}.issubset(df.columns):
        return df

    left = df.copy()
    left["_rt_pos"] = pd.to_numeric(left["Position"], errors="coerce")
    left["_rt_t"] = pd.to_numeric(left["t"], errors="coerce")

    right = wide.copy()
    right["_rt_pos"] = pd.to_numeric(right["Position"], errors="coerce")
    right["_rt_t"] = pd.to_numeric(right["t"], errors="coerce")
    right = right.drop(columns=["Position", "t"])

    merged = left.merge(
        right, how="left", on=["_rt_pos", "_rt_t"], suffixes=("", "_rt")
    )
    merged.drop(columns=["_rt_pos", "_rt_t"], inplace=True)

    for ch in [c for c in merged.columns if isinstance(c, int)]:
        merged[f"{RT_PREFIX}{ch}"] = merged[ch]
        merged.drop(columns=[ch], inplace=True)
    return merged
