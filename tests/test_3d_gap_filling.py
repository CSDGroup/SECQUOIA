"""Gap filling in 3D leaves the 2D-only shape columns empty (Module 11)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from SECQUOIA.core.gap_filling import GapFillContext, fill_missing_frames
from SECQUOIA.core.quantification.measure import two_d_only_columns


def _track_df() -> pd.DataFrame:
    """Two track rows at t 0 and 1 whose perimeter is empty, as after 3D measuring."""
    return pd.DataFrame(
        {
            "Position": [1, 1],
            "Identification": ["e_p0001-001"] * 2,
            "TrackNumber": [1, 1],
            "t": [0, 1],
            "XMorphology": [5.0, 6.0],
            "YMorphology": [5.0, 6.0],
            "AreaMorphologyM1": [10.0, 11.0],
            "PerimeterMorphologyM1": [np.nan, np.nan],
        }
    )


def test_gap_rows_leave_2d_only_columns_empty_in_3d():
    """In 3D the made-up row at t 2 keeps the perimeter empty and the area 0."""
    df = _track_df()
    ctx = GapFillContext(
        position=1, frames=range(3), empty_columns=("PerimeterMorphologyM1",)
    )
    out = fill_missing_frames(df, ctx)
    gap = out[out["t"] == 2].iloc[0]
    assert np.isnan(gap["PerimeterMorphologyM1"])
    assert gap["AreaMorphologyM1"] == 0.0
    kept = out[out["t"] < 2]
    assert kept["AreaMorphologyM1"].tolist() == [10.0, 11.0]
    assert kept["PerimeterMorphologyM1"].isna().all()


def test_gap_rows_in_2d_keep_zero():
    """Without empty columns (2D) the made-up row at t 2 still has perimeter 0."""
    out = fill_missing_frames(
        _track_df(), GapFillContext(position=1, frames=range(3))
    )
    gap = out[out["t"] == 2].iloc[0]
    assert gap["PerimeterMorphologyM1"] == 0.0


def test_two_d_only_columns_are_found_by_name():
    """Only the exact perimeter, eccentricity and orientation columns are listed."""
    names = [
        "PerimeterMorphologyM1",
        "EccentricityM2",
        "OrientationM1",
        "AreaMorphologyM1",
        "PerimeterMorphologyM1_new",
        "XMorphology",
    ]
    assert two_d_only_columns(names) == [
        "PerimeterMorphologyM1",
        "EccentricityM2",
        "OrientationM1",
    ]


def test_context_of_a_3d_window_lists_the_2d_only_columns():
    """A window with several planes lists the 2D-only columns, one plane lists none."""
    window = SimpleNamespace(
        current_position_number=1,
        time_min_selected=1,
        time_max_selected=3,
        ids_channels=(),
        z_values=[1, 2, 3],
        track_df=pd.DataFrame(
            columns=["PerimeterMorphologyM1", "AreaMorphologyM1"]
        ),
    )
    ctx = GapFillContext.from_main_window(window)
    assert ctx.empty_columns == ("PerimeterMorphologyM1",)
    window.z_values = [1]
    assert GapFillContext.from_main_window(window).empty_columns == ()
