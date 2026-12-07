"""Tests that a saved 3D table without measurements is never reused.

A table written while the Z step was missing holds no ``label_id`` column.
Reusing it would skip measuring on every later load, so in 3D it counts as
missing. 2D loading is unchanged.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from SECQUOIA.core.quantification.naming import intensity_column, label_column
from SECQUOIA.core.tracking import track_data
from SECQUOIA.core.tracking.track_data import (
    _load_cached_position_measurements,
)

ORIGINAL = pd.DataFrame({"Position": [1], "t": [0], "X": [7]})


def _window(z_values):
    """Build the stand-in main window the cache loader reads."""
    return SimpleNamespace(
        ids_channels=["w00"],
        n_channels=1,
        n_masks=1,
        basic=SimpleNamespace(flag=False),
        track_df=ORIGINAL.copy(),
        z_values=z_values,
    )


def _unmeasured():
    """A table as saved without measurements."""
    return pd.DataFrame(
        {
            "Identification": [1, 1],
            "t": [0, 1],
            "Position": [1, 1],
            "XMorphology": [1.0, 2.0],
            "YMorphology": [3.0, 4.0],
        }
    )


@pytest.fixture
def cached_csv(tmp_path, monkeypatch):
    """Point the loader at a CSV in tmp_path; returns a writer for its content."""
    path = tmp_path / "cache.csv"
    monkeypatch.setattr(
        track_data, "_position_csv_path", lambda *args, **kwargs: str(path)
    )

    def write(df):
        df.to_csv(path, index=False)

    return write


def test_an_unmeasured_3d_cache_is_ignored(cached_csv):
    """In 3D, a cached table without label_id columns counts as missing and track_df is untouched."""
    cached_csv(_unmeasured())
    window = _window(list(range(1, 9)))
    result = _load_cached_position_measurements(window, 1, 1, 2)
    assert result is None
    pd.testing.assert_frame_equal(window.track_df, ORIGINAL)


def test_a_measured_3d_cache_is_reused(cached_csv):
    """In 3D, a cached table with measurements is loaded as before."""
    df = _unmeasured()
    df[label_column(1)] = [5, 6]
    df[intensity_column("MeanNoBgCorrected", "w00", 1)] = [10.0, 11.0]
    cached_csv(df)
    window = _window(list(range(1, 9)))
    result = _load_cached_position_measurements(window, 1, 1, 2)
    assert result is not None
    assert list(result[label_column(1)]) == [5, 6]
    assert list(result[intensity_column("MeanNoBgCorrected", "w00", 1)]) == [
        10.0,
        11.0,
    ]


def test_an_unmeasured_2d_cache_is_still_reused(cached_csv):
    """In 2D, the same unmeasured table is reused exactly as before."""
    cached_csv(_unmeasured())
    window = _window([1])
    result = _load_cached_position_measurements(window, 1, 1, 2)
    assert result is not None
