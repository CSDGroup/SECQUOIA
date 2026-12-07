"""Follow-up Task 1: a click on a cell shows the plane of its track point.

The helpers are tested on a fake main window (``types.SimpleNamespace``) and a
real napari ``ViewerModel`` holding a (3, 8, 4, 4) stack, so no Qt window is
needed.
"""

import types

import napari
import numpy as np
import pandas as pd

from SECQUOIA.utils.helpers import (
    selected_track_row,
    show_selected_track_plane,
    track_point_plane,
)

Z_VALUES = list(range(1, 9))


def _window(row, shape=(3, 8, 4, 4), z_values=Z_VALUES, plane=0):
    """Return a fake main window whose track_df holds one row of Tree-ID "A" at t=1."""
    viewer = napari.components.ViewerModel()
    viewer.add_image(np.zeros(shape))
    viewer.dims.set_current_step(1 if len(shape) == 4 else 0, plane)
    track_df = pd.DataFrame(
        [{"Identification": "A", "t": 1, "TrackNumber": 1, **row}]
    )
    return types.SimpleNamespace(
        viewer_1=viewer,
        track_df=track_df,
        ident="A",
        current_TrackNumber_plot=1,
        current_time_index=1,
        z_values=z_values,
    )


def test_track_point_plane_uses_zmorphology():
    """The plane is the rounded ZMorphology when it is known."""
    row = pd.Series({"ZMorphology": 4.6, "ZIndex": 2})
    assert track_point_plane(row, list(range(1, 9))) == 5


def test_track_point_plane_falls_back_to_zindex():
    """Without ZMorphology the plane is ZIndex converted to an index."""
    row = pd.Series({"ZMorphology": np.nan, "ZIndex": 3})
    assert track_point_plane(row, list(range(1, 9))) == 2


def test_track_point_plane_is_none_when_unknown():
    """Without ZMorphology and ZIndex there is no plane."""
    row = pd.Series({"ZMorphology": np.nan})
    assert track_point_plane(row, list(range(1, 9))) is None


def test_selected_track_row_prefers_the_selected_track():
    """After a division, the selected track's row is returned, not the first one."""
    track_df = pd.DataFrame(
        {
            "Identification": ["A", "A", "B"],
            "t": [4, 4, 4],
            "TrackNumber": [2, 3, 9],
        }
    )
    window = types.SimpleNamespace(
        track_df=track_df, ident="A", current_TrackNumber_plot=3
    )
    assert selected_track_row(window, 4)["TrackNumber"] == 3


def test_show_selected_track_plane_moves_the_viewer():
    """In 3D the viewer moves to the selected track point's plane."""
    window = _window({"ZMorphology": 5.0})
    show_selected_track_plane(window)
    assert window.viewer_1.dims.current_step[1] == 5


def test_show_selected_track_plane_clips_to_the_stack():
    """A plane beyond the stack is clipped to the last plane."""
    window = _window({"ZMorphology": 20.0})
    show_selected_track_plane(window)
    assert window.viewer_1.dims.current_step[1] == 7


def test_show_selected_track_plane_keeps_the_plane_when_unknown():
    """When the plane is unknown the viewer keeps its plane."""
    window = _window({}, plane=6)
    show_selected_track_plane(window)
    assert window.viewer_1.dims.current_step[1] == 6


def test_show_selected_track_plane_does_nothing_in_2d():
    """In 2D (one plane, 3D viewer dims) nothing changes and nothing fails."""
    window = _window({"ZMorphology": 0.0}, shape=(3, 4, 4), z_values=[1])
    before = tuple(window.viewer_1.dims.current_step)
    show_selected_track_plane(window)
    assert tuple(window.viewer_1.dims.current_step) == before
