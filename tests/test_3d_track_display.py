"""Tests for Module 17: track display options (numbers on nearby planes, lines limited in planes and time, selected track highlighted, saved options)."""

import logging

import napari
import numpy as np
import pandas as pd
import pytest

from SECQUOIA.config import TracksViewConfig
from SECQUOIA.gui.main_window import tracks_layer as tl
from SECQUOIA.gui.main_window.tracks_layer import (
    TracksLayer,
    track_label_copies,
)


@pytest.fixture(autouse=True)
def clean_display():
    """The test settings store with no saved track display option, emptied again after each test of this file."""
    from SECQUOIA.gui.loading import experiment_paths

    store = experiment_paths._settings()
    store.remove(tl.TRACK_DISPLAY_GROUP)
    store.sync()
    yield store
    store.remove(tl.TRACK_DISPLAY_GROUP)
    store.sync()


def test_the_defaults_are_the_agreed_values():
    """A new TracksViewConfig has the defaults the human agreed."""
    cfg = TracksViewConfig()
    assert (cfg.show_track_ids, cfg.id_font_size, cfg.id_plane_depth) == (
        True,
        10,
        1,
    )
    assert (cfg.id_color_on_plane, cfg.id_color_off_plane) == (
        "#ffffff",
        "#808080",
    )
    assert (
        cfg.render_track_lines,
        cfg.limit_lines_to_planes,
        cfg.line_plane_depth,
    ) == (
        True,
        True,
        4,
    )
    assert (cfg.tail_length, cfg.tail_all, cfg.head_length, cfg.head_all) == (
        5,
        False,
        0,
        False,
    )
    assert (
        cfg.tail_width,
        cfg.opacity,
        cfg.highlight,
        cfg.faded_track_opacity,
    ) == (
        2,
        1.0,
        "cell",
        0.2,
    )


def test_every_option_is_a_field():
    """Every saved option name is a field of TracksViewConfig."""
    assert set(tl.TRACK_DISPLAY_OPTIONS) <= set(
        TracksViewConfig.__dataclass_fields__
    )
    assert len(tl.TRACK_DISPLAY_OPTIONS) == 16


def test_without_saved_options_the_defaults_are_used(clean_display):
    """With nothing saved, load_track_display gives the default config."""
    assert tl.load_track_display() == TracksViewConfig()


def test_only_changed_options_are_saved(clean_display):
    """Only the options that differ from the default are written."""
    tl.save_track_display(
        TracksViewConfig(line_plane_depth=6, highlight="tree")
    )
    assert sorted(clean_display.allKeys()) == [
        "track_display/highlight",
        "track_display/line_plane_depth",
    ]


def test_saved_options_are_read_back_with_their_types(clean_display):
    """Saved options load with the values and types they were saved with."""
    tl.save_track_display(
        TracksViewConfig(
            id_font_size=14,
            tail_all=True,
            faded_track_opacity=0.35,
            id_color_off_plane="#404040",
        )
    )
    cfg = tl.load_track_display()
    assert cfg.id_font_size == 14 and type(cfg.id_font_size) is int
    assert cfg.tail_all is True
    assert (
        cfg.faded_track_opacity == 0.35
        and type(cfg.faded_track_opacity) is float
    )
    assert (
        cfg.id_color_off_plane == "#404040"
        and type(cfg.id_color_off_plane) is str
    )


def test_saving_a_default_again_removes_it(clean_display):
    """Saving an option back at its default removes it from the store."""
    tl.save_track_display(TracksViewConfig(line_plane_depth=6))
    tl.save_track_display(TracksViewConfig())
    assert clean_display.allKeys() == []


def test_reset_removes_every_saved_option(clean_display):
    """reset_track_display removes all saved options."""
    tl.save_track_display(TracksViewConfig(line_plane_depth=6, tail_width=3))
    assert clean_display.allKeys()
    tl.reset_track_display()
    assert clean_display.allKeys() == []


def test_an_unreadable_saved_option_falls_back_with_one_warning(
    clean_display, caplog
):
    """A saved number that cannot be read gives the default and one warning."""
    clean_display.setValue("track_display/line_plane_depth", "abc")
    with caplog.at_level(logging.WARNING, logger=tl.LOG.name):
        cfg = tl.load_track_display()
    assert cfg.line_plane_depth == 4
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "line_plane_depth" in warnings[0].getMessage()


def test_an_unknown_highlight_falls_back_with_one_warning(
    clean_display, caplog
):
    """A saved highlight that is not a known choice gives "cell" and one warning."""
    clean_display.setValue("track_display/highlight", "cousins")
    with caplog.at_level(logging.WARNING, logger=tl.LOG.name):
        cfg = tl.load_track_display()
    assert cfg.highlight == "cell"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "highlight" in warnings[0].getMessage()


def test_all_past_or_future_gives_the_large_value():
    """ "All" past or future gives napari 999999 time points, else the set length."""
    assert tl.napari_tail(TracksViewConfig(tail_all=True)) == 999999
    assert tl.napari_tail(TracksViewConfig()) == 5
    assert tl.napari_head(TracksViewConfig(head_all=True)) == 999999
    assert tl.napari_head(TracksViewConfig()) == 0


class Host(TracksLayer):
    """A stand-in for the main window: one viewer, a track table and a selection."""

    def __init__(self, viewer, planes=10):
        self.z_values = list(range(1, planes + 1))
        self.tracks_cfg = TracksViewConfig()
        self.viewer_fluorescence = [viewer]
        self.filtered_df = None
        self.ident = None
        self.current_TrackNumber_plot = None


def _viewer(planes=10, times=30):
    """A hidden napari viewer with one empty image of (times, planes, 32, 32), or (times, 32, 32) for one plane."""
    v = napari.Viewer(show=False)
    shape = (times, planes, 32, 32) if planes > 1 else (times, 32, 32)
    v.add_image(np.zeros(shape, dtype=np.uint8), name="image")
    return v


def _table(rows):
    """A track table from tuples (track_id, t, plane, Identification, TrackNumber)."""
    return pd.DataFrame(
        {
            "track_id": [r[0] for r in rows],
            "t": [r[1] for r in rows],
            "ZMorphology": [float(r[2]) for r in rows],
            "YMorphology": 10.0,
            "XMorphology": 10.0,
            "Identification": [r[3] for r in rows],
            "TrackNumber": [r[4] for r in rows],
        }
    )


def test_a_number_is_shown_one_plane_above_and_below():
    """With a number depth of 1, a point on plane 5 is on planes 4, 5 and 6: white on 5, grey on 4 and 6."""
    v = _viewer()
    try:
        host = Host(v)
        host.filtered_df = _table([(1, 0, 5, "A", 1)])
        host.update_display_track_id()
        layer = v.layers["TrackLabels"]
        planes = sorted(layer.data[:, 1].tolist())
        assert planes == [4.0, 5.0, 6.0]
        colours = {
            row[1]: c
            for row, c in zip(
                layer.data, layer.features["text_color"], strict=True
            )
        }
        assert colours == {5.0: "#ffffff", 4.0: "#808080", 6.0: "#808080"}
    finally:
        v.close()


def test_copies_are_built_by_a_pure_function():
    """track_label_copies puts each point first, then its copies at z-1, z+1, z-2, z+2."""
    data, rows, on = track_label_copies(np.array([[0, 5, 1, 1]], float), 2, 10)
    assert data[:, 1].tolist() == [5, 4, 6, 3, 7]
    assert rows.tolist() == [0, 0, 0, 0, 0]
    assert on.tolist() == [True, False, False, False, False]


def test_number_copies_stay_inside_the_stack():
    """Copies are made only on planes 0 to n_planes - 1."""
    low, _, _ = track_label_copies(np.array([[0, 0, 1, 1]], float), 3, 10)
    high, _, _ = track_label_copies(np.array([[0, 9, 1, 1]], float), 3, 10)
    assert low[:, 1].tolist() == [0, 1, 2, 3]
    assert high[:, 1].tolist() == [9, 8, 7, 6]


def test_with_a_depth_of_0_the_numbers_are_those_of_module_8():
    """A number depth of 0 gives exactly the Module 8 points and labels."""
    v = _viewer()
    try:
        host = Host(v)
        host.tracks_cfg.id_plane_depth = 0
        df = _table([(1, 0, 5, "A", 1), (2, 1, 3, "A", 2)])
        host.filtered_df = df
        host.update_display_track_id()
        layer = v.layers["TrackLabels"]
        assert np.array_equal(
            layer.data, host._track_point_array(df, with_id=False)
        )
        assert list(layer.features["track_label"]) == list(df["track_label"])
    finally:
        v.close()


def test_the_number_size_and_colours_follow_the_options():
    """The text size and the on-plane colour come from the config."""
    v = _viewer()
    try:
        host = Host(v)
        host.tracks_cfg.id_font_size = 14
        host.tracks_cfg.id_color_on_plane = "#ffff00"
        host.filtered_df = _table([(1, 0, 5, "A", 1)])
        host.update_display_track_id()
        layer = v.layers["TrackLabels"]
        assert layer.text.size == 14
        colours = {
            row[1]: c
            for row, c in zip(
                layer.data, layer.features["text_color"], strict=True
            )
        }
        assert colours[5.0] == "#ffff00"
    finally:
        v.close()


def test_numbers_in_2d_are_unchanged():
    """In 2D the numbers have (t, y, x) rows, no copies, white colour and size 10."""
    v = _viewer(planes=1)
    try:
        host = Host(v, planes=1)
        df = _table([(1, 0, 0, "A", 1), (2, 1, 0, "A", 2)])
        host.filtered_df = df
        host.update_display_track_id()
        layer = v.layers["TrackLabels"]
        assert np.array_equal(
            layer.data, df[["t", "YMorphology", "XMorphology"]].to_numpy(float)
        )
        assert set(layer.features["text_color"]) == {"#ffffff"}
        assert layer.text.size == 10
    finally:
        v.close()


def test_images_show_only_the_displayed_plane():
    """Number copies do not change any projection mode or the viewer margins."""
    v = _viewer()
    try:
        before = {layer.name: layer.projection_mode for layer in v.layers}
        host = Host(v)
        host.tracks_cfg.id_plane_depth = 3
        host.filtered_df = _table([(1, 0, 5, "A", 1)])
        host.update_display_track_id()
        for layer in v.layers:
            assert layer.projection_mode == before.get(
                layer.name, layer.projection_mode
            )
        assert all(m == 0 for m in v.dims.margin_left)
        assert all(m == 0 for m in v.dims.margin_right)
    finally:
        v.close()


def _loaded_host(planes=10, **options):
    """A viewer and a host with one track point and the given config options, after the first display update."""
    v = _viewer(planes=planes)
    host = Host(v, planes=planes)
    for name, value in options.items():
        setattr(host.tracks_cfg, name, value)
    host.filtered_df = _table([(1, 0, 0 if planes == 1 else 5, "A", 1)])
    host.update_display_track_id()
    return v, host


def test_line_options_reach_the_tracks_layer():
    """Width, past, future and opacity of the config are set on the Tracks layer."""
    v, host = _loaded_host(
        tail_width=4, tail_length=7, head_length=2, opacity=0.5
    )
    try:
        layer = v.layers["Tracks"]
        assert layer.tail_width == 4
        assert layer.tail_length == 7
        assert layer.head_length == 2
        assert layer.opacity == 0.5
    finally:
        v.close()


def test_all_past_shows_the_whole_past():
    """With "All" past the Tracks layer has a tail of 999999 time points."""
    v, host = _loaded_host(tail_all=True)
    try:
        assert v.layers["Tracks"].tail_length == 999999
    finally:
        v.close()


def test_lines_off_hide_the_tail_and_head():
    """With lines off the Tracks layer shows no tail and has a head of 0."""
    v, host = _loaded_host(render_track_lines=False, head_length=2)
    try:
        layer = v.layers["Tracks"]
        assert layer.display_tail is False
        assert layer.head_length == 0
    finally:
        v.close()


def test_show_tracks_saves_its_option(clean_display):
    """The Show Tracks switch saves render_track_lines and restores the default tail when turned back on."""
    v, host = _loaded_host()
    try:
        host.on_toggle_tracks_visible(False)
        assert host.tracks_cfg.render_track_lines is False
        assert clean_display.value("track_display/render_track_lines") in (
            False,
            "false",
        )
        assert v.layers["Tracks"].display_tail is False
        host.on_toggle_tracks_visible(True)
        assert not clean_display.contains("track_display/render_track_lines")
        assert v.layers["Tracks"].tail_length == 5
        assert v.layers["Tracks"].display_tail is True
    finally:
        v.close()


def test_show_ids_saves_its_option(clean_display):
    """The Show IDs switch hides or shows TrackLabels and saves show_track_ids."""
    v, host = _loaded_host()
    try:
        host.on_toggle_tracks_ids(False)
        assert v.layers["TrackLabels"].visible is False
        assert clean_display.contains("track_display/show_track_ids")
        host.on_toggle_tracks_ids(True)
        assert v.layers["TrackLabels"].visible is True
        assert not clean_display.contains("track_display/show_track_ids")
    finally:
        v.close()


def test_apply_track_display_updates_a_loaded_viewer():
    """apply_track_display pushes changed options to the Tracks layer."""
    v, host = _loaded_host()
    try:
        host.tracks_cfg.tail_width = 6
        host.apply_track_display()
        assert v.layers["Tracks"].tail_width == 6
    finally:
        v.close()


def test_2d_with_all_past_keeps_todays_line_settings():
    """In 2D with "All" past the line settings are those of before Module 17."""
    v, host = _loaded_host(planes=1, tail_all=True)
    try:
        layer = v.layers["Tracks"]
        assert layer.tail_length == 999999
        assert layer.head_length == 0
        assert layer.display_tail is True
        assert layer.opacity == 1.0
        assert layer.tail_width == 2
    finally:
        v.close()


def _rows(*tracks):
    """Sorted Tracks data [track_id, t, z, y, x] from (track_id, [(t, z), ...]) pairs."""
    out = [[tid, t, z, 0.0, 0.0] for tid, points in tracks for t, z in points]
    return np.array(sorted(out), dtype=float)


def _alpha_by_track(data, alpha):
    """The set of transparency values of each track id."""
    return {
        int(tid): set(alpha[data[:, 0] == tid].tolist())
        for tid in np.unique(data[:, 0])
    }


_NEAR_NOW = (1, [(t, 10) for t in range(21)])
_PASSED_BY = (2, [(t, 13 if t == 17 else 16) for t in range(21)])
_FAR = (3, [(t, 2) for t in range(21)])


def test_a_track_that_passed_near_the_plane_is_shown():
    """On plane 10 at time 20 with depth 4 and tail 5, a track that was on plane 13 at time 17 is shown; one always on plane 2 is hidden."""
    near_now = (1, [(t, 10) for t in range(21)])
    passed_by = (2, [(t, 13 if t == 17 else 16) for t in range(21)])
    far = (3, [(t, 2) for t in range(21)])
    data = _rows(near_now, passed_by, far)
    alpha = tl.track_line_alpha(data, t=20, plane=10, cfg=TracksViewConfig())
    by_track = {tid: set(alpha[data[:, 0] == tid]) for tid in (1, 2, 3)}
    assert by_track == {1: {1.0}, 2: {1.0}, 3: {0.0}}


def test_a_point_outside_the_time_range_does_not_count():
    """At time 25 (range 20 to 25) the plane-13 point at time 17 no longer shows the passing track."""
    passed_by = (2, [(t, 13 if t == 17 else 16) for t in range(26)])
    data = _rows(passed_by)
    alpha = tl.track_line_alpha(data, t=25, plane=10, cfg=TracksViewConfig())
    assert set(alpha.tolist()) == {0.0}


def test_a_divided_mother_is_judged_by_her_tail():
    """A mother that ended at time 10 on plane 10 is still shown at time 12, through her points at 7 to 10."""
    mother = (1, [(t, 10) for t in range(11)])
    data = _rows(mother)
    alpha = tl.track_line_alpha(data, t=12, plane=10, cfg=TracksViewConfig())
    assert set(alpha.tolist()) == {1.0}


def test_all_past_counts_every_earlier_point():
    """With "All" past, a track that was on plane 10 only at time 0 is shown at time 50 on plane 10."""
    track = (1, [(t, 10 if t == 0 else 20) for t in range(51)])
    data = _rows(track)
    alpha = tl.track_line_alpha(
        data, t=50, plane=10, cfg=TracksViewConfig(tail_all=True)
    )
    assert set(alpha.tolist()) == {1.0}
    limited = tl.track_line_alpha(data, t=50, plane=10, cfg=TracksViewConfig())
    assert set(limited.tolist()) == {0.0}


def test_with_the_limit_off_every_track_is_shown():
    """With the plane limit off every track gets full transparency 1.0."""
    data = _rows(_NEAR_NOW, _PASSED_BY, _FAR)
    alpha = tl.track_line_alpha(
        data,
        t=20,
        plane=10,
        cfg=TracksViewConfig(limit_lines_to_planes=False),
    )
    assert set(alpha.tolist()) == {1.0}


def test_without_a_plane_every_track_is_shown():
    """Without a displayed plane (2D) every track gets 1.0."""
    data = _rows(_NEAR_NOW, _PASSED_BY, _FAR)
    alpha = tl.track_line_alpha(data, t=20, plane=None, cfg=TracksViewConfig())
    assert set(alpha.tolist()) == {1.0}


def test_other_tracks_fade_when_a_cell_is_selected():
    """With track 1 highlighted and both tracks near, track 1 gets 1.0 and track 2 the faded 0.2."""
    data = _rows(_NEAR_NOW, _PASSED_BY)
    alpha = tl.track_line_alpha(
        data, t=20, plane=10, cfg=TracksViewConfig(), highlighted={1}
    )
    assert _alpha_by_track(data, alpha) == {1: {1.0}, 2: {0.2}}


def test_highlighted_tracks_follow_the_depth_rule():
    """A highlighted track far from the displayed plane is hidden, and the near track is faded."""
    data = _rows(_NEAR_NOW, _FAR)
    alpha = tl.track_line_alpha(
        data, t=20, plane=10, cfg=TracksViewConfig(), highlighted={3}
    )
    assert _alpha_by_track(data, alpha) == {1: {0.2}, 3: {0.0}}


def _tree_table():
    """Tree "A" with TrackNumbers 1 to 5 (track ids 11 to 15) and tree "B" with TrackNumber 2 (track id 22)."""
    rows = [(10 + n, 0, 0, "A", n) for n in range(1, 6)] + [(22, 0, 0, "B", 2)]
    return _table(rows)


def test_the_highlight_choices_select_the_right_tracks():
    """Each highlight choice gives the track ids of the cell, its mother, its daughters or its whole tree."""
    df = _tree_table()
    assert tl.highlighted_track_ids(df, "A", 2, "cell") == {12}
    assert tl.highlighted_track_ids(df, "A", 2, "cell_and_mother") == {
        12,
        11,
    }
    assert tl.highlighted_track_ids(df, "A", 2, "cell_and_daughters") == {
        12,
        14,
        15,
    }
    assert tl.highlighted_track_ids(df, "A", 2, "tree") == {
        11,
        12,
        13,
        14,
        15,
    }


def test_no_selection_highlights_nothing():
    """No tree, no table or an unknown TrackNumber highlights no track."""
    df = _tree_table()
    assert tl.highlighted_track_ids(df, None, 2, "cell") == set()
    assert tl.highlighted_track_ids(df, "A", None, "cell") == set()
    assert tl.highlighted_track_ids(None, "A", 2, "cell") == set()
    assert tl.highlighted_track_ids(df, "A", 9, "cell") == set()
    assert tl.highlighted_track_ids(df, "C", 2, "tree") == set()


def _plane_tracks_host(v, planes=10):
    """A host showing track 1 on plane 2 and track 2 on plane 9, at every time point of the viewer."""
    host = Host(v, planes=planes)
    rows = [(1, t, 2, "A", 1) for t in range(30)]
    rows += [(2, t, 9, "A", 2) for t in range(30)]
    host.filtered_df = _table(rows)
    host.update_display_track_id()
    return host


def _alpha_of(layer, track_id):
    """The transparency values of one track on the Tracks layer."""
    return layer.track_colors[layer.data[:, 0] == track_id, 3]


def _base_alpha_of(layer, track_id):
    """The transparency values napari gave one track before any fading."""
    base = layer.metadata["base_track_colors"]
    return base[layer.data[:, 0] == track_id, 3]


def test_hidden_tracks_get_no_colour_on_the_layer():
    """At plane 9 the plane-2 track has transparency 0 and the plane-9 track its own; at plane 2 it is the reverse."""
    v = _viewer()
    try:
        v.dims.set_current_step(0, 15)
        v.dims.set_current_step(1, 9)
        _plane_tracks_host(v)
        layer = v.layers["Tracks"]
        assert np.all(_alpha_of(layer, 1) == 0)
        assert np.array_equal(_alpha_of(layer, 2), _base_alpha_of(layer, 2))
        assert np.all(_base_alpha_of(layer, 2) > 0)
        v.dims.set_current_step(1, 2)
        assert np.all(_alpha_of(layer, 2) == 0)
        assert np.array_equal(_alpha_of(layer, 1), _base_alpha_of(layer, 1))
    finally:
        v.close()


def test_the_time_step_updates_the_lines():
    """Moving from time 20 to time 25 on plane 10 hides the track that passed plane 13 at time 17."""
    v = _viewer(planes=20)
    try:
        host = Host(v, planes=20)
        rows = [(1, t, 10, "A", 1) for t in range(30)]
        rows += [(2, t, 13 if t == 17 else 16, "A", 2) for t in range(30)]
        host.filtered_df = _table(rows)
        v.dims.set_current_step(1, 10)
        v.dims.set_current_step(0, 20)
        host.update_display_track_id()
        layer = v.layers["Tracks"]
        assert np.all(_alpha_of(layer, 2) > 0)
        v.dims.set_current_step(0, 25)
        assert np.all(_alpha_of(layer, 2) == 0)
        assert np.all(_alpha_of(layer, 1) > 0)
    finally:
        v.close()


def test_the_plane_listener_is_connected_once(monkeypatch):
    """Three data updates keep one listener per viewer, and one plane step refreshes the lines once."""
    import gc

    v = _viewer()
    try:
        v.dims.set_current_step(1, 5)
        host = _plane_tracks_host(v)
        host.update_display_track_id()
        host.update_display_track_id()
        assert list(host._track_step_viewers) == [id(v)]
        calls = []
        monkeypatch.setattr(
            host, "_refresh_track_lines_for_viewer", calls.append
        )
        gc.collect()
        v.dims.set_current_step(1, 6)
        assert calls == [v]
    finally:
        v.close()


def test_a_new_colour_map_keeps_the_plane_limit():
    """Choosing another colour map in napari takes its colours as the new base and still hides far tracks."""
    v = _viewer()
    try:
        v.dims.set_current_step(1, 9)
        _plane_tracks_host(v)
        layer = v.layers["Tracks"]
        before = layer.metadata["base_track_colors"].copy()
        layer.colormap = "viridis"
        after = layer.metadata["base_track_colors"]
        assert not np.array_equal(before, after)
        assert np.all(_alpha_of(layer, 1) == 0)
        assert np.array_equal(
            layer.track_colors[layer.data[:, 0] == 2],
            after[layer.data[:, 0] == 2],
        )
    finally:
        v.close()


def test_selecting_a_cell_in_the_window_refreshes_the_lines(monkeypatch):
    """Setting the window's ident and current_TrackNumber_plot refreshes the track lines once each and keeps the values."""
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    try:
        calls = []
        monkeypatch.setattr(
            window, "refresh_track_lines", lambda: calls.append(1)
        )
        window.ident = "A"
        window.current_TrackNumber_plot = 2
        assert len(calls) == 2
        assert window.ident == "A"
        assert window.current_TrackNumber_plot == 2
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


def test_2d_lines_are_faded_only_by_the_selection():
    """In 2D the lines keep napari's colours without a selection, and a selection fades the other tracks."""
    v = _viewer(planes=1)
    try:
        host = Host(v, planes=1)
        rows = [(1, t, 0, "A", 1) for t in range(30)]
        rows += [(2, t, 0, "A", 2) for t in range(30)]
        host.filtered_df = _table(rows)
        host.update_display_track_id()
        layer = v.layers["Tracks"]
        base = layer.metadata["base_track_colors"]
        assert np.array_equal(layer.track_colors, base)
        host.ident = "A"
        host.current_TrackNumber_plot = 1
        host.refresh_track_lines()
        assert np.array_equal(_alpha_of(layer, 1), _base_alpha_of(layer, 1))
        assert np.allclose(_alpha_of(layer, 2), 0.2 * _base_alpha_of(layer, 2))
    finally:
        v.close()


def test_updating_3d_labels_gives_no_encoding_warning():
    """Adding, clearing and adding again 3D track numbers with depth 1 gives no napari RuntimeWarning, and the colours stay white on the plane and grey around it."""
    import warnings

    v = _viewer()
    try:
        host = Host(v)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            host.filtered_df = _table([(1, 0, 5, "A", 1)])
            host.update_display_track_id()
            host._update_track_label_layer(v, host.filtered_df.iloc[0:0])
            host.filtered_df = _table([(1, 0, 5, "A", 1), (2, 1, 3, "A", 2)])
            host.update_display_track_id()
        runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime == []
        layer = v.layers["TrackLabels"]
        colours = np.asarray(layer.text.color._values)
        white = np.array([1.0, 1.0, 1.0, 1.0])
        grey = np.array([128 / 255, 128 / 255, 128 / 255, 1.0])
        on_plane = np.asarray(layer.features["text_color"]) == "#ffffff"
        assert on_plane.sum() == 2 and (~on_plane).sum() == 4
        assert np.allclose(colours[on_plane], white)
        assert np.allclose(colours[~on_plane], grey, atol=1e-3)
    finally:
        v.close()


def test_a_new_color_by_choice_is_taken_as_the_base():
    """After the user picks another "color by" in napari, the next plane step fades napari's new colours, not the old ones."""
    v = _viewer()
    try:
        v.dims.set_current_step(1, 9)
        _plane_tracks_host(v)
        layer = v.layers["Tracks"]
        old_base = layer.metadata["base_track_colors"].copy()
        layer.features = {"speed": np.arange(len(layer.data), dtype=float)}
        layer.color_by = "speed"
        expected = layer.track_colors.copy()
        assert not np.array_equal(expected, old_base)
        v.dims.set_current_step(1, 8)
        assert layer.metadata["base_color_by"] == "speed"
        assert np.array_equal(layer.metadata["base_track_colors"], expected)
        near = layer.data[:, 0] == 2
        assert np.array_equal(layer.track_colors[near], expected[near])
        assert np.all(_alpha_of(layer, 1) == 0)
    finally:
        v.close()


def test_a_failing_line_refresh_does_not_break_selection(monkeypatch, caplog):
    """If refreshing the track lines fails, setting the window's ident still stores the value and the error is logged."""
    from SECQUOIA.gui.main_window import main_window as mw_module

    window = mw_module.MainWindow()
    window.create_napari_viewers()
    try:

        def _fail():
            """A refresh that always fails."""
            raise RuntimeError("refresh failed")

        monkeypatch.setattr(window, "refresh_track_lines", _fail)
        with caplog.at_level(logging.ERROR, logger=mw_module.LOG.name):
            window.ident = "B"
            window.current_TrackNumber_plot = 3
        assert window.ident == "B"
        assert window.current_TrackNumber_plot == 3
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 2
        assert errors[0].exc_info is not None
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


# --- Task 5: the "Track display" window and its menu entry -----------------


def _dialog(host):
    """The Track display window of a host."""
    from SECQUOIA.gui.dialogs.track_display_dialog import TrackDisplayDialog

    return TrackDisplayDialog(host)


def test_the_window_shows_the_current_options(qapp):
    """The window starts with the options of the main window's config."""
    v = _viewer()
    try:
        host = Host(v)
        host.tracks_cfg.line_plane_depth = 6
        host.tracks_cfg.highlight = "tree"
        dlg = _dialog(host)
        assert dlg.line_depth.value() == 6
        assert dlg.highlight_combo.currentData() == "tree"
        assert dlg.windowTitle() == "Track display"
    finally:
        v.close()


def test_a_change_is_saved_and_applied_at_once(clean_display, qapp):
    """Changing the line width saves it, stores it in the config and sets the Tracks layer."""
    v, host = _loaded_host()
    try:
        dlg = _dialog(host)
        dlg.line_width.setValue(5)
        assert host.tracks_cfg.tail_width == 5
        assert clean_display.value("track_display/tail_width", type=int) == 5
        assert v.layers["Tracks"].tail_width == 5
    finally:
        v.close()


def test_all_disables_the_number_of_time_points(qapp):
    """Checking All past disables the past spin box and sets tail_all."""
    v = _viewer()
    try:
        host = Host(v)
        dlg = _dialog(host)
        assert dlg.tail_spin.isEnabled()
        dlg.tail_all.setChecked(True)
        assert not dlg.tail_spin.isEnabled()
        assert host.tracks_cfg.tail_all is True
        dlg.head_all.setChecked(True)
        assert not dlg.head_spin.isEnabled()
        assert host.tracks_cfg.head_all is True
    finally:
        v.close()


def test_a_colour_is_saved_and_shown_on_the_numbers(clean_display, qapp):
    """A colour set in the window is saved and drawn on the number of the cell's own plane."""
    v, host = _loaded_host()
    try:
        dlg = _dialog(host)
        dlg.set_color("id_color_on_plane", "#ff0000")
        assert (
            clean_display.value("track_display/id_color_on_plane") == "#ff0000"
        )
        layer = v.layers["TrackLabels"]
        colors = {
            row[1]: c
            for row, c in zip(
                layer.data, layer.features["text_color"], strict=True
            )
        }
        assert colors[5.0] == "#ff0000"
    finally:
        v.close()


def test_reset_to_defaults_removes_the_saved_options(clean_display, qapp):
    """Reset to defaults clears the store, refills the widgets and restores the layer's tail."""
    v, host = _loaded_host()
    try:
        dlg = _dialog(host)
        dlg.line_width.setValue(5)
        dlg.tail_spin.setValue(9)
        assert v.layers["Tracks"].tail_length == 9
        dlg.reset_to_defaults()
        assert clean_display.allKeys() == []
        assert dlg.line_width.value() == 2
        assert dlg.tail_spin.value() == 5
        assert v.layers["Tracks"].tail_length == 5
        assert host.tracks_cfg == TracksViewConfig()
    finally:
        v.close()


def test_the_3d_rows_are_hidden_in_2d(qapp):
    """The depth, off-plane colour and line-limit rows show in 3D only."""
    names = ("id_depth", "color_off_button", "limit_lines", "line_depth")
    for planes, expected in ((1, False), (10, True)):
        v = _viewer(planes=planes)
        try:
            dlg = _dialog(Host(v, planes=planes))
            dlg.show()
            for name in names:
                assert getattr(dlg, name).isVisible() is expected, (
                    planes,
                    name,
                )
            dlg.close()
        finally:
            v.close()


def test_the_depth_limits_follow_the_number_of_planes(qapp):
    """Both depth boxes go from 0 to the number of planes, also after another experiment is opened."""
    from SECQUOIA.gui.dialogs.track_display_dialog import (
        open_track_display_dialog,
    )

    v = _viewer()
    try:
        host = Host(v, planes=10)
        dlg = open_track_display_dialog(host)
        assert dlg.id_depth.maximum() == 10
        assert dlg.line_depth.maximum() == 10
        assert dlg.id_depth.minimum() == 0 and dlg.line_depth.minimum() == 0
        host.z_values = list(range(1, 26))
        assert open_track_display_dialog(host) is dlg
        assert dlg.id_depth.maximum() == 25
        assert dlg.line_depth.maximum() == 25
        dlg.close()
    finally:
        v.close()


def test_a_saved_depth_larger_than_the_stack_is_kept(clean_display, qapp):
    """A saved line depth above the box's maximum survives a change of another box."""
    v, host = _loaded_host(planes=10, line_plane_depth=30)
    try:
        tl.save_track_display(host.tracks_cfg)
        dlg = _dialog(host)
        assert dlg.line_depth.value() == 10
        dlg.line_width.setValue(5)
        assert host.tracks_cfg.line_plane_depth == 30
        assert (
            clean_display.value("track_display/line_plane_depth", type=int)
            == 30
        )
    finally:
        v.close()


def test_changing_options_without_data_does_not_fail(qapp):
    """Changing every widget once with no track table and a placeholder layer raises nothing."""
    v = _viewer()
    try:
        host = Host(v)
        dlg = _dialog(host)
        dlg.ids_shown.setChecked(False)
        dlg.id_size.setValue(12)
        dlg.id_depth.setValue(2)
        dlg.set_color("id_color_on_plane", "#00ff00")
        dlg.set_color("id_color_off_plane", "#0000ff")
        dlg.lines_shown.setChecked(False)
        dlg.limit_lines.setChecked(False)
        dlg.line_depth.setValue(3)
        dlg.tail_spin.setValue(7)
        dlg.tail_all.setChecked(True)
        dlg.head_spin.setValue(2)
        dlg.head_all.setChecked(True)
        dlg.line_width.setValue(4)
        dlg.line_opacity.setValue(0.5)
        dlg.highlight_combo.setCurrentIndex(3)
        dlg.faded_opacity.setValue(0.5)
        dlg.reset_to_defaults()
    finally:
        v.close()


def test_the_menu_opens_the_window(qapp):
    """View > Tracking has Track display... right after Show IDs; it opens the window and reuses it."""
    from SECQUOIA.gui.dialogs.track_display_dialog import TrackDisplayDialog
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    try:
        action = next(
            a
            for a in window.findChildren(type(window.action_tracks_ids))
            if a.text() == "Track display…"
        )
        tracking = next(
            w
            for w in action.associatedObjects()
            if hasattr(w, "actions") and w.title() == "Tracking"
        )
        texts = [a.text() for a in tracking.actions()]
        i = next(n for n, t in enumerate(texts) if t.startswith("Show IDs"))
        assert texts[i + 1] == "Track display…"
        action.trigger()
        dlg = window._track_display_dialog
        assert isinstance(dlg, TrackDisplayDialog)
        action.trigger()
        assert window._track_display_dialog is dlg
        dlg.close()
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


def test_the_window_and_the_show_tracks_menu_agree(qapp):
    """Unchecking Show track lines in the window unchecks the Show Tracks action, and the reverse."""
    from SECQUOIA.gui.dialogs.track_display_dialog import TrackDisplayDialog
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    try:
        dlg = TrackDisplayDialog(window)
        window.action_tracks_visible.setChecked(True)
        dlg.lines_shown.setChecked(True)
        assert window.action_tracks_visible.isChecked()
        dlg.lines_shown.setChecked(False)
        assert not window.action_tracks_visible.isChecked()
        window.action_tracks_visible.setChecked(True)
        assert dlg.lines_shown.isChecked()
        window.action_tracks_visible.setChecked(False)
        assert not dlg.lines_shown.isChecked()
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


def test_a_line_only_change_does_not_rebuild_the_numbers(monkeypatch, qapp):
    """A line width change in the window leaves the number copies alone, while a number depth change rebuilds them once per viewer."""
    v, host = _loaded_host()
    try:
        dlg = _dialog(host)
        calls = []
        monkeypatch.setattr(
            host,
            "_update_track_label_layer",
            lambda viewer, df: calls.append(viewer),
        )
        dlg.line_width.setValue(5)
        dlg.tail_spin.setValue(8)
        dlg.highlight_combo.setCurrentIndex(3)
        assert calls == []
        assert v.layers["Tracks"].tail_width == 5
        dlg.id_depth.setValue(2)
        assert calls == [v]
    finally:
        v.close()


def test_a_number_size_change_does_not_rebuild_the_numbers(monkeypatch, qapp):
    """A number size change in the window sets the TrackLabels text size and saves it, without rebuilding the number copies."""
    v, host = _loaded_host()
    try:
        dlg = _dialog(host)
        calls = []
        monkeypatch.setattr(
            host,
            "_update_track_label_layer",
            lambda viewer, df: calls.append(viewer),
        )
        dlg.id_size.setValue(14)
        assert calls == []
        assert v.layers["TrackLabels"].text.size == 14
        assert host.tracks_cfg.id_font_size == 14
    finally:
        v.close()


def test_unchecking_lines_saves_it_when_the_menu_is_already_off(
    clean_display, qapp
):
    """With no past and no future the Show Tracks menu is off; unchecking Show track lines in the window still saves render_track_lines=false."""
    from SECQUOIA.gui.dialogs.track_display_dialog import TrackDisplayDialog
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    try:
        dlg = TrackDisplayDialog(window)
        dlg.tail_spin.setValue(0)
        dlg.head_spin.setValue(0)
        assert not window.action_tracks_visible.isChecked()
        assert dlg.lines_shown.isChecked()
        dlg.lines_shown.setChecked(False)
        assert window.tracks_cfg.render_track_lines is False
        assert clean_display.value("track_display/render_track_lines") in (
            False,
            "false",
        )
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


def test_unchecking_numbers_saves_it_when_the_menu_is_already_off(
    clean_display, qapp
):
    """With the Show IDs menu already off, unchecking Show track numbers in the window still saves show_track_ids=false."""
    from SECQUOIA.gui.dialogs.track_display_dialog import TrackDisplayDialog
    from SECQUOIA.gui.main_window.main_window import MainWindow

    window = MainWindow()
    window.create_napari_viewers()
    try:
        dlg = TrackDisplayDialog(window)
        window.action_tracks_ids.blockSignals(True)
        window.action_tracks_ids.setChecked(False)
        window.action_tracks_ids.blockSignals(False)
        assert dlg.ids_shown.isChecked()
        dlg.ids_shown.setChecked(False)
        assert window.tracks_cfg.show_track_ids is False
        assert clean_display.value("track_display/show_track_ids") in (
            False,
            "false",
        )
    finally:
        for viewer in (window.viewer_1, window.viewer_2):
            viewer.close()
        window.deleteLater()


def test_the_depth_limits_are_refreshed_when_the_window_is_activated(qapp):
    """An open window takes the new number of planes when it is shown again or activated."""
    from qtpy.QtCore import QEvent
    from qtpy.QtWidgets import QApplication

    v = _viewer()
    try:
        host = Host(v, planes=10)
        dlg = _dialog(host)
        dlg.show()
        assert dlg.line_depth.maximum() == 10
        host.z_values = list(range(1, 26))
        QApplication.sendEvent(dlg, QEvent(QEvent.WindowActivate))
        assert dlg.id_depth.maximum() == 25
        assert dlg.line_depth.maximum() == 25
        dlg.hide()
        host.z_values = list(range(1, 31))
        dlg.show()
        assert dlg.line_depth.maximum() == 30
        dlg.close()
    finally:
        v.close()
