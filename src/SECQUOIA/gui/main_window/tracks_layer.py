"""The napari 'Tracks' layer for MainWindow: the tracking toolbar, the tracks/track-ID
menu toggles, and syncing the Tracks + TrackLabels layers from filtered_df.

3D update (Module 8): tracks are drawn in 4D (t, z, y, x). napari lines layers up on their
last axes, so (track_id, t, y, x) tracks in a (t, z, y, x) viewer would put time
on the plane axis. Each track point therefore gets a plane coordinate: the
ZMorphology column, or else the 0-based plane of ZIndex (plane 0 when unknown).
A napari layer keeps its number of dimensions, so a Tracks or TrackLabels layer
of the wrong size is replaced. With 2D data nothing changes. napari's Tracks
layer draws track lines on every plane in 2D display (it ignores the
non-displayed z), while the track ID labels sit in their own plane; in the 3D
view (Ctrl+Y) tracks are at their true place.

3D update (Module 16): the division button's tooltip names the current key.

3D update (Module 17): the track display options are read, saved and reset in the
user's settings (``load_track_display``, ``save_track_display``,
``reset_track_display``, group ``track_display``, only options that differ from
the default); ``napari_tail`` and ``napari_head`` give napari's tail and head
length ("All" is 999999 time points). Track numbers are copied onto nearby planes
(``track_label_copies``) with a colour feature: one colour on the cell's own plane,
another on the planes around it. The line options (width, past, future, opacity, lines
on or off) are sent to the Tracks layer by ``_apply_line_options`` and
``apply_track_display`` (with ``labels=False`` the number copies are not rebuilt, so a
line-only change stays quick; ``apply_track_label_size`` changes only the number size);
the "Show Tracks" and "Show IDs" switches save their option;
the old backup of the line settings (``_backup_line_render_state``,
``_restore_line_render_state``) is removed. Each line point is drawn normally, faded or
hidden (``track_line_alpha``): with the line limit on, a track is shown only if it passed
within the line depth of the displayed plane in the shown time range; when a cell is
selected, the tracks of ``highlighted_track_ids`` keep their colour and the other shown
tracks fade (highlighted tracks follow the same depth rule). ``refresh_track_lines``
applies this through ``Tracks.track_colors`` (napari's colours, kept in
``metadata["base_track_colors"]`` after each data or colour-map change, with their
transparency multiplied); it runs again when the plane or time point changes (one
listener per viewer, ``_connect_track_step``) and when the selection changes.
"""

import contextlib
import logging
from collections.abc import Collection
from functools import partial

import numpy as np
import pandas as pd
import qtawesome as qta
from qtpy.QtCore import QSignalBlocker, Qt
from qtpy.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

from SECQUOIA.config import STYLE, TOOLTIPSTEXT, TracksViewConfig
from SECQUOIA.core import zstack
from SECQUOIA.core.tracking import (
    on_division_clicked,
    on_new_id_clicked,
    # on_redo_tracking_clicked, # TODO: tracking undo/redo hidden until further testing
    on_remove_division_clicked,
    on_split_tree,
    # on_undo_tracking_clicked, # TODO: tracking undo/redo hidden until further testing
)
from SECQUOIA.gui.dialogs.track_fuse_dialog import open_track_fuse_window
from SECQUOIA.gui.lineage_tree.lineage_geometry import left, parent, right
from SECQUOIA.gui.loading import experiment_paths
from SECQUOIA.gui.main_window.shortcuts import fill_keys, load_user_keys

LOG = logging.getLogger(__name__)

TRACK_DISPLAY_GROUP = "track_display"
TRACK_DISPLAY_OPTIONS: tuple[str, ...] = (
    "show_track_ids",
    "id_font_size",
    "id_plane_depth",
    "id_color_on_plane",
    "id_color_off_plane",
    "render_track_lines",
    "limit_lines_to_planes",
    "line_plane_depth",
    "tail_length",
    "tail_all",
    "head_length",
    "head_all",
    "tail_width",
    "opacity",
    "highlight",
    "faded_track_opacity",
)
HIGHLIGHT_CHOICES = ("cell", "cell_and_mother", "cell_and_daughters", "tree")
ALL_TIME_POINTS = 999999


def _read_option(raw, default, name: str):
    """Convert a saved value to the type of ``default``; raise ValueError if it cannot."""
    if isinstance(default, bool):
        text = str(raw).strip().lower()
        if text not in ("true", "false"):
            raise ValueError(f"{name}: {raw!r} is not true or false")
        return text == "true"
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    value = str(raw)
    if name == "highlight" and value not in HIGHLIGHT_CHOICES:
        raise ValueError(
            f"{name}: {value!r} is not one of {HIGHLIGHT_CHOICES}"
        )
    return value


def load_track_display() -> TracksViewConfig:
    """Return the track display options saved by the user (defaults for the rest)."""
    store = experiment_paths._settings()
    cfg = TracksViewConfig()
    for name in TRACK_DISPLAY_OPTIONS:
        key = f"{TRACK_DISPLAY_GROUP}/{name}"
        if not store.contains(key):
            continue
        default = getattr(cfg, name)
        raw = store.value(key)
        try:
            setattr(cfg, name, _read_option(raw, default, name))
        except (TypeError, ValueError):
            LOG.warning(
                "Saved track display option %s=%r cannot be read; using the default %r.",
                name,
                raw,
                default,
            )
    return cfg


def save_track_display(cfg: TracksViewConfig) -> None:
    """Save the options that differ from the defaults; remove the others."""
    store = experiment_paths._settings()
    defaults = TracksViewConfig()
    for name in TRACK_DISPLAY_OPTIONS:
        key = f"{TRACK_DISPLAY_GROUP}/{name}"
        value = getattr(cfg, name)
        if value == getattr(defaults, name):
            store.remove(key)
        else:
            store.setValue(key, value)
    store.sync()


def reset_track_display() -> None:
    """Remove every saved track display option."""
    store = experiment_paths._settings()
    store.remove(TRACK_DISPLAY_GROUP)
    store.sync()


def track_label_copies(
    points: np.ndarray, depth: int, n_planes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy track-number points onto the planes around their own.

    `points` are (N, 4) rows (t, z, y, x). Each point comes first as it is, then its
    copies at z - 1, z + 1, z - 2, z + 2, ... up to `depth`, keeping only planes 0 to
    `n_planes` - 1. Returns (data, source_rows, on_plane): `source_rows` is the input
    row of each output row and `on_plane` is True for the originals. For (N, 3)
    points (2D) or a depth of 0 the points are returned unchanged.
    """
    n = len(points)
    if points.ndim != 2 or points.shape[1] != 4 or depth <= 0 or n == 0:
        return points, np.arange(n), np.ones(n, dtype=bool)
    offsets = [0]
    for k in range(1, int(depth) + 1):
        offsets += [-k, k]
    blocks, rows, flags = [], [], []
    for off in offsets:
        z = points[:, 1] + off
        keep = (z >= 0) & (z <= n_planes - 1)
        block = points[keep].copy()
        block[:, 1] = z[keep]
        blocks.append(block)
        rows.append(np.flatnonzero(keep))
        flags.append(np.full(int(keep.sum()), off == 0))
    return (
        np.concatenate(blocks),
        np.concatenate(rows),
        np.concatenate(flags),
    )


def napari_tail(cfg: TracksViewConfig) -> int:
    """Return napari's tail length: all time points, or ``cfg.tail_length``."""
    return ALL_TIME_POINTS if cfg.tail_all else cfg.tail_length


def napari_head(cfg: TracksViewConfig) -> int:
    """Return napari's head length: all time points, or ``cfg.head_length``."""
    return ALL_TIME_POINTS if cfg.head_all else cfg.head_length


def track_line_alpha(
    data: np.ndarray,
    t: float,
    plane: float | None,
    cfg: TracksViewConfig,
    highlighted: Collection[int] = (),
) -> np.ndarray:
    """How visible each line point is: 1.0 shown, ``cfg.faded_track_opacity`` faded, 0.0 hidden.

    `data` is napari's sorted Tracks data, rows [track_id, t, (z,) y, x]. With the line
    limit on, a `plane` and a plane column, a track is shown only if one of its points
    between ``t - tail`` and ``t + head`` lies within ``cfg.line_plane_depth`` planes of
    `plane`; otherwise every track is shown. When `highlighted` track ids are given, the
    other shown tracks are faded. Hidden tracks stay hidden, highlighted or not.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    if n == 0:
        return np.ones(0, dtype=float)
    ids = data[:, 0]
    shown = np.ones(n, dtype=bool)
    if plane is not None and data.shape[1] == 5 and cfg.limit_lines_to_planes:
        times = data[:, 1]
        in_range = (times >= t - napari_tail(cfg)) & (
            times <= t + napari_head(cfg)
        )
        near = in_range & (np.abs(data[:, 2] - plane) <= cfg.line_plane_depth)
        shown = np.isin(ids, np.unique(ids[near]))
    if len(highlighted) > 0:
        marked = np.isin(ids, np.asarray(list(highlighted), dtype=float))
        alpha = np.where(marked, 1.0, float(cfg.faded_track_opacity))
    else:
        alpha = np.ones(n, dtype=float)
    alpha[~shown] = 0.0
    return alpha


def highlighted_track_ids(
    df: pd.DataFrame | None, ident, track_number, mode: str
) -> set[int]:
    """Track ids of the selected cell and, by `mode`, its mother, daughters or tree.

    `ident` is the selected tree (column Identification, compared as text) and
    `track_number` the cell in it (column TrackNumber, compared as an integer). `mode`
    is one of ``HIGHLIGHT_CHOICES``. Gives an empty set when there is no table or
    selection, or when the selected cell is not in the table.
    """
    if df is None or ident is None or track_number is None:
        return set()
    if not {"Identification", "TrackNumber", "track_id"} <= set(df.columns):
        return set()
    try:
        n = int(track_number)
    except (TypeError, ValueError):
        return set()
    rows = df.loc[df["Identification"].astype(str) == str(ident)]
    numbers = pd.to_numeric(rows["TrackNumber"], errors="coerce")
    if not (numbers == n).any():
        return set()
    if mode == "cell_and_mother":
        rows = rows.loc[numbers.isin([n, parent(n)])]
    elif mode == "cell_and_daughters":
        rows = rows.loc[numbers.isin([n, left(n), right(n)])]
    elif mode != "tree":
        rows = rows.loc[numbers == n]
    ids = pd.to_numeric(rows["track_id"], errors="coerce").dropna()
    return {int(i) for i in ids.unique()}


class TracksLayer:
    """Tracking toolbar and the napari Tracks/TrackLabels layer sync."""

    def _toggle_tracking(self, checked: bool | None = None) -> None:
        """Show or hide the tracking bar, building it on first use."""
        if not hasattr(self, "tracking_bar_container"):
            self.tracking_bar_container = self._build_tracking_bar()
            try:
                self.layout2.insertWidget(1, self.tracking_bar_container)
            except (RuntimeError, AttributeError, TypeError):
                self.layout2.addWidget(self.tracking_bar_container)

        if checked is None:
            desired = bool(self.tracking_bar_container.isVisible())
        else:
            desired = bool(checked)

        self.tracking_bar_container.setVisible(desired)

        if hasattr(self, "action_tracking_bar"):
            with QSignalBlocker(self.action_tracking_bar):
                self.action_tracking_bar.setChecked(desired)

    def _build_tracking_bar(self) -> QWidget:
        """Create the tracking toolbar."""
        container = QWidget()
        container.setObjectName("tracking_bar")
        container.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        h = QHBoxLayout(container)
        h.setContentsMargins(4, 4, 4, 4)
        h.setSpacing(6)

        def _mk_btn(text: str) -> QPushButton:
            """Create a tracking toolbar button."""
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setMinimumHeight(24)
            b.setMinimumWidth(40)
            b.setStyleSheet(f"""
                QPushButton {{
                    padding: 2px 10px;
                    border-radius: 6px;
                    background: #2b2b2b;
                    color: #e6e6e6;
                    border: 1px solid #444;
                    font-size: {STYLE.FONT_SIZE}px;
                }}
                QPushButton:hover {{ background: #3a3a3a; }}
                QPushButton:pressed {{ background: #1f1f1f; }}
                """)
            return b

        def _mk_icon_btn(icon_name: str) -> QPushButton:
            """Create a compact, icon-only tracking toolbar button."""
            b = QPushButton()
            b.setIcon(qta.icon(icon_name, color="white"))
            b.setFocusPolicy(Qt.NoFocus)
            b.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            b.setFixedSize(32, 24)
            b.setStyleSheet("""
                QPushButton {
                    padding: 2px;
                    border-radius: 6px;
                    background: #2b2b2b;
                    border: 1px solid #444;
                }
                QPushButton:hover { background: #3a3a3a; }
                QPushButton:pressed { background: #1f1f1f; }
                """)
            return b

        btn_new_id = _mk_btn("New ID")
        btn_div = _mk_btn("Division")
        btn_remove = _mk_btn("Remove Division")
        btn_split = _mk_btn("Split Tree")
        btn_fuse = _mk_btn("Fuse Tree")
        # TODO: Undo/Redo for tracking edits — hidden for now, will be tested
        # further before it is added back to the tracking bar.
        # btn_undo_track = _mk_icon_btn("fa5s.undo")
        # btn_redo_track = _mk_icon_btn("fa5s.redo")

        # Wire signals
        btn_new_id.clicked.connect(partial(on_new_id_clicked, self))
        btn_div.clicked.connect(partial(on_division_clicked, self))
        btn_remove.clicked.connect(partial(on_remove_division_clicked, self))
        btn_split.clicked.connect(partial(on_split_tree, self))
        btn_fuse.clicked.connect(partial(open_track_fuse_window, self))
        # btn_undo_track.clicked.connect(partial(on_undo_tracking_clicked, self))
        # btn_redo_track.clicked.connect(partial(on_redo_tracking_clicked, self))

        btn_new_id.setToolTip(TOOLTIPSTEXT.NEW_ID)
        btn_div.setToolTip(
            fill_keys(
                TOOLTIPSTEXT.DIVISION,
                getattr(self, "_shortcut_keys", None) or load_user_keys(),
            )
        )
        btn_remove.setToolTip(TOOLTIPSTEXT.REMOVE_DIVISION)
        btn_split.setToolTip(TOOLTIPSTEXT.SPLIT_TREE)
        btn_fuse.setToolTip(TOOLTIPSTEXT.FUSE_TREE)
        # btn_undo_track.setToolTip(TOOLTIPSTEXT.UNDO_TRACKING)
        # btn_redo_track.setToolTip(TOOLTIPSTEXT.REDO_TRACKING)

        h.addWidget(btn_new_id, 1)
        h.addWidget(btn_div, 1)
        h.addWidget(btn_remove, 1)
        h.addWidget(btn_split, 1)
        h.addWidget(btn_fuse, 1)
        # h.addWidget(btn_undo_track, 0)
        # h.addWidget(btn_redo_track, 0)
        container.setVisible(False)

        self._tracking_edit_buttons = (
            btn_div,
            btn_remove,
            btn_split,
            btn_fuse,
        )
        self._tracking_edit_button_tooltips = {
            btn_div: TOOLTIPSTEXT.DIVISION,
            btn_remove: TOOLTIPSTEXT.REMOVE_DIVISION,
            btn_split: TOOLTIPSTEXT.SPLIT_TREE,
            btn_fuse: TOOLTIPSTEXT.FUSE_TREE,
        }
        self.refresh_tracking_button_states()

        return container

    def refresh_tracking_button_states(self) -> None:
        """Grey out lineage-editing buttons when the current position has no tracking data yet."""
        buttons = getattr(self, "_tracking_edit_buttons", None)
        if not buttons:
            return

        df = getattr(self, "filtered_df", None)
        has_idents = (
            isinstance(df, pd.DataFrame)
            and not df.empty
            and "Identification" in df.columns
            and not df["Identification"].dropna().empty
        )
        disabled_tip = (
            "This position has no tracking data yet — create one first "
            "via Tracking bar → New ID."
        )
        tooltips = getattr(self, "_tracking_edit_button_tooltips", {})
        keys = getattr(self, "_shortcut_keys", None) or load_user_keys()

        for btn in buttons:
            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                btn.setEnabled(has_idents)
                btn.setToolTip(
                    fill_keys(tooltips.get(btn, ""), keys)
                    if has_idents
                    else disabled_tip
                )

    def _foreach_tracks_layer(self):
        """Yield the tracks layer for each fluorescence viewer."""
        for viewer in getattr(self, "viewer_fluorescence", []):
            layer = self._ensure_tracks_layer(viewer)
            if layer is not None:
                yield layer

    def _sync_tracks_menu_state(self) -> None:
        """Synchronize the 'View → Tracks' menu checkboxes with the actual layer state."""
        if not hasattr(self, "action_tracks_visible") or not hasattr(
            self, "action_tracks_ids"
        ):
            return

        layers = list(self._foreach_tracks_layer())
        if not layers:
            with QSignalBlocker(self.action_tracks_visible):
                self.action_tracks_visible.setChecked(False)
            with QSignalBlocker(self.action_tracks_ids):
                self.action_tracks_ids.setChecked(False)
            return

        any_lines = any(
            (
                getattr(layer, "display_tail", False)
                and getattr(layer, "tail_length", 0) > 0
            )
            or (getattr(layer, "head_length", 0) > 0)
            for layer in layers
        )

        any_ids = any(
            "TrackLabels" in viewer.layers
            and viewer.layers["TrackLabels"].visible
            for viewer in getattr(self, "viewer_fluorescence", [])
        )

        with QSignalBlocker(self.action_tracks_visible):
            self.action_tracks_visible.setChecked(bool(any_lines))
        with QSignalBlocker(self.action_tracks_ids):
            self.action_tracks_ids.setChecked(bool(any_ids))
        if hasattr(self, "action_tracking_bar") and hasattr(
            self, "tracking_bar_container"
        ):
            with QSignalBlocker(self.action_tracking_bar):
                self.action_tracking_bar.setChecked(
                    bool(self.tracking_bar_container.isVisible())
                )

    def _apply_line_options(self, layer, cfg: TracksViewConfig) -> None:
        """Set the line width, opacity, past and future of a Tracks layer from cfg."""
        layer.tail_width = cfg.tail_width
        layer.opacity = cfg.opacity
        if cfg.render_track_lines:
            layer.display_tail = cfg.show_track_tail
            layer.tail_length = napari_tail(cfg)
            layer.head_length = napari_head(cfg)
        else:
            layer.display_tail = False
            layer.head_length = 0

    def apply_track_display(self, labels: bool = True) -> None:
        """Apply the current track display options to every viewer at once.

        With ``labels`` False the track number copies are not rebuilt (only the
        line options, the visibility of the numbers and the line fading are
        applied): rebuilding them takes seconds with large tables, and only the
        number depth and the two number colours change them.
        """
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        for viewer in getattr(self, "viewer_fluorescence", []):
            layer = self._ensure_tracks_layer(viewer)
            self._apply_line_options(layer, cfg)
            if labels and getattr(self, "filtered_df", None) is not None:
                self._update_track_label_layer(viewer, self.filtered_df)
            label_layer = self._ensure_track_label_layer(viewer)
            label_layer.visible = bool(cfg.show_track_ids)
        refresh = getattr(self, "refresh_track_lines", None)
        if refresh is not None:
            refresh()
        self._sync_tracks_menu_state()

    def apply_track_label_size(self) -> None:
        """Set the text size of the track numbers on every viewer from the options, without rebuilding them."""
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        for viewer in getattr(self, "viewer_fluorescence", []):
            layers = getattr(viewer, "layers", None)
            if layers is not None and "TrackLabels" in layers:
                layers["TrackLabels"].text.size = cfg.id_font_size

    def refresh_track_lines(self) -> None:
        """Show, fade or hide the track lines of every viewer for its plane, time and the selection."""
        for viewer in list(getattr(self, "viewer_fluorescence", None) or []):
            self._refresh_track_lines_for_viewer(viewer)

    def _capture_track_colors(self, layer) -> None:
        """Keep napari's own colours of a Tracks layer, and its "color by" choice, as the base the fading starts from."""
        colors = layer.track_colors
        layer.metadata["base_track_colors"] = (
            None if colors is None else np.array(colors, copy=True)
        )
        layer.metadata["base_color_by"] = layer.color_by

    def _track_colors_changed(self, viewer, layer) -> None:
        """Take napari's new colours as the base, then show, fade or hide the lines again."""
        self._capture_track_colors(layer)
        self._refresh_track_lines_for_viewer(viewer)

    def _refresh_track_lines_for_viewer(self, viewer) -> None:
        """Set the Tracks layer colours: napari's colours with the transparency of track_line_alpha.

        The time point is ``viewer.dims.current_step[0]`` and, in a 4D viewer, the plane
        is ``viewer.dims.current_step[1]``. Nothing is done for the placeholder layer.
        The base colours are taken again when they are missing, have the wrong length,
        or were taken with another "color by" choice.
        """
        layers = getattr(viewer, "layers", None)
        if layers is None or "Tracks" not in layers:
            return
        layer = layers["Tracks"]
        if layer.metadata.get("is_placeholder", False):
            return
        data = layer.data
        if data is None or len(data) == 0:
            return
        base = layer.metadata.get("base_track_colors")
        if (
            base is None
            or len(base) != len(data)
            or layer.metadata.get("base_color_by") != layer.color_by
        ):
            # A new "color by" choice in napari's layer panel recoloured the
            # tracks; its event is not listened to (setting track_colors emits it).
            self._capture_track_colors(layer)
            base = layer.metadata.get("base_track_colors")
            if base is None or len(base) != len(data):
                return
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        highlighted = highlighted_track_ids(
            getattr(self, "filtered_df", None),
            getattr(self, "ident", None),
            getattr(self, "current_TrackNumber_plot", None),
            cfg.highlight,
        )
        alpha = track_line_alpha(
            data,
            float(viewer.dims.current_step[0]),
            zstack.current_z(viewer),
            cfg,
            highlighted,
        )
        colors = np.array(base, copy=True)
        colors[:, 3] = colors[:, 3] * alpha
        layer.track_colors = colors

    def _connect_track_step(self, viewer) -> None:
        """Refresh the track lines when the viewer's plane or time point changes (once per viewer)."""
        viewers = getattr(self, "_track_step_viewers", None)
        if viewers is None:
            viewers = self._track_step_viewers = {}
        if viewers.get(id(viewer)) is viewer:
            return
        viewers[id(viewer)] = viewer

        def _on_step(event=None):
            """Look the refresh method up at event time, so it can be replaced."""
            self._refresh_track_lines_for_viewer(viewer)

        # napari keeps a plain function alive (only bound methods are held weakly).
        viewer.dims.events.current_step.connect(_on_step)

    def on_toggle_tracks_visible(self, checked: bool) -> None:
        """Toggle track line rendering and save the option; also makes the layer visible when enabling."""

        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        cfg.render_track_lines = bool(checked)
        save_track_display(cfg)

        for viewer in getattr(self, "viewer_fluorescence", []):
            layer = self._ensure_tracks_layer(viewer)
            self._apply_line_options(layer, cfg)
            if checked and not layer.visible:
                layer.visible = True
            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                layer.data = layer.data
                self._capture_track_colors(layer)
            self._refresh_track_lines_for_viewer(viewer)

        self._sync_tracks_menu_state()

    def on_toggle_tracks_ids(self, checked: bool) -> None:
        """Toggle custom track labels instead of napari's native numeric track IDs, and save the option."""

        for viewer in getattr(self, "viewer_fluorescence", []):
            track_layer = self._ensure_tracks_layer(viewer)

            track_layer.display_id = False

            label_layer = self._ensure_track_label_layer(viewer)
            label_layer.visible = bool(checked)

            if checked and not track_layer.visible:
                track_layer.visible = True

        if hasattr(self, "tracks_cfg"):
            self.tracks_cfg.show_track_ids = bool(checked)
            save_track_display(self.tracks_cfg)

        self._sync_tracks_menu_state()

    def _track_dims(self) -> int:
        """Dimensions of track points: 4 (t, z, y, x) in 3D, else 3 (t, y, x)."""
        return 4 if zstack.is_3d(self) else 3

    def _track_plane(self, df: pd.DataFrame) -> np.ndarray:
        """0-based plane of each row of `df`: ZMorphology, else ZIndex; unknown gives 0."""
        if "ZMorphology" in df.columns:
            z = pd.to_numeric(df["ZMorphology"], errors="coerce")
            return z.fillna(0.0).to_numpy(float)
        if "ZIndex" in df.columns:
            numbers = pd.to_numeric(df["ZIndex"], errors="coerce").to_numpy(
                float
            )
            z = zstack.plane_index(numbers, self.z_values)
            return np.nan_to_num(np.asarray(z, dtype=float), nan=0.0)
        return np.zeros(len(df), dtype=float)

    def _track_point_array(
        self, df: pd.DataFrame, with_id: bool = True
    ) -> np.ndarray:
        """Rows [track_id,] t, [z,] YMorphology, XMorphology of `df`, as floats.

        The plane z is added for 3D data only.
        """
        cols = (["track_id"] if with_id else []) + ["t"]
        parts = [df[cols].to_numpy().astype(float, copy=False)]
        if self._track_dims() == 4:
            parts.append(self._track_plane(df)[:, None])
        parts.append(
            df[["YMorphology", "XMorphology"]]
            .to_numpy()
            .astype(float, copy=False)
        )
        return np.hstack(parts)

    def _ensure_tracks_layer(self, viewer):
        """Ensure a 'Tracks' layer exists on a viewer and apply initial settings."""

        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()

        # A layer keeps its dimensions: replace one of the wrong size.
        n_cols = self._track_dims() + 1
        if (
            "Tracks" in viewer.layers
            and viewer.layers["Tracks"].ndim != n_cols - 1
        ):
            viewer.layers.remove("Tracks")

        if "Tracks" not in viewer.layers:
            data = (
                np.zeros((1, n_cols), dtype=int)
                if cfg.use_placeholder_row
                else np.empty((0, n_cols), dtype=np.int64)
            )

            layer = viewer.add_tracks(
                data,
                head_length=int(cfg.head_length),
                tail_length=int(cfg.tail_length),
                name="Tracks",
            )

            layer.display_id = False
            self._apply_line_options(layer, cfg)

            # Start hidden if configured
            layer.visible = not cfg.init_hidden_until_data

            if cfg.use_placeholder_row:
                layer.metadata["is_placeholder"] = True

            def _on_colormap(event=None, layer=layer):
                """napari recoloured the tracks: take the new colours as the base."""
                self._track_colors_changed(viewer, layer)

            # Not events.color_by: setting track_colors emits it.
            layer.events.colormap.connect(_on_colormap)

        self._connect_track_step(viewer)
        return viewer.layers["Tracks"]

    def _sort_tracks_array_inplace(self, arr) -> np.ndarray:
        """Return the tracks array sorted by the configured primary and secondary columns."""
        if arr.size == 0:
            return arr
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        col = {"track_id": 0, "t": 1}
        secondary = col.get(cfg.sort_secondary, 1)
        primary = col.get(cfg.sort_primary, 0)
        order = np.lexsort((arr[:, secondary], arr[:, primary]))
        return arr[order]

    def update_tracks_for_ids(self, track_ids) -> None:
        """Refresh the 'Tracks' layer for a subset of track IDs."""
        if (
            not self._has_filtered_tracks()
            or track_ids is None
            or len(track_ids) == 0
        ):
            return

        self._ensure_track_label_column()
        ids = np.asarray(track_ids)
        new_block = self._track_rows_as_array(ids)
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()

        for viewer in getattr(self, "viewer_fluorescence", []):
            self._update_tracks_layer_for_viewer(viewer, ids, new_block, cfg)

    def _has_filtered_tracks(self) -> bool:
        """True if `self.filtered_df` exists and has rows."""
        df = getattr(self, "filtered_df", None)
        return df is not None and len(df) > 0

    def _track_rows_as_array(self, ids) -> np.ndarray:
        """Rows [track_id, t, YMorphology, XMorphology] for `ids`, as a float array.

        In 3D: [track_id, t, z, YMorphology, XMorphology].
        """
        return self._track_point_array(
            self.filtered_df.loc[self.filtered_df["track_id"].isin(ids)]
        )

    def _update_tracks_layer_for_viewer(
        self, viewer, ids, new_block, cfg
    ) -> None:
        """Merge `new_block` into one viewer's Tracks layer, replacing rows in `ids`."""
        layer = self._ensure_tracks_layer(viewer)
        old = self._current_tracks_data(layer)

        if old.size == 0 and new_block.size == 0:
            return

        updated = self._merge_track_rows(old, new_block, ids)
        if updated is None:
            return

        if updated.size:
            updated[:, 0] = updated[:, 0].astype(np.int64, copy=False)
            layer.data = updated
            self._capture_track_colors(layer)
            self._update_track_label_layer(viewer, self.filtered_df)

        if updated.size > 0 and layer.metadata.get("is_placeholder", False):
            self._clear_placeholder_flag(layer, cfg)

        if updated.size:
            self._refresh_track_lines_for_viewer(viewer)

        self._sync_tracks_menu_state()

    def _current_tracks_data(self, layer) -> np.ndarray:
        """Current track rows for `layer`, or an empty array."""
        if getattr(layer, "metadata", {}).get("is_placeholder", False):
            return np.empty((0, 4), dtype=float)
        return (
            layer.data
            if layer.data is not None
            else np.empty((0, 4), dtype=float)
        )

    def _merge_track_rows(self, old: np.ndarray, new_block: np.ndarray, ids):
        """Replace rows for `ids` in `old` with `new_block`, sorted; None if unchanged."""
        if old.size == 0:
            return self._sort_tracks_array_inplace(new_block)

        keep_mask = ~np.isin(old[:, 0], ids)
        if keep_mask.sum() == old.shape[0] and new_block.size == 0:
            return None

        updated = old[keep_mask]
        if new_block.size:
            updated = np.concatenate([updated, new_block], axis=0)
        return self._sort_tracks_array_inplace(updated)

    def _clear_placeholder_flag(self, layer, cfg) -> None:
        """Reveal a placeholder Tracks layer now that it holds real data."""
        if cfg.auto_show_on_first_data:
            layer.visible = True
        try:
            del layer.metadata["is_placeholder"]
        except (RuntimeError, AttributeError, TypeError):
            layer.metadata["is_placeholder"] = False

    def update_display_track_id(
        self, track_ids: list[int] | None = None
    ) -> None:
        """Refresh the 'Tracks' layer data for all tracks or a selected subset of IDs."""
        if getattr(self, "filtered_df", None) is not None:
            self._ensure_track_label_column()

        if track_ids is None:
            track_data = (
                self._track_point_array(self.filtered_df)
                if getattr(self, "filtered_df", None) is not None
                else np.empty((0, self._track_dims() + 1), float)
            )
            for viewer in self.viewer_fluorescence:
                layer = self._ensure_tracks_layer(viewer)
                if "TrackLabels" in viewer.layers:
                    # Replace a TrackLabels layer of the wrong size (2D <-> 3D)
                    # even when there are no tracks to draw.
                    self._ensure_track_label_layer(viewer)
                if track_data.size == 0:
                    continue

                arr = self._sort_tracks_array_inplace(track_data)
                arr[:, 0] = arr[:, 0].astype(np.int64, copy=False)

                layer.data = arr
                self._capture_track_colors(layer)
                self._update_track_label_layer(viewer, self.filtered_df)
                if layer.metadata.get("is_placeholder", False):
                    if (
                        getattr(self, "tracks_cfg", None) or TracksViewConfig()
                    ).auto_show_on_first_data:
                        layer.visible = True
                    try:
                        del layer.metadata["is_placeholder"]
                    except (RuntimeError, AttributeError, TypeError):
                        layer.metadata["is_placeholder"] = False
                self._refresh_track_lines_for_viewer(viewer)
            self._sync_tracks_menu_state()
            return

        self.update_tracks_for_ids(track_ids)
        self._sync_tracks_menu_state()

    def _ensure_track_label_column(self) -> None:
        """Ensure the filtered DataFrame has a track label column."""
        if (
            getattr(self, "filtered_df", None) is None
            or len(self.filtered_df) == 0
        ):
            return

        self.filtered_df["track_label"] = (
            self.filtered_df["track_id"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            + "_"
            + self.filtered_df["TrackNumber"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
        )

    def _track_label_text(self) -> dict:
        """The text settings of the TrackLabels layer: size and a colour per point."""
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        return {
            "string": "{track_label}",
            "size": cfg.id_font_size,
            "color": {"feature": "text_color"},
        }

    def _track_label_defaults(self) -> dict:
        """Feature values napari gives TrackLabels rows it adds before the features are set.

        Without them the new rows have no colour (NaN) for a moment and napari warns
        "Applying the encoding failed".
        """
        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        return {"track_label": "", "text_color": cfg.id_color_on_plane}

    def _ensure_track_label_layer(self, viewer):
        """Ensure a Points layer exists for custom track labels."""
        # Points are (t, z, y, x) in 3D; replace a layer of the wrong size.
        n_dims = self._track_dims()
        if (
            "TrackLabels" in viewer.layers
            and viewer.layers["TrackLabels"].ndim != n_dims
        ):
            viewer.layers.remove("TrackLabels")
        if "TrackLabels" not in viewer.layers:
            layer = viewer.add_points(
                np.empty((0, n_dims), dtype=float),
                name="TrackLabels",
                size=1,
                features={
                    "track_label": np.asarray([], dtype=str),
                    "text_color": np.asarray([], dtype=str),
                },
                feature_defaults=self._track_label_defaults(),
                text=self._track_label_text(),
            )

            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                layer.face_color = [0, 0, 0, 0]

            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                layer.edge_color = [0, 0, 0, 0]

            layer.editable = False

            cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
            layer.visible = bool(cfg.show_track_ids)

        return viewer.layers["TrackLabels"]

    def _update_track_label_layer(self, viewer, df):
        """Refresh the TrackLabels points/text from df, clearing it when df is empty."""
        label_layer = self._ensure_track_label_layer(viewer)
        empty = {
            "track_label": np.asarray([], dtype=str),
            "text_color": np.asarray([], dtype=str),
        }

        if df is None or len(df) == 0:
            label_layer.data = np.empty((0, self._track_dims()), dtype=float)
            label_layer.features = empty
            label_layer.text = self._track_label_text()
            return

        cfg = getattr(self, "tracks_cfg", None) or TracksViewConfig()
        points = self._track_point_array(df, with_id=False)
        depth = cfg.id_plane_depth if self._track_dims() == 4 else 0
        label_data, source_rows, on_plane = track_label_copies(
            points, depth, len(getattr(self, "z_values", None) or [])
        )
        labels = df["track_label"].to_numpy(dtype=str)

        # Setting features resets the defaults; set them again before rows are added.
        label_layer.feature_defaults = self._track_label_defaults()
        label_layer.data = label_data
        label_layer.features = {
            "track_label": labels[source_rows],
            "text_color": np.where(
                on_plane, cfg.id_color_on_plane, cfg.id_color_off_plane
            ),
        }
        label_layer.text = self._track_label_text()
