"""Clears, or puts back, main_window state around loading an experiment."""

from __future__ import annotations

import contextlib

__all__ = [
    "_remember_open_project",
    "_reset_dataset_state",
    "_reset_loaded_experiment",
    "_restore_open_project",
]

_PROJECT_ATTRS = (
    "project_name",
    "user",
    "folder",
    "folder_list",
    "experiment_name",
    "position_folders",
    "position_indices",
    "position_min",
    "position_max",
    "tracking_format",
    "tracking_path",
    "xml_path",
    "cp_tracking",
    "threshold",
    "min_mask_size",
    "time_interval",
    "loading_format",
    "import_rt_path",
    "use_import_rt",
    "background_correction_path",
    "use_background_correction",
)


def _remember_open_project(main_window) -> None:
    main_window._open_project = {
        name: getattr(main_window, name)
        for name in _PROJECT_ATTRS
        if hasattr(main_window, name)
    }


def _restore_open_project(main_window) -> None:
    """Undo choices in the Load window that were not loaded.

    Else the open project would be saved into the folder chosen there.
    """
    for name, value in vars(main_window).pop("_open_project", {}).items():
        setattr(main_window, name, value)


def _reset_dataset_state(main_window):
    """Clear channel/mask selection state before (re)loading an experiment."""
    for w in getattr(main_window, "FL_inputs", []):
        with contextlib.suppress(AttributeError, RuntimeError):
            w.deleteLater()
    main_window.FL_inputs = []
    main_window.available_channels = []
    main_window.ids_channels = []
    main_window.n_channels = 0
    main_window.segmentation_paths = []
    main_window.n_masks = 0


def _reset_loaded_experiment(main_window):
    """Discard everything produced by a previous load before loading a new experiment."""
    getattr(main_window, "stop_autosave", lambda: None)()
    # image data
    main_window.images = {}
    main_window.corrected_images = None
    main_window.labels = []
    main_window.image_present = {}
    main_window._memmap_dir = None
    main_window._memmap_files = None
    main_window._corrected_u8_memmap_files = []

    # edit state
    main_window._edit_cache = {}
    main_window._corrected_slices = set()
    main_window.last_edit_info = None
    main_window._last_labels_layer_ref = None
    main_window._last_labels_layer_name = None
    main_window._last_labels_layer_t = None

    if getattr(main_window, "_viewers_dirty", False):
        for v in (
            getattr(main_window, "viewer_1", None),
            getattr(main_window, "viewer_2", None),
        ):
            if v is not None:
                with contextlib.suppress(RuntimeError, AttributeError):
                    v.layers.clear()
                    main_window.add_empty_segmentation_image_layer(v)
        main_window._viewers_dirty = False

    main_window._rt_wide = None

    # plot/feature caches
    main_window._feature_defs = {}
    main_window._derived_features = {}
    main_window.selected_feature_by_row = {}
    main_window.selected_m_by_channel = {}
    main_window.selected_ch_by_channel = {}
    main_window._features_defaulted = False
    main_window._loading_in_progress = False
