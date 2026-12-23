"""Click handlers for the 'Load Experiment' and 'RUN' buttons."""

from __future__ import annotations

import contextlib
import glob
import json
import os

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QMessageBox

from SECQUOIA.config import TOOLTIPSTEXT
from SECQUOIA.core.logging_setup import attach_experiment_log
from SECQUOIA.core.project_state import save_project_state
from SECQUOIA.core.tracking.clt_io import UNITS_CHOICES, UNITS_PX, UNITS_UM
from SECQUOIA.core.tracking.track_data import (
    BTRACK_MISSING_MESSAGE,
    _load_tracking_data,
    btrack_is_available,
    filter_track_df_to_selected,
)
from SECQUOIA.gui.common.messages import apply_dialog_platform_style
from SECQUOIA.gui.common.ui_utils import (
    is_widget_alive,
    restore_button_loading,
    style_button_loading,
    widen_to_hint,
)
from SECQUOIA.gui.loading.experiment_paths import (
    _collect_segmentation_folders,
    _confirm_overwrite_project_dir,
    _current_tracking_format,
    _detect_time_max_in_position_folder,
    _detect_unique_w_channels,
    _ensure_analysis_dirs,
    _find_basic_folders,
    _find_images_csvs,
)
from SECQUOIA.gui.loading.load_data.load_data_realtime_import import (
    _maybe_import_realtime,
    _maybe_load_ttt_channel_comments,
    _maybe_load_ttt_position_comments,
)
from SECQUOIA.gui.loading.load_data.load_data_reset import (
    _remember_open_project,
    _reset_dataset_state,
    _reset_loaded_experiment,
)
from SECQUOIA.gui.loading.load_data.load_data_segmentation_channels import (
    _populate_channels_ui,
    _populate_segmentation_ui,
)
from SECQUOIA.gui.loading.load_data.load_data_summary import _update_summary
from SECQUOIA.gui.loading.load_data.load_data_tracking_tree import (
    _build_tracking_tree,
)
from SECQUOIA.gui.loading_pipeline import run_loading
from SECQUOIA.gui.position_navigation import set_current_position_from_spinbox
from SECQUOIA.utils.paths import project_analysis_dir

__all__ = [
    "_on_load_data_clicked",
    "_on_run_clicked",
    "_on_tracking_units_changed",
    "_require_new_load",
    "_show_tracking_units_note",
]


_NO_TAT_MESSAGE = (
    "GlobalMicroMeter needs a TATexp.xml in the experiment folder.\n\n"
    "Add it, or choose LocalPixel if the coordinates are pixels."
)


def _missing_required_tat(main_window, units: str) -> bool:
    """True for tTt with GlobalMicroMeter and no TATexp.xml found."""
    return (
        getattr(main_window, "tracking_format", None) == "tTt"
        and units == UNITS_UM
        and not getattr(main_window, "xml_path", None)
    )


def _require_new_load(main_window) -> None:
    """Lock the tabs after Tracking (RUN included) until the next load."""
    main_window._tracks_read_in_dialog = False
    _show_tracking_units_note(main_window)
    tabs = getattr(main_window, "_tabs", None)
    if is_widget_alive(tabs):
        for i in (1, 2, 3):
            tabs.setTabEnabled(i, False)


def _show_units_in_use(main_window) -> None:
    """Set the dropdown back to the units the tracks were read with."""
    combo = getattr(main_window, "tracking_units_combo", None)
    if is_widget_alive(combo):
        combo.blockSignals(True)
        combo.setCurrentText(main_window.tracking_units)
        combo.blockSignals(False)


def _show_tracking_units_note(main_window) -> None:
    """Show next to the units dropdown what the loaded .clt files declare."""
    note = getattr(main_window, "tracking_units_note", None)
    if not is_widget_alive(note):
        return
    found = getattr(
        getattr(main_window, "clt_parser", None), "units_found", {}
    )
    text = ""
    if getattr(main_window, "_tracks_read_in_dialog", False):
        if found:
            files = ", ".join(f"{n} {u}" for u, n in sorted(found.items()))
            text = f"In the .clt files: {files}"
        if not getattr(main_window, "xml_path", None):
            skipped = found.get(UNITS_UM, 0)
            text = (
                f"No TATexp.xml: {skipped} .clt file(s) not loaded"
                if skipped
                else f"No TATexp.xml: read as pixels. {text}"
            )
    note.setText(text.strip())
    note.setVisible(bool(text))


def _ask_units(main_window, title, text, info, default, other) -> bool:
    """Ask with two buttons; True if ``other`` was clicked, not ``default``."""
    dlg = QMessageBox(main_window.mask_no_window)
    dlg.setWindowTitle(title)
    dlg.setIcon(QMessageBox.Information)
    dlg.setText(text)
    dlg.setInformativeText(info)
    default_btn = dlg.addButton(default, QMessageBox.AcceptRole)
    other_btn = dlg.addButton(other, QMessageBox.RejectRole)
    dlg.setDefaultButton(default_btn)
    dlg.setEscapeButton(default_btn)
    apply_dialog_platform_style(dlg)
    for button in (default_btn, other_btn):
        widen_to_hint(button)
    dlg.exec()
    return dlg.clickedButton() is other_btn


def _other_project_units(main_window) -> dict[str, str]:
    """Tracking units of the experiment's other tTt projects, by name."""
    if not getattr(main_window, "folder", None):
        return {}
    root, own = os.path.split(
        project_analysis_dir(main_window, tracking_format="tTt")
    )
    found = {}
    pattern = os.path.join(glob.escape(root), "*", "project_metadata.json")
    for path in sorted(glob.glob(pattern)):
        name = os.path.basename(os.path.dirname(path))
        if os.path.normcase(name) == os.path.normcase(own):
            continue
        with (
            contextlib.suppress(OSError, ValueError, AttributeError),
            open(path, encoding="utf-8") as fh,
        ):
            found[name] = json.load(fh).get("tracking_units") or UNITS_UM
    return found


def _confirm_project_units(main_window, units: str) -> str:
    """The units to use, asked if another project here has different ones.

    The projects of an experiment save to the same .clt files.
    """
    other = UNITS_PX if units == UNITS_UM else UNITS_UM
    names = [
        name
        for name, used in _other_project_units(main_window).items()
        if used == other
    ]
    if not names:
        return units
    who = f'project "{names[0]}" uses'
    if len(names) > 1:
        who = f"{len(names)} other projects use"
    keep = _ask_units(
        main_window,
        "Another project uses different units",
        f"You selected {units}, but {who} {other}.",
        "If they share .clt files, use the same units.",
        f"Use {other}",
        f"Keep {units}",
    )
    return units if keep else other


def _confirm_units_match(main_window) -> None:
    """Ask once after loading when GlobalMicroMeter meets LocalPixel labels."""
    found = getattr(
        getattr(main_window, "clt_parser", None), "units_found", {}
    )
    n = found.get(UNITS_PX, 0)
    if not n or getattr(main_window, "tracking_units", UNITS_UM) != UNITS_UM:
        return
    total = sum(found.values())
    if n < total:
        files = f"{n} of {total} .clt files are"
    else:
        files = "the .clt file is" if n == 1 else f"all {n} .clt files are"

    switch = _ask_units(
        main_window,
        "Tracking units differ from the files",
        f"You selected {UNITS_UM}, but {files} labelled {UNITS_PX}.",
        "Switch only if the coordinates are pixels.",
        f"Keep {UNITS_UM}",
        f"Switch to {UNITS_PX}",
    )
    combo = getattr(main_window, "tracking_units_combo", None)
    if switch and is_widget_alive(combo):
        combo.setCurrentText(UNITS_PX)  # re-reads the tracks


def _on_tracking_units_changed(main_window, units: str) -> None:
    """Reread the tracks loaded in this dialog with the new units."""
    if units not in UNITS_CHOICES or not getattr(
        main_window, "_tracks_read_in_dialog", False
    ):
        return
    if units == UNITS_UM and not getattr(main_window, "xml_path", None):
        QMessageBox.warning(
            main_window.mask_no_window,
            "TATexp.xml is missing",
            _NO_TAT_MESSAGE,
        )
        _show_units_in_use(main_window)
        return
    if _confirm_project_units(main_window, units) != units:
        _show_units_in_use(main_window)
        return
    in_use = (
        main_window.tracking_units,
        getattr(main_window, "clt_parser", None),
    )
    main_window.tracking_units = units
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        _load_tracking_data(main_window)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        # The tracks are still the earlier ones, so keep their units too
        main_window.tracking_units, main_window.clt_parser = in_use
        _show_units_in_use(main_window)
        QMessageBox.warning(
            main_window.mask_no_window,
            "Tracking data load failed",
            f"Couldn't load the tracking data.\n{e}",
        )
    finally:
        QApplication.restoreOverrideCursor()
    _show_tracking_units_note(main_window)
    _update_summary(main_window)


def _on_load_data_clicked(main_window):
    """Validate the inputs, then fill the dialog from what is on disk."""
    if not getattr(main_window, "folder", None) or not getattr(
        main_window, "tracking_path", None
    ):
        QMessageBox.warning(
            main_window.mask_no_window,
            "Required inputs missing",
            "Please select an experiment folder and the tracking folder first.",
        )
        return

    if (
        _current_tracking_format(main_window) == "btrack"
        and not btrack_is_available()
    ):
        QMessageBox.warning(
            main_window.mask_no_window,
            "btrack is not installed",
            BTRACK_MISSING_MESSAGE,
        )
        return

    style_button_loading(main_window.load_data_btn)
    _require_new_load(main_window)
    try:
        main_window.tracking_format = (
            main_window.tracking_format_combo.currentText()
        )
        units = main_window.tracking_units_combo.currentText()

        if main_window.tracking_format == "tTt":
            exp_folder = getattr(main_window, "folder", None)
            xml_path = None
            if exp_folder and os.path.isdir(exp_folder):
                candidates = sorted(
                    glob.glob(
                        os.path.join(glob.escape(exp_folder), "*_TATexp.xml")
                    )
                )
                xml_path = candidates[0] if candidates else None
            main_window.xml_path = xml_path
            units = _confirm_project_units(main_window, units)
            main_window.tracking_units_combo.setCurrentText(units)

        if _missing_required_tat(main_window, units):
            QMessageBox.warning(
                main_window.mask_no_window,
                "TATexp.xml is missing",
                _NO_TAT_MESSAGE,
            )
            return

        if not _confirm_overwrite_project_dir(main_window):
            return
        main_window.tracking_units = units
        _reset_dataset_state(main_window)
        _reset_loaded_experiment(main_window)
        main_window.track_df = main_window.filtered_df = None
        _remember_open_project(main_window)

        _ensure_analysis_dirs(main_window)
        attach_experiment_log(main_window.folder)

        # Segmentation list
        seg_names = _collect_segmentation_folders(main_window)
        _populate_segmentation_ui(main_window, seg_names)

        # BaSiC
        basic_names = _find_basic_folders(main_window)
        main_window.bg_correct_combo.clear()
        if basic_names:
            main_window.bg_correct_combo.addItems(basic_names)
            main_window.bg_correct_combo.setEnabled(True)
            main_window.bg_correct_chk.setEnabled(True)
        else:
            main_window.bg_correct_combo.addItem("(no BaSiC folders found)")
            main_window.bg_correct_combo.setEnabled(False)
            main_window.bg_correct_chk.setChecked(False)
            main_window.bg_correct_chk.setEnabled(False)
            main_window.bg_correct_chk.setToolTip(TOOLTIPSTEXT.BG_NONE)

        # Import Real time [ms] (images*.csv in experiment folder)
        images_csv = _find_images_csvs(main_window)
        main_window.import_rt_combo.blockSignals(True)
        main_window.import_rt_combo.clear()
        if images_csv:
            main_window.import_rt_combo.addItems(images_csv)
            main_window.import_rt_combo.setEnabled(True)
        else:
            main_window.import_rt_combo.addItem("(no images*.csv found)")
            main_window.import_rt_combo.setEnabled(False)
        main_window.import_rt_combo.blockSignals(False)

        ok = (
            main_window.import_rt_chk.isChecked()
            and main_window.import_rt_combo.count() > 0
            and not main_window.import_rt_combo.currentText().startswith("(")
        )
        main_window.import_rt_combo.setEnabled(ok)
        if ok:
            main_window.import_rt_path = os.path.join(
                getattr(main_window, "folder", ""),
                main_window.import_rt_combo.currentText(),
            )
        else:
            main_window.import_rt_path = None
        main_window.use_import_rt = main_window.import_rt_chk.isChecked()
        _update_summary(main_window)

        _maybe_load_ttt_channel_comments(main_window)
        _maybe_load_ttt_position_comments(main_window)

        # Channels
        chans = _detect_unique_w_channels(main_window)
        _populate_channels_ui(main_window, chans)

        # Positions
        det_min = int(getattr(main_window, "position_min", 1))
        det_max = int(getattr(main_window, "position_max", max(1, det_min)))

        sp_start = main_window.positions_start_combo
        sp_start.blockSignals(True)
        sp_start.setRange(det_min, det_max)
        sp_start.setValue(det_min)
        sp_start.blockSignals(False)

        main_window.position_min_selected = det_min
        main_window.position_max_selected = det_max

        def _sync_start():
            """Synchronize the selected starting position with main-window state."""
            st = sp_start.value()
            main_window.position_min_selected = det_min
            main_window.position_max_selected = det_max
            main_window.position_start_selected = st
            set_current_position_from_spinbox(main_window)

        sp_start.valueChanged.connect(_sync_start)
        _sync_start()

        t_detected = int(
            getattr(main_window, "t_max_detected", 0)
        ) or _detect_time_max_in_position_folder(main_window)
        main_window.t_max_detected = max(1, t_detected)
        main_window.time_min_spin.setRange(1, main_window.t_max_detected)
        main_window.time_max_spin.setRange(1, main_window.t_max_detected)
        main_window.time_min_spin.setValue(1)
        main_window.time_max_spin.setValue(main_window.t_max_detected)

        def _sync_time():
            """Synchronize the selected time range."""
            mn = main_window.time_min_spin.value()
            mx = main_window.time_max_spin.value()
            if mx < mn:
                main_window.time_max_spin.blockSignals(True)
                main_window.time_max_spin.setValue(mn)
                main_window.time_max_spin.blockSignals(False)
                mx = mn
            main_window.time_min_selected = mn
            main_window.time_max_selected = mx
            _update_summary(main_window)

        main_window.time_min_spin.valueChanged.connect(_sync_time)
        main_window.time_max_spin.valueChanged.connect(_sync_time)
        _sync_time()

        # Parser inputs
        main_window.cp_tracking = False
        # Will be included in the future
        # main_window.cp_tracking = (
        #    main_window.cp_tracking_chk.isChecked()
        #    if hasattr(main_window, "cp_tracking_chk")
        #    else bool(getattr(main_window, "cp_tracking", False))
        # )
        main_window.threshold = 0

        # Load tracking data
        try:
            _load_tracking_data(main_window)
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            QMessageBox.warning(
                main_window.mask_no_window,
                "Tracking data load failed",
                f"Couldn't load the tracking data.\n{e}",
            )
            return
        main_window._tracks_read_in_dialog = True
        _show_tracking_units_note(main_window)

        # Build selection tree
        if getattr(main_window, "track_df", None) is not None:
            _build_tracking_tree(main_window)

        for i in (1, 2, 3):
            main_window._tabs.setTabEnabled(i, True)

        _confirm_units_match(main_window)

    finally:
        restore_button_loading(main_window.load_data_btn)


def _on_run_clicked(main_window):
    """Start the run: build the viewers and plots, then load the selected positions."""
    if not getattr(main_window, "folder", None):
        QMessageBox.warning(
            main_window.mask_no_window,
            "Select Experiment Folder",
            "Please select an experiment folder before running.",
        )
        return
    label = getattr(main_window, "progress_msg_label", None)
    if label is not None:
        label.setStyleSheet("")
        label.setText("Preparing to run… (building viewers)")

    QApplication.setOverrideCursor(Qt.WaitCursor)
    QApplication.processEvents()

    if not getattr(main_window, "_experiment_reset_done", False):
        _reset_loaded_experiment(main_window)
    main_window._experiment_reset_done = False

    if hasattr(main_window, "_threshold_spin"):
        main_window.threshold = main_window._threshold_spin.value()
    if hasattr(main_window, "_min_mask_size_spin"):
        main_window.min_mask_size = main_window._min_mask_size_spin.value()
    # CP will be included in the future
    # if hasattr(main_window, "cp_tracking_chk"):
    #    main_window.cp_tracking = main_window.cp_tracking_chk.isChecked()
    main_window.cp_tracking = False
    main_window.tracking_format = (
        main_window.tracking_format_combo.currentText()
    )
    main_window.image_format = main_window.image_format_combo.currentText()
    main_window.dt_seconds = int(main_window.time_input.value())
    _maybe_import_realtime(main_window)
    main_window.create_napari_viewers()
    main_window.add_viewers_to_layout2()
    main_window.add_plot_widgets()
    QTimer.singleShot(0, lambda: main_window._force_max_layout(ratio=0.30))
    filter_track_df_to_selected(main_window)
    _remember_open_project(main_window)
    run_loading(main_window)
    _update_summary(main_window)
    main_window.jump_channel = main_window.ids_channels[0]
    save_project_state(main_window)
    QApplication.restoreOverrideCursor()
