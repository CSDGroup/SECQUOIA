"""Switching, selecting, and navigating between experiment positions."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import re

import pandas as pd
import qtawesome as qta
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import (
    QColor,
    QFontMetrics,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
)
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from SECQUOIA.config import TOOLTIPSTEXT
from SECQUOIA.core.gap_filling import add_missing_rows
from SECQUOIA.core.outlier_detection import (
    RulesPack,
    run_outlier_pipeline,
    update_outlier_detection_in_track_df,
    update_unique_outliers_ids,
)
from SECQUOIA.core.outlier_detection.close_masks import (
    replay_close_mask_detection,
    unique_review_ids,
)
from SECQUOIA.core.project_state import save_track_df
from SECQUOIA.core.quantification import quantify
from SECQUOIA.core.segmentation.mask_io import save_masks_incremental
from SECQUOIA.core.segmentation.mask_selection import ensure_current_df_subset
from SECQUOIA.core.tracking.clt_io import clt_parser_for
from SECQUOIA.core.tracking.history import _tracking_history_stacks
from SECQUOIA.core.tracking.track_data import (
    DuplicateTrackingError,
    _apply_import_realtime_to_track_df,
    apply_derived_features,
    load_position_tracking,
    update_track_df,
)
from SECQUOIA.gui.common.messages import show_folder_warning
from SECQUOIA.gui.common.ui_utils import add_progress_bar, widen_to_hint
from SECQUOIA.gui.loading_pipeline import (
    _PREFETCH_RAM_RESERVE_BYTES,
    UiProgressBridge,
    _free_resources,
    update_images,
)
from SECQUOIA.gui.outlier.markers import update_outlier_marker
from SECQUOIA.gui.outlier.outlier_list import (
    _outliers_is_empty,
    _update_outlier_list,
    auto_select_first_item,
)
from SECQUOIA.utils.plotting import update_plot
from SECQUOIA.utils.positions import (
    coerce_int,
    position_index_from_number,
    position_number_from_folder,
)
from SECQUOIA.utils.timing import (
    current_t_range,
    rebase_df_to_t_range,
    t_rebase_offset,
)

LOG = logging.getLogger(__name__)

__all__ = [
    "PositionSelectDialog",
    "load_position",
    "open_position_window",
    "parse_position_entries",
    "reload_position_tracking",
    "resolve_position_index",
    "set_current_position_from_spinbox",
    "switch_to_position_with_progress",
]

# Matches the ''_p0008'' position number in a folder name.
_POSITION_RE = re.compile(r"_p(\d+)")

_LIST_STYLESHEET = (
    "QTreeWidget { border: 1px solid #555; border-radius: 4px;"
    " background-color: #2b2b2b; color: #ffffff; }"
    "QTreeWidget::item { padding: 6px 8px;"
    " background-color: transparent; color: #ffffff; }"
    "QTreeWidget::item:hover { background-color: #3a3a3a; }"
    "QTreeWidget::item:selected { background-color: #0a84ff;"
    " color: #ffffff; }"
)


def _create_loading_dialog(
    parent: QWidget, title: str = "Loading position"
) -> QDialog:
    """Build a gui for loading data into secquoia."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setWindowModality(Qt.WindowModal)

    vbox = QVBoxLayout(dlg)
    vbox.setContentsMargins(12, 12, 12, 12)
    vbox.setSpacing(10)

    bar, _ = add_progress_bar(vbox)

    status_lbl = QLabel("Switching position…")
    status_lbl.setWordWrap(True)
    vbox.addWidget(status_lbl)

    bridge = UiProgressBridge(bar, status_lbl, parent=dlg)
    start_btn = QPushButton("Start Curation")
    start_btn.setIcon(
        qta.icon("fa5s.arrow-right", color="#1db954", color_disabled="#5a5a5a")
    )
    start_btn.setEnabled(False)
    start_btn.setVisible(False)
    widen_to_hint(start_btn, extra_px=24, fix_policy=False)
    start_btn.setToolTip("Close this dialog and begin curation")
    start_btn.clicked.connect(dlg.close)

    row = QWidget(dlg)
    row_h = QHBoxLayout(row)
    row_h.setContentsMargins(0, 0, 0, 0)
    row_h.setSpacing(8)
    row_h.addStretch(1)
    row_h.addWidget(start_btn)
    vbox.addWidget(row)

    def _show_start_button(val):
        """Reveal the Start Curation button when progress reaches completion."""
        if val >= 100:
            start_btn.setEnabled(True)
            start_btn.setVisible(True)

    bar.valueChanged.connect(_show_start_button)

    dlg.resize(440, dlg.sizeHint().height())
    dlg.show()
    QApplication.processEvents()

    return dlg, bar, status_lbl, start_btn, bridge


def _make_subprogress_factory(bridge):
    """Return a factory that builds sub-progress callbacks for `bridge`."""

    def make_subprogress(start: int, end: int, on_first=None, on_done=None):
        """Create a callback that maps subtask progress into a progressbar range."""
        start_i = int(max(0, min(100, start)))
        end_i = int(max(0, min(100, end)))
        span = max(1, end_i - start_i)

        fired_first = {"v": False}
        fired_done = {"v": False}

        def cb(frac: float, msg: str = ""):
            """Map fractional subtask progress to the shared progress bar and trigger milestones."""
            f = max(0.0, min(1.0, float(frac)))
            val = min(end_i, start_i + round(f * span))

            if (not fired_first["v"]) and f > 0.0:
                fired_first["v"] = True
                if on_first:
                    QTimer.singleShot(0, on_first)

            if (not fired_done["v"]) and f >= 0.999:
                fired_done["v"] = True
                if on_done:
                    QTimer.singleShot(0, on_done)

            bridge.update.emit(val, msg or f"{int(f * 100)}%")

        return cb

    return make_subprogress


def tree_counts(main_window) -> dict[int, int] | None:
    """Number of individual Tree-IDs (distinct Identification) per position, or None without tracking data."""
    df = getattr(main_window, "track_df", None)
    if (
        df is None
        or getattr(df, "empty", True)
        or "Position" not in df.columns
    ):
        return None
    id_col = next(
        (c for c in ("Identification", "track_id") if c in df.columns), None
    )
    if id_col is None:
        return None
    counts = df.groupby("Position")[id_col].nunique()
    return {int(pos): int(n) for pos, n in counts.items()}


def _tracked_neighbour(
    main_window, pos_number: int, step: int, counts: dict[int, int]
) -> int | None:
    """Nearest position with tracking data from `pos_number`, walking in `step` direction with wrap-around."""
    numbers = [
        position_number_from_folder(f)
        for f in getattr(main_window, "position_folders", None) or []
    ]
    numbers = [n for n in numbers if n is not None]
    if pos_number not in numbers:
        return None
    start = numbers.index(pos_number)
    for k in range(1, len(numbers) + 1):
        cand = numbers[(start + k * step) % len(numbers)]
        if counts.get(cand, 0) > 0:
            return cand
    return None


def confirm_tracked_target(
    main_window, pos_number: int, step: int = 1
) -> int | None:
    """Warn when `pos_number` has no tracking; return the position to load, or None to cancel."""
    counts = tree_counts(main_window)
    if counts is None or counts.get(int(pos_number), 0) > 0:
        return int(pos_number)

    alt = _tracked_neighbour(main_window, int(pos_number), step, counts)
    box = QMessageBox(
        main_window if isinstance(main_window, QWidget) else None
    )
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("No tracking data")
    box.setText(f"Position p{int(pos_number):04d} has no tracking data.")
    box.setInformativeText("Do you still want to go there?")
    go_btn = box.addButton("Go anyway", QMessageBox.AcceptRole)
    alt_btn = None
    if alt is not None:
        direction = "Next" if step >= 0 else "Previous"
        alt_btn = box.addButton(
            f"{direction} position with tracking (p{alt:04d})",
            QMessageBox.ActionRole,
        )
    box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(alt_btn or go_btn)
    box.exec_()

    clicked = box.clickedButton()
    if clicked is go_btn:
        return int(pos_number)
    if alt_btn is not None and clicked is alt_btn:
        return alt
    return None


def _rerun_outlier_rules(main_window) -> None:
    """Run the last outlier rules again on the current position."""
    pack_dict = getattr(main_window, "_last_outlier_rules", None)
    df = getattr(main_window, "filtered_df", None)
    if not pack_dict or df is None or getattr(df, "empty", True):
        return
    try:
        pack = RulesPack.from_dict(pack_dict)
        df = run_outlier_pipeline(df, pack, outcol="Outlier_detection")
        main_window.filtered_df = df
        update_outlier_detection_in_track_df(
            main_window, outcol="Outlier_detection"
        )
        replay_close_mask_detection(main_window, pack)
        ensure_current_df_subset(main_window)
        update_unique_outliers_ids(main_window, outcol="Outlier_detection")
        _update_outlier_list(main_window, interactive=False)
        if hasattr(main_window, "Outliers") and not _outliers_is_empty(
            unique_review_ids(main_window)
        ):
            with contextlib.suppress(
                RuntimeError, AttributeError, ValueError, TypeError, OSError
            ):
                main_window.Outliers.setChecked(True)
        update_outlier_marker(main_window)
    except (
        RuntimeError,
        AttributeError,
        ValueError,
        TypeError,
        OSError,
        ImportError,
        KeyError,
    ) as e:
        LOG.warning("[Outliers] Auto re-run failed: %s", e)


def _refresh_position_view(main_window) -> None:
    """Refresh viewers, plots, gap rows and outliers after a position load."""
    main_window.update_napari_viewer()
    update_track_df(main_window)
    update_plot(main_window)
    with contextlib.suppress(RuntimeError, AttributeError, ValueError):
        main_window.fit_all_plots()

    add_missing_rows(main_window)
    if hasattr(main_window, "ALL"):
        with contextlib.suppress(RuntimeError, AttributeError, ValueError):
            main_window.ALL.setChecked(True)
    main_window.update_window_title()
    main_window.current_outlier_index = 0
    _rerun_outlier_rules(main_window)
    with contextlib.suppress(
        RuntimeError, AttributeError, ValueError, TypeError, OSError
    ):
        auto_select_first_item(main_window)


def _position_busy(main_window) -> bool:
    """True while a position is being loaded, switched or reloaded."""
    return any(
        getattr(main_window, flag, False)
        for flag in (
            "_loading_in_progress",
            "_updating_images",
            "_switching_position",
        )
    )


_RELOAD_ERRORS = (
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    OSError,
    IndexError,
)


def _show_reload_message(main_window, icon, title, text, info) -> None:
    """Show one of the tracking reload messages."""
    box = QMessageBox(icon, title, text, QMessageBox.Ok, main_window)
    box.setInformativeText(info)
    box.exec_()


def _confirm_reload(main_window, tag: str) -> bool:
    """Ask before replacing the tracking of `tag`; True to go ahead."""
    box = QMessageBox(main_window)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Reload tracking?")
    box.setText(f"Reload tracking for {tag}?")
    box.setInformativeText(
        f"SECQUOIA will reload the tracking files of {tag} and quantify "
        "the position again.\n\n"
        "• Tracking edits not stored in the tracking files are replaced.\n"
        "• Curation status is reset; undo and redo are cleared."
    )
    box.findChild(QLabel, "qt_msgbox_informativelabel").setWordWrap(False)
    reload_btn = box.addButton("Reload", QMessageBox.AcceptRole)
    box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(reload_btn)
    box.exec_()
    return box.clickedButton() is reload_btn


def _read_new_tracking(main_window, position: int, tag: str):
    """Time-rebased tracking rows of `position`, or a message tuple."""
    try:
        rows = load_position_tracking(main_window, position)
        if not rows.empty:
            t_min, t_max, _, _ = current_t_range(main_window)
            rows = rebase_df_to_t_range(rows, t_min, t_max)
        detail = main_window.tracking_path
    except DuplicateTrackingError as e:
        groups = "\n".join(", ".join(g) for g in e.groups)
        return None, (
            "Duplicate trees",
            f"Duplicate trees in {tag}",
            (
                "These trees are in more than one tracking file or folder. "
                f"Remove the old ones, then reload again.\n\n{groups}"
            ),
        )
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as e:
        rows, detail = None, str(e)
    if rows is None or rows.empty:
        return None, (
            "No tracking found",
            f"No tracking found for {tag}",
            (
                f"No tracking points could be read for {tag}. Your current "
                f"data is kept.\n\n{detail}"
            ),
        )
    return rows, None


def _tat_unusable(main_window) -> bool:
    """True if a TATexp.xml is needed, but missing or not readable."""
    try:
        return clt_parser_for(main_window).lacks_tat
    except (OSError, ValueError):
        return True


def reload_position_tracking(main_window) -> None:
    """Reload the current position's tracking files and quantify it again."""
    position = getattr(main_window, "current_position_number", None)
    if (
        position is None
        or getattr(main_window, "track_df", None) is None
        or _position_busy(main_window)
    ):
        LOG.info("[Reload tracking] Skipped: no position or a load running.")
        return
    tag = f"p{int(position):04d}"
    if main_window.tracking_format == "tTt" and _tat_unusable(main_window):
        _show_reload_message(
            main_window,
            QMessageBox.Warning,
            "TATexp.xml missing or unreadable",
            f"Can't reload tracking for {tag}",
            "The TATexp.xml is missing or can't be read. Add it and reopen "
            "the project.",
        )
        return
    if not _confirm_reload(main_window, tag):
        return

    main_window._loading_in_progress = True
    backup = main_window.track_df
    dlg, bar, status_lbl, _start_btn, bridge = _create_loading_dialog(
        main_window, title="Reloading tracking"
    )
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        bar.setValue(5)
        status_lbl.setText(f"Reading tracking files for {tag}…")
        QApplication.processEvents()
        rows, problem = _read_new_tracking(main_window, position, tag)
        if problem is not None:
            dlg.close()
            _show_reload_message(main_window, QMessageBox.Warning, *problem)
            return

        bar.setValue(15)
        status_lbl.setText(f"Measuring {tag}…")
        try:
            others = backup[backup["Position"] != position]
            main_window.track_df = pd.concat([others, rows], ignore_index=True)
            _apply_import_realtime_to_track_df(main_window)
            quantify(
                main_window,
                progress_cb=_make_subprogress_factory(bridge)(15, 90),
            )
            apply_derived_features(main_window)
            for stack in _tracking_history_stacks(main_window):
                stack.clear()
            _refresh_position_view(main_window)
        except _RELOAD_ERRORS:
            LOG.exception("[Reload tracking] Measuring %s failed", tag)
            main_window.track_df = backup
            with contextlib.suppress(*_RELOAD_ERRORS):
                save_track_df(main_window)
            with contextlib.suppress(*_RELOAD_ERRORS):
                _refresh_position_view(main_window)
            dlg.close()
            _show_reload_message(
                main_window,
                QMessageBox.Critical,
                f"Couldn't measure {tag}",
                f"Couldn't measure {tag}",
                "Measuring failed. The previous tracking and measurements "
                "are restored. See the log for details.",
            )
            return

        bar.setValue(90)
        status_lbl.setText("Saving results…")
        QApplication.processEvents()
        parser = getattr(main_window, "clt_parser", None)
        if parser is not None and parser.folder_exp:
            parser._index_existing_clt_files()
        summary = (
            f"{tag}: {rows['Identification'].nunique()} cells, "
            f"{len(rows):,} points"
        )
        try:
            main_window.on_save_clicked()
            status_lbl.setText(f"Done. {summary} measured and saved.")
        except (OSError, RuntimeError, AttributeError, TypeError) as e:
            LOG.error("[Reload tracking] Saving %s failed: %s", tag, e)
            status_lbl.setText(
                f"Done. {summary} measured, but saving failed. "
                "Use Save data (Ctrl+S)."
            )
        bar.setValue(100)
    finally:
        main_window._loading_in_progress = False
        QApplication.restoreOverrideCursor()


def load_position(main_window: QWidget, direction: str) -> None:
    """Load the next or previous position based on the direction, showing a custom pop-up progress dialog."""
    if not hasattr(main_window, "folder_list") or not main_window.folder_list:
        LOG.warning("Please first load CSV file and select folder")
        show_folder_warning(main_window)
        return

    assert direction in ("next", "previous"), "Invalid direction"

    increment = 1 if direction == "next" else -1
    target_idx = (main_window.current_position_index + increment) % len(
        main_window.position_folders
    )
    target_pos = position_number_from_folder(
        main_window.position_folders[target_idx]
    )
    if target_pos is not None:
        target_pos = confirm_tracked_target(main_window, target_pos, increment)
        if target_pos is None:
            return
        target_idx = position_index_from_number(main_window, target_pos)

    dlg, bar, status_lbl, start_curation_btn, bridge = _create_loading_dialog(
        main_window, title="Loading position"
    )

    make_subprogress = _make_subprogress_factory(bridge)
    bar.setValue(0)
    status_lbl.setText("Switching position…")
    QApplication.processEvents()
    QApplication.setOverrideCursor(Qt.WaitCursor)

    bar.setValue(10)
    status_lbl.setText("Saving current position state…")
    QApplication.processEvents()
    save_masks_incremental(main_window)
    save_track_df(main_window)

    if main_window.tracking_format == "tTt":
        if getattr(main_window, "clt_parser", None) is None:
            main_window.clt_parser = clt_parser_for(main_window)
            main_window.clt_parser.folder_exp = main_window.tracking_path
        main_window.clt_parser.export_quantifications_to_clt(
            df=main_window.filtered_df,
            user=main_window.user,
            output_root=main_window.tracking_path,
            t_offset=t_rebase_offset(main_window),
        )

    bar.setValue(20)
    status_lbl.setText("Selecting new position…")
    QApplication.processEvents()
    main_window.current_position_index = target_idx

    try:
        new_sel = main_window.position_folders[
            main_window.current_position_index
        ]
        main_window.current_position_number = int(
            os.path.basename(new_sel).split("_p")[-1]
        )
    except (RuntimeError, AttributeError, TypeError, ValueError):
        main_window.current_position_number = None

    fl_cb = make_subprogress(20, 45)
    basic_cb = make_subprogress(45, 70)
    meas_cb = make_subprogress(70, 95)

    progress_bundle = {"fl": fl_cb, "basic": basic_cb, "measure": meas_cb}

    bar.setValue(20)
    status_lbl.setText("Loading images and masks…")
    QApplication.processEvents()
    update_images(main_window, progress_cb=progress_bundle)

    bar.setValue(97)
    status_lbl.setText("Refreshing viewers…")
    QApplication.processEvents()

    main_window.update_napari_viewer()
    add_missing_rows(main_window)
    main_window.ALL.setChecked(True)
    main_window.update_window_title()
    main_window.current_outlier_index = 0

    _rerun_outlier_rules(main_window)

    auto_select_first_item(main_window)

    bar.setValue(100)
    status_lbl.setText("Done.")
    start_curation_btn.setEnabled(True)
    start_curation_btn.setVisible(True)
    QApplication.processEvents()
    QApplication.restoreOverrideCursor()


def switch_to_position_with_progress(
    main_window,
    pos_number: int,
    *,
    save_current: bool = True,
    step: int = 1,
) -> None:
    """Switch to the given position.

    When `save_current` is set (a user-initiated switch), a position without
    tracking data first asks for confirmation; `step` is the direction used
    to find the alternative position with tracking.

    Optionally saves the current position's state, locates the target
    position folder, loads its images and masks with weighted progress
    reporting, and refreshes the viewers, plots, and outlier list.
    """
    if getattr(main_window, "_switching_position", False):
        main_window._pending_position_switch = (int(pos_number), save_current)
        LOG.info(
            "[switch] A position switch is already in progress; queued "
            "p%04d to run next.",
            int(pos_number),
        )
        return

    if save_current:
        confirmed = confirm_tracked_target(main_window, int(pos_number), step)
        if confirmed is None:
            return
        pos_number = confirmed

    main_window._switching_position = True
    main_window._pending_position_switch = None
    try:
        if not getattr(main_window, "folder_list", None):
            LOG.warning("Please first load CSV file and select folder")
            show_folder_warning(main_window)
            return

        _dlg, bar, status_lbl, start_curation_btn, bridge = (
            _create_loading_dialog(
                main_window, title=f"Loading p{int(pos_number):04d}"
            )
        )
        make_subprogress = _make_subprogress_factory(bridge)

        # 0–10%: save current position state
        if save_current:
            bar.setValue(5)
            status_lbl.setText("Saving current position state…")
            with contextlib.suppress(
                RuntimeError, AttributeError, ValueError, TypeError, OSError
            ):
                QApplication.processEvents()
                QApplication.setOverrideCursor(Qt.WaitCursor)

            try:
                save_masks_incremental(main_window)
            except (
                RuntimeError,
                AttributeError,
                ValueError,
                TypeError,
                OSError,
            ) as e:
                LOG.warning("[switch] save_masks_incremental: %s", e)

            try:
                save_track_df(main_window)
            except (
                RuntimeError,
                AttributeError,
                ValueError,
                TypeError,
                OSError,
            ) as e:
                LOG.warning("[switch] save_track_df: %s", e)

            if main_window.tracking_format == "tTt":
                if getattr(main_window, "clt_parser", None) is None:
                    main_window.clt_parser = clt_parser_for(main_window)
                    main_window.clt_parser.folder_exp = (
                        main_window.tracking_path
                    )
                main_window.clt_parser.export_quantifications_to_clt(
                    df=main_window.filtered_df,
                    user=main_window.user,
                    output_root=main_window.tracking_path,
                    t_offset=t_rebase_offset(main_window),
                )
        else:
            bar.setValue(5)
            status_lbl.setText("Selecting position…")
            with contextlib.suppress(
                RuntimeError, AttributeError, ValueError, TypeError, OSError
            ):
                QApplication.processEvents()

        # 10–20%: set new index/number
        bar.setValue(15)
        status_lbl.setText("Selecting position…")
        with contextlib.suppress(
            RuntimeError, AttributeError, ValueError, TypeError, OSError
        ):
            QApplication.processEvents()

        pos_number = int(pos_number)
        idx = None
        for i, folder in enumerate(
            getattr(main_window, "position_folders", None) or []
        ):
            if position_number_from_folder(folder) == pos_number:
                idx = i
                break

        if idx is None:
            status_lbl.setText(f"Position p{pos_number:04d} was not found.")
            bar.setValue(100)
            start_curation_btn.setEnabled(True)
            start_curation_btn.setVisible(True)
            return

        main_window.current_position_index = idx
        main_window.current_position_number = pos_number

        # Sub-progress split: FL 20→55, BaSiC 55→80, Measure 80→97
        fl_cb = make_subprogress(20, 55)
        basic_cb = make_subprogress(55, 80)
        meas_cb = make_subprogress(80, 97)
        progress_bundle = {"fl": fl_cb, "basic": basic_cb, "measure": meas_cb}

        # 20–97%: load/measure
        bar.setValue(20)
        status_lbl.setText("Loading images and masks…")
        with contextlib.suppress(
            RuntimeError, AttributeError, ValueError, TypeError, OSError
        ):
            QApplication.processEvents()
        update_images(main_window, progress_cb=progress_bundle)

        # 97–100%: refresh viewers + data + outliers
        bar.setValue(97)
        status_lbl.setText("Refreshing viewers…")
        with contextlib.suppress(
            RuntimeError, AttributeError, ValueError, TypeError, OSError
        ):
            QApplication.processEvents()

        _refresh_position_view(main_window)

        bar.setValue(100)
        status_lbl.setText("Done.")
        start_curation_btn.setEnabled(True)
        start_curation_btn.setVisible(True)
        with contextlib.suppress(
            RuntimeError, AttributeError, ValueError, TypeError, OSError
        ):
            QApplication.processEvents()
            QApplication.restoreOverrideCursor()
    finally:
        main_window._switching_position = False

    pending = main_window._pending_position_switch
    if pending is not None:
        main_window._pending_position_switch = None
        next_pos, next_save_current = pending
        QTimer.singleShot(
            0,
            lambda: switch_to_position_with_progress(
                main_window, next_pos, save_current=next_save_current
            ),
        )


def _switch_to_start_position(
    main_window, pmin: int, pmax: int, items
) -> None:
    """After a run-all pass, switch the viewer to (or nearest to) the originally requested position."""
    try:
        pstart = coerce_int(
            getattr(main_window, "position_start_selected", None),
            getattr(main_window, "current_position_number", None),
            pmin,
        )
        pstart = int(max(pmin, min(pstart, pmax)))
        processed = {n for (n, _p) in items}
        if pstart in processed:
            switch_to_position_with_progress(
                main_window, pstart, save_current=False
            )
        elif processed:
            nearest = min(processed, key=lambda n: abs(n - pstart))
            switch_to_position_with_progress(
                main_window, nearest, save_current=False
            )
    except (
        RuntimeError,
        AttributeError,
        ValueError,
        TypeError,
        OSError,
        StopIteration,
    ) as e:
        LOG.warning("[run_all_positions] start position switch skipped: %s", e)


def set_current_position_from_spinbox(main_window) -> None:
    """Set the current position index and number from the positions_start_combo spinbox."""
    pos_number = int(main_window.positions_start_combo.value())
    idx = None
    for i, folder in enumerate(main_window.position_folders):
        try:
            num = int(os.path.basename(folder).split("_p")[-1])
            if num == pos_number:
                idx = i
                break
        except (RuntimeError, AttributeError, TypeError, ValueError):
            continue
    if idx is not None:
        main_window.current_position_index = idx
        main_window.current_position_number = pos_number
    else:
        main_window.current_position_index = 0
        main_window.current_position_number = pos_number


def resolve_position_index(main_window, pos_number=None) -> None:
    """Return a factory that builds subprogress callbacks for `bridge`."""
    if pos_number is None:
        pos_number = getattr(main_window, "current_position_number", None)
    if pos_number is None:
        pos_number = (
            getattr(main_window, "position_start_selected", None)
            or getattr(main_window, "position_min_selected", None)
            or getattr(main_window, "position_min", 1)
        )
    pos_number = int(pos_number)

    idx = None
    for i, folder in enumerate(getattr(main_window, "position_folders", [])):
        try:
            if int(os.path.basename(folder).split("_p")[-1]) == pos_number:
                idx = i
                break
        except (ValueError, TypeError, IndexError):
            continue

    if idx is None:
        idx = 0
        if main_window.position_folders:
            pos_number = int(
                os.path.basename(main_window.position_folders[0]).split("_p")[
                    -1
                ]
            )
    main_window.current_position_index = idx
    main_window.current_position_number = pos_number


def parse_position_entries(folder_list) -> list[tuple[int, str]]:
    """Pick the position folders out of a folder list and sort them by number."""
    entries = []
    for folder in folder_list or []:
        if not folder or not folder[0].isdigit():
            continue
        match = _POSITION_RE.search(folder)
        if not match or os.path.splitext(folder)[1]:
            continue
        entries.append((int(match.group(1)), folder))

    entries.sort(key=lambda entry: entry[0])
    return entries


@functools.cache
def _dot_icon(colour: str) -> QIcon:
    """A small filled circle."""
    pixmap = QPixmap(12, 12)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(1, 1, 10, 10)
    painter.end()
    return QIcon(pixmap)


class PositionSelectDialog(QDialog):
    """Filterable list of positions, with a button to load the selected one."""

    def __init__(self, main_window, parent: QWidget | None = None):
        """Build the dialog and fill it with the available positions."""
        super().__init__(self._resolve_parent(main_window, parent))
        self.main_window = main_window

        self.setWindowTitle("Selection of a specific position")
        wide = self._show_position_comments()
        self.setMinimumSize(640 if wide else 520, 500)
        self.resize(self.minimumSize())
        self.setAttribute(Qt.WA_DeleteOnClose, False)

        main_window.pos_window = self

        self._build_ui()
        self._populate()
        self._connect_signals()

        self._sync_button_state()
        self.list_widget.setFocus()

    @staticmethod
    def _resolve_parent(main_window, parent: QWidget | None) -> QWidget | None:
        """Choose the widget this dialog should be parented to."""
        if parent is not None:
            return parent
        return main_window if isinstance(main_window, QWidget) else None

    def _build_ui(self) -> None:
        """Create the header, filter box, list and button row."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        layout.addWidget(self._build_title())
        subtitle = QLabel(
            "Select a position to load it, or right-click it for preload "
            "options."
        )
        subtitle.setStyleSheet("color: #ffffff;")
        layout.addWidget(subtitle)

        layout.addWidget(self._build_search_edit())

        self.tracked_only_cb = QCheckBox("Only positions with tracking")
        self.tracked_only_cb.setChecked(True)
        self.preload_cb = QCheckBox("Preload positions")
        checks = QHBoxLayout()
        checks.setSpacing(24)
        for box in (self.tracked_only_cb, self.preload_cb):
            widen_to_hint(box)
            checks.addWidget(box)
        checks.addStretch(1)
        layout.addLayout(checks)

        self.list_widget = self._build_list_widget()
        layout.addWidget(self.list_widget, 1)

        self.count_lbl = QLabel()
        self.count_lbl.setStyleSheet("color: #ffffff;")
        layout.addWidget(self.count_lbl)
        self.resources_lbl = QLabel()
        self.resources_lbl.setStyleSheet("color: #ffffff;")
        layout.addWidget(self.resources_lbl)

        layout.addLayout(self._build_button_row())

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(1000)

    def _build_title(self) -> QLabel:
        """Build the bold heading above the list."""
        title = QLabel("List of positions")
        font = title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() + 2)
        title.setFont(font)
        title.setToolTip(TOOLTIPSTEXT.ALL_POS)
        return title

    def _build_search_edit(self) -> QLineEdit:
        """Build the filter box, with a readable placeholder on the dark theme."""
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter positions or comments")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip(TOOLTIPSTEXT.EDIT_POS)

        palette = self.search_edit.palette()
        palette.setColor(QPalette.PlaceholderText, QColor("#ffffff"))
        self.search_edit.setPalette(palette)
        return self.search_edit

    def _show_position_comments(self) -> bool:
        """Show the Position Comment column only for tTt experiments with a parsed TAT file."""
        return (
            getattr(self.main_window, "tracking_format", "") == "tTt"
        ) and bool(getattr(self.main_window, "position_comment_map", {}))

    def _build_list_widget(self) -> QTreeWidget:
        """Build the position list, with a Position Comment column when available."""
        self.show_comment = self._show_position_comments()

        widget = QTreeWidget(self)
        headers = ["Position", "Tree-IDs", "Preload"]
        if self.show_comment:
            headers.append("Position Comment")
        widget.setColumnCount(len(headers))
        widget.setHeaderLabels(headers)
        widget.setContextMenuPolicy(Qt.CustomContextMenu)
        widget.setRootIsDecorated(False)
        widget.setSelectionMode(QAbstractItemView.SingleSelection)
        widget.setSelectionBehavior(QAbstractItemView.SelectRows)
        widget.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        widget.setUniformRowHeights(True)
        widget.setToolTip(TOOLTIPSTEXT.SELECT_POS)
        widget.setStyleSheet(_LIST_STYLESHEET)
        bold = widget.header().font()
        bold.setBold(True)
        for col in (1, 2):
            width = QFontMetrics(bold).horizontalAdvance(headers[col]) + 28
            widget.setColumnWidth(col, width)
        if self.show_comment:
            widget.header().setStretchLastSection(False)
            widget.header().setSectionResizeMode(3, QHeaderView.Stretch)
        return widget

    def _build_button_row(self) -> QHBoxLayout:
        """Build the Load / Exit row."""
        self.load_btn = QPushButton("Load this position")
        self.load_btn.setDefault(True)
        self.load_btn.setToolTip(TOOLTIPSTEXT.LOAD_POS)

        self.exit_btn = QPushButton("Exit")
        self.exit_btn.setToolTip(TOOLTIPSTEXT.EXIT_POS)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.load_btn)
        row.addWidget(self.exit_btn)
        return row

    def _populate(self) -> None:
        """Fill the list, marking and selecting the current position."""
        current_pos = getattr(
            self.main_window, "current_position_number", None
        )
        pos_comment_map = getattr(self.main_window, "position_comment_map", {})
        counts = tree_counts(self.main_window)
        self._counts = counts
        self.tracked_only_cb.setVisible(counts is not None)

        for pos_number, folder in parse_position_entries(
            self.main_window.folder_list
        ):
            n_trees = "" if counts is None else str(counts.get(pos_number, 0))
            texts = [folder, n_trees, ""]
            if self.show_comment:
                texts.append(pos_comment_map.get(pos_number, ""))
            item = QTreeWidgetItem(self.list_widget, texts)
            item.setData(0, Qt.UserRole, pos_number)
            item.setTextAlignment(1, Qt.AlignCenter)
            if counts is not None and counts.get(pos_number, 0) == 0:
                item.setForeground(1, QColor("#e0a030"))
                item.setToolTip(1, "No tracking data at this position")

            if current_pos is not None and pos_number == int(current_pos):
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
                item.setText(0, f"{folder}   ● current")
                item.setToolTip(
                    0, f"Position {pos_number:04d} (currently loaded)"
                )
                self.list_widget.setCurrentItem(item)
                continue

            item.setToolTip(0, f"Load position {pos_number:04d}")

        self._refresh_preload()
        self._apply_filter()
        self.list_widget.resizeColumnToContents(0)

    def _connect_signals(self) -> None:
        """Wire the filters, the list, the preload controls and the buttons."""
        self.search_edit.textChanged.connect(self._apply_filter)
        self.tracked_only_cb.toggled.connect(self._apply_filter)
        self.preload_cb.toggled.connect(self._on_preload_toggled)
        self.list_widget.itemSelectionChanged.connect(self._sync_button_state)
        self.list_widget.itemDoubleClicked.connect(
            lambda _item: self._on_load_clicked()
        )
        self.list_widget.customContextMenuRequested.connect(self._show_menu)
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.exit_btn.clicked.connect(self.close)
        self._refresh_timer.timeout.connect(self._refresh_preload)
        self._refresh_timer.start()

    @property
    def _preloader(self):
        return getattr(self.main_window, "position_preloader", None)

    def _preload_mark(self, pnum: int) -> tuple[str | None, str]:
        preloader = self._preloader
        if preloader is None or not preloader.enabled:
            return None, ""
        if pnum == preloader.target:
            return {
                "ready": ("#30d158", "Ready"),
                "paused": ("#0a84ff", "Preloading, paused: low RAM"),
            }.get(preloader.state(), ("#0a84ff", "Preloading"))
        if pnum in preloader.queue:
            place = preloader.queue.index(pnum) + 1
            return "#8e8e93", f"Waiting, {place} in preload list"
        return None, ""

    def _refresh_preload(self) -> None:
        """Update the Preload column, the switch and the free RAM/disk line."""
        preloader = self._preloader
        self.preload_cb.setEnabled(preloader is not None)
        self.preload_cb.blockSignals(True)
        self.preload_cb.setChecked(bool(preloader and preloader.enabled))
        self.preload_cb.blockSignals(False)

        for i in range(self.list_widget.topLevelItemCount()):
            item = self.list_widget.topLevelItem(i)
            pnum = item.data(0, Qt.UserRole)
            colour, tip = self._preload_mark(pnum)
            item.setIcon(2, _dot_icon(colour) if colour else QIcon())
            item.setToolTip(2, tip)

        try:
            ram, disk = _free_resources()
        except (ImportError, OSError):
            self.resources_lbl.clear()
            return
        reserve = _PREFETCH_RAM_RESERVE_BYTES / 1024**3
        self.resources_lbl.setText(
            f"Free RAM {ram / 1024**3:.1f} GB (keeps {reserve:.0f} GB)   "
            f"Free scratch disk {disk / 1024**3:.0f} GB"
        )

    def _on_preload_toggled(self, checked: bool) -> None:
        if self._preloader is not None:
            self._preloader.set_enabled(checked)
        self._refresh_preload()

    def _show_menu(self, pos) -> None:
        """Right-click menu with the load and preload options."""
        item = self.list_widget.itemAt(pos)
        if item is None:
            return
        pnum = item.data(0, Qt.UserRole)
        preloader = self._preloader
        listed = preloader is not None and pnum in preloader.queue
        reason = None
        if pnum == getattr(self.main_window, "current_position_number", None):
            reason = "Current position"
        elif self._counts is not None and self._counts.get(pnum, 0) == 0:
            reason = "No tracking data"
        allowed = preloader is not None and reason is None

        menu = QMenu(self)

        def add(text, slot, enabled=True):
            action = menu.addAction(text)
            action.setEnabled(enabled)
            action.triggered.connect(slot)

        def load_now():
            self.list_widget.setCurrentItem(item)
            self._on_load_clicked()

        add("Load this position now", load_now)
        menu.addSeparator()
        if reason is not None:
            menu.addAction(reason).setEnabled(False)
        add(
            "Preload next",
            lambda: preloader.preload_next(pnum),
            allowed,
        )
        add(
            "Add to preload list",
            lambda: preloader.add(pnum),
            allowed and not listed,
        )
        add("Remove from list", lambda: preloader.remove(pnum), listed)
        menu.addSeparator()
        add(
            "Clear preload list",
            lambda: preloader.clear(),
            bool(preloader and preloader.queue),
        )
        menu.exec_(self.list_widget.viewport().mapToGlobal(pos))
        self._refresh_preload()

    def _selected_item(self) -> QTreeWidgetItem | None:
        """Return the highlighted item, ignoring ones hidden by the filter."""
        items = self.list_widget.selectedItems()
        item = items[0] if items else None
        if item is not None and item.isHidden():
            return None
        return item

    def _sync_button_state(self) -> None:
        """Enable the Load button only when a real position is highlighted."""
        item = self._selected_item()
        self.load_btn.setEnabled(
            item is not None and item.data(0, Qt.UserRole) is not None
        )

    def _apply_filter(self, *_args) -> None:
        needle = self.search_edit.text().strip().lower()
        hide_untracked = (
            self.tracked_only_cb.isChecked() and self._counts is not None
        )
        current = getattr(self.main_window, "current_position_number", None)
        visible = 0
        total = self.list_widget.topLevelItemCount()
        for i in range(total):
            item = self.list_widget.topLevelItem(i)
            pnum = item.data(0, Qt.UserRole)
            text = item.text(0).lower()
            if self.show_comment:
                text += " " + item.text(3).lower()
            match = needle in text
            if hide_untracked and pnum != current:
                match = match and self._counts.get(pnum, 0) > 0
            item.setHidden(not match)
            visible += int(match)

        self.count_lbl.setText(f"{visible} of {total} position(s) shown")
        self._sync_button_state()

    def _on_load_clicked(self) -> None:
        """Close the window and switch to the highlighted position."""
        item = self._selected_item()
        if item is None or item.data(0, Qt.UserRole) is None:
            return
        pos_number = int(item.data(0, Qt.UserRole))
        self.close()
        switch_to_position_with_progress(self.main_window, pos_number)


def open_position_window(main_window: QWidget) -> PositionSelectDialog | None:
    """Open the position selection window, if an experiment is loaded."""
    if not getattr(main_window, "folder_list", None):
        LOG.warning("Please first load CSV file and select folder")
        show_folder_warning(main_window)
        return None

    previous = getattr(main_window, "pos_window", None)
    if previous is not None:
        with contextlib.suppress(RuntimeError, AttributeError):
            previous.close()

    dialog = PositionSelectDialog(main_window)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
