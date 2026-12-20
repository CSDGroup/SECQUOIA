"""Window level lifecycle for MainWindow: opening subwindows (exporter, tTt transformer,
help), the time marker toggle, the cellfate button bar, save/close/export, splitter/layout
sizing, the window title, and the Tree-ID filter checkbox.
"""

import contextlib
import logging

import pyqtgraph as pg
import qtawesome as qta
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QCloseEvent
from qtpy.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QWidget,
    QWidgetAction,
)

from SECQUOIA.config import IORELOAD, TOOLTIPSTEXT
from SECQUOIA.core.memmap_store import cleanup_memmaps
from SECQUOIA.core.project_state import save_project_state, save_track_df
from SECQUOIA.core.segmentation.mask_io import save_masks_incremental
from SECQUOIA.core.tracking.clt_io import CLTParser
from SECQUOIA.gui.cell_inspector.integration import detach_cell_inspector
from SECQUOIA.gui.common.help import HelpDocs, HelpPopup
from SECQUOIA.gui.common.messages import (
    apply_dialog_platform_style,
    show_folder_warning,
)
from SECQUOIA.gui.curation_tree import update_list
from SECQUOIA.gui.exporter import ImageMovieExporter
from SECQUOIA.gui.lineage_tree.lineage_tree import lineage_tree
from SECQUOIA.gui.loading.experiment_loader_dialog import (
    open_experiment_loader_window,
)
from SECQUOIA.gui.loading_pipeline import stop_position_preloader
from SECQUOIA.gui.outlier.outlier_list import _update_outlier_list
from SECQUOIA.gui.ttt_data_format_transformer import TttDataFormatTransformer
from SECQUOIA.utils.helpers import update_time_marker
from SECQUOIA.utils.io_reload import (
    end_autosave_deadline,
    start_autosave_deadline,
)
from SECQUOIA.utils.plotting import _clear_all_rows, _plot_counts
from SECQUOIA.utils.positions import position_number_at_current_index
from SECQUOIA.utils.timing import t_rebase_offset

LOG = logging.getLogger(__name__)


def _text_start(menu: QMenu, rect) -> int | None:
    """x (in menu pixels) where the text of the menu row `rect` begins."""
    img = menu.grab(rect).toImage()
    dpr = img.devicePixelRatio() or 1.0
    bg = img.pixelColor(1, img.height() // 2)
    for x in range(img.width()):
        for y in range(0, img.height(), 2):
            c = img.pixelColor(x, y)
            diff = (
                abs(c.red() - bg.red())
                + abs(c.green() - bg.green())
                + abs(c.blue() - bg.blue())
            )
            if diff > 120:
                return rect.x() + round(x / dpr)
    return None


class _ClickableLabel(QLabel):
    """Label for a rich-text menu entry; a plain QLabel ignores clicks."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if self.isEnabled() and event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class WindowLifecycle:
    """Subwindows, the time marker toggle, save/close/export, layout sizing, title, and the tree filter."""

    def open_image_movie_exporter(self):
        """Open the single image and movie exporter for the loaded experiment."""
        if not getattr(self, "folder_list", None):
            LOG.warning("Please first load CSV file and select folder")
            show_folder_warning(self)
            return None

        controller = ImageMovieExporter(self)
        controller.open_image_movie_export_window(self)
        return controller

    def open_ttt_dataformat_transformer(self) -> None:
        """Open the tTt data format transformer GUI."""
        if getattr(self, "_ttt_transformer", None) is None:
            w = TttDataFormatTransformer()
            w.setAttribute(Qt.WA_DeleteOnClose, True)
            w.destroyed.connect(
                lambda *_: setattr(self, "_ttt_transformer", None)
            )
            self._ttt_transformer = w

        self._ttt_transformer.show()
        self._ttt_transformer.raise_()
        self._ttt_transformer.activateWindow()

    def _clear_time_markers(self) -> None:
        """Remove all currently drawn time markers (dynamics plots + lineage tree)."""
        if hasattr(self, "current_time_markers"):
            for marker in list(self.current_time_markers.values()):
                with contextlib.suppress(
                    RuntimeError, AttributeError, TypeError
                ):
                    pw = marker.get("plot_widget", None)
                    item = marker.get("item", None)
                    if isinstance(pw, pg.PlotWidget) and item is not None:
                        pw.removeItem(item)
        self.current_time_markers = {}

        old_line = getattr(self, "_lineage_time_line", None)
        if isinstance(old_line, pg.InfiniteLine):
            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                for attr in ("graph3_plot", "graph3_widget"):
                    pw = getattr(self, attr, None)
                    if isinstance(pw, pg.PlotWidget):
                        plot_item = pw.getPlotItem()
                        plot_item.removeItem(old_line)
                        break
        self._lineage_time_line = None

    def _update_reload_tracking_text(self) -> None:
        """Name the current position in the reload tracking menu entry."""
        pos = getattr(self, "current_position_number", None)
        where = f"p{int(pos):04d}" if pos is not None else "this position"
        self.action_reload_tracking.setText(
            f"Reload tracking for {where} (Ctrl+Shift+U)"
        )

    def on_toggle_time_marker(self, checked: bool) -> None:
        """Menu toggle handler: show/hide the time marker everywhere."""
        self.show_time_marker = bool(checked)
        if self.show_time_marker:
            update_time_marker(self)
        else:
            self._clear_time_markers()

    def show_help_popup(self, checked: bool = False) -> None:
        """Show the hotkeys and mouse controls help window."""
        if self.help_popup is None:
            self.help_popup = HelpPopup(
                parent=self, title="Hotkeys & Mouse — Help"
            )
            self.help_popup.load_text(HelpDocs.hotkeys_html(), rich=True)
            HelpDocs.add_icons(self.help_popup.text.document())

            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                self.help_popup.destroyed.connect(
                    lambda *_: setattr(self, "help_popup", None)
                )

        self.help_popup.show()
        self.help_popup.raise_()
        self.help_popup.activateWindow()

    def _fate_buttons(self) -> list[QPushButton]:
        """Return the six cellfate buttons as a list."""
        return [
            self.btn_healthy,
            self.btn_dead,
            self.btn_lost,
            self.btn_oof,
            self.btn_outlier,
            self.btn_lowsignal,
        ]

    def _remove_from_any_layout(self, w: QWidget) -> None:
        """Detach a widget from its parent layout."""
        try:
            pw = w.parentWidget()
            if pw and pw.layout():
                pw.layout().removeWidget(w)
        except (RuntimeError, AttributeError, TypeError):
            pass
        w.setParent(None)

    def _move_fate_buttons_to_bottom_bar(self) -> None:
        """Move the cellfate buttons into the bottom bar and show it."""
        if (
            hasattr(self, "fate_bar_container")
            and self.fate_bar_container
            and self.layout2.indexOf(self.fate_bar_container) == -1
        ):
            self.layout2.addWidget(self.fate_bar_container)
        self.fate_bar_container.setVisible(True)

        for btn in self._fate_buttons():
            self.fate_bar.addWidget(btn)

        if (
            hasattr(self, "_napari_container")
            and self._napari_container
            and self.layout2.indexOf(self._napari_container) == -1
        ):
            self.layout2.insertWidget(0, self._napari_container)

    def _set_splitter_equal(self) -> None:
        """Set the main splitter panes to equal sizes."""
        if not hasattr(self, "splitter") or self.splitter is None:
            return
        if self.splitter.orientation() == Qt.Horizontal:
            total = max(2, self.splitter.size().width())
        else:
            total = max(2, self.splitter.size().height())
        half = total // 2
        self.splitter.setSizes([half, total - half])

    def _set_splitter_equal_soon(self) -> None:
        """Set the main splitter panes to equal sizes after a short delay."""
        QTimer.singleShot(0, self._set_splitter_equal)
        QTimer.singleShot(50, self._set_splitter_equal)

    def on_save_clicked(self) -> None:
        """Save project data, tracking data, and masks."""
        if not hasattr(self, "folder_list") or not self.folder_list:
            LOG.warning("Please first load CSV file and select folder")
            show_folder_warning(self)
            return

        btn = self.save_button
        orig_ss = btn.styleSheet()
        orig_icon = btn.icon()
        btn.setEnabled(False)

        # Turn green while saving
        btn.setStyleSheet(
            orig_ss
            + "QPushButton { background-color: #2ecc71; color: white; }"
        )
        try:
            with contextlib.suppress(RuntimeError, AttributeError, TypeError):
                btn.setIcon(qta.icon("fa5s.save", color="white"))

            QApplication.processEvents()
            save_track_df(self)
            save_project_state(self)
            if self.tracking_format == "tTt":
                if getattr(self, "clt_parser", None) is None:
                    self.clt_parser = CLTParser(
                        getattr(self, "xml_path", None)
                    )
                    self.clt_parser.folder_exp = self.tracking_path
                self.clt_parser.export_quantifications_to_clt(
                    df=self.filtered_df,
                    user=self.user,
                    output_root=self.tracking_path,
                    t_offset=t_rebase_offset(self),
                )

            save_masks_incremental(self)

        except (OSError, RuntimeError, AttributeError, TypeError):
            btn.setStyleSheet(
                orig_ss
                + "QPushButton { background-color: #e74c3c; color: white; }"
            )
            QApplication.processEvents()
            raise
        finally:
            btn.setStyleSheet(orig_ss)
            btn.setIcon(orig_icon)
            btn.setEnabled(True)

    def _setup_autosave(self, file_menu: QMenu) -> None:
        """Add the File menu entry "Autosave: On/Off". Autosave starts off."""
        self._autosave_on = False
        self._autosave_minutes = 10
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave)
        self._autosave_retry = QTimer(self)
        self._autosave_retry.setSingleShot(True)
        self._autosave_retry.setInterval(30_000)
        self._autosave_retry.timeout.connect(self._autosave)

        self._autosave_label = _ClickableLabel()
        self._autosave_label.setToolTip(TOOLTIPSTEXT.AUTOSAVE_MENU)
        self._autosave_label.setStyleSheet(
            "QLabel:hover:enabled { background: palette(highlight);"
            " color: palette(highlighted-text); }"
        )
        self._autosave_label.setContentsMargins(20, 0, 20, 0)
        self._autosave_label.clicked.connect(file_menu.close)
        self._autosave_label.clicked.connect(self._open_autosave_dialog)
        action = QWidgetAction(self)
        action.setDefaultWidget(self._autosave_label)
        file_menu.addAction(action)
        file_menu.aboutToShow.connect(self._update_autosave_entry)
        file_menu.aboutToShow.connect(
            lambda: self._align_autosave_entry(file_menu, action)
        )
        file_menu.setToolTipsVisible(True)
        self._update_autosave_entry()

    def _experiment_loaded(self) -> bool:
        """True when an experiment is fully loaded in Curation Mode."""
        return (
            bool(getattr(self, "folder_list", None))
            and getattr(self, "track_df", None) is not None
            and getattr(self, "_viewers_dirty", False)
            and not getattr(self, "_loading_in_progress", False)
        )

    def _update_autosave_entry(self) -> None:
        """Show On/Off; the entry can only be used with an experiment loaded."""
        with contextlib.suppress(RuntimeError, AttributeError):
            state = (
                '<span style="color:#2ecc71;">On</span>'
                if self._autosave_on
                else "Off"
            )
            self._autosave_label.setText(f"Autosave: {state}")
            self._autosave_label.setEnabled(self._experiment_loaded())

    def _align_autosave_entry(self, menu: QMenu, action) -> None:
        """Line the Autosave text up with the other entries, in any style.

        Each platform style (macOS, Windows) indents menu text differently,
        so measure where a normal entry's text starts and match it once.
        """
        if getattr(self, "_autosave_aligned", False):
            return
        ref = next(
            (
                a
                for a in menu.actions()
                if a is not action and a.text() and not a.isSeparator()
            ),
            None,
        )
        if ref is None:
            return
        with contextlib.suppress(RuntimeError, AttributeError, ValueError):
            menu.adjustSize()
            ref_rect = menu.actionGeometry(ref)
            own_rect = menu.actionGeometry(action)
            ref_x = _text_start(menu, ref_rect)
            own_x = _text_start(menu, own_rect)
            if ref_x is None or own_x is None:
                return
            m = self._autosave_label.contentsMargins()
            left = max(0, m.left() + ref_x - own_x)
            self._autosave_label.setContentsMargins(left, 0, m.right(), 0)
            self._autosave_label.setFixedHeight(ref_rect.height())
            # make the menu lay out its rows again with the new height
            action.setVisible(False)
            action.setVisible(True)
            menu.adjustSize()
            self._autosave_aligned = True

    def _autosave_busy(self) -> bool:
        """True while saving now could clash with something else running."""
        return (
            not self.save_button.isEnabled()
            or QApplication.activeModalWidget() is not None
            or QApplication.activePopupWidget() is not None
            or QApplication.mouseButtons() != Qt.NoButton
            or getattr(self, "_switching_position", False)
            or getattr(self, "_loading_in_progress", False)
        )

    def _autosave(self) -> None:
        """Run the Ctrl+S save on the timer; retry in 30 s while busy."""
        if not getattr(self, "_autosave_on", False):
            return
        if self._autosave_busy():
            self._autosave_retry.start()
            return
        if (
            not getattr(self, "folder_list", None)
            or getattr(self, "track_df", None) is None
        ):
            self.stop_autosave()
            return
        self._autosave_retry.stop()
        start_autosave_deadline(IORELOAD.AUTOSAVE_MAX_WAIT_S)
        try:
            self.on_save_clicked()
            LOG.info("[autosave] saved")
        except Exception:
            LOG.exception("[autosave] save failed")
        finally:
            end_autosave_deadline()

    def _open_autosave_dialog(self) -> None:
        """Turn autosave on or off and set its interval."""
        if not self._experiment_loaded():
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Autosave")
        on_box = QCheckBox("Turn on autosave")
        on_box.setChecked(self._autosave_on)
        on_box.setToolTip(TOOLTIPSTEXT.AUTOSAVE_ON)
        minutes = QSpinBox()
        minutes.setRange(1, 120)
        minutes.setSuffix(" min")
        minutes.setValue(self._autosave_minutes)
        minutes.setToolTip(TOOLTIPSTEXT.AUTOSAVE_MINUTES)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form = QFormLayout(dlg)
        form.addRow(on_box)
        form.addRow("Save every", minutes)
        form.addRow(buttons)
        if not dlg.exec_():
            return
        self._autosave_minutes = minutes.value()
        if on_box.isChecked() and self._experiment_loaded():
            self._autosave_on = True
            self._autosave_timer.start(self._autosave_minutes * 60_000)
            self._update_autosave_entry()
        else:
            self.stop_autosave()

    def stop_autosave(self) -> None:
        """Turn autosave off (experiment change, Cytometric Analysis, close)."""
        self._autosave_on = False
        for timer in (
            getattr(self, "_autosave_timer", None),
            getattr(self, "_autosave_retry", None),
        ):
            if timer is not None:
                with contextlib.suppress(RuntimeError):
                    timer.stop()
        self._update_autosave_entry()

    def open_cytometric_analysis(self) -> None:
        """Leave Curation Mode for Cytometric Analysis, guarding against data loss.

        If a curation dataset is loaded, asks whether to save it first. The
        loaded dataset is then cleared so a later Save can't mix stale
        curation state into a cytometric-analysis run.
        """
        if not getattr(self, "folder_list", None):
            open_experiment_loader_window(self)
            return

        dlg = QMessageBox(self)
        dlg.setWindowTitle("Switch to Cytometric Analysis")
        dlg.setText("Switch to Cytometric Analysis")
        dlg.setInformativeText("Save the data and close Curation Mode?")
        dlg.setIcon(QMessageBox.Warning)

        btn_save = dlg.addButton("Switch and\nSave", QMessageBox.AcceptRole)
        btn_discard = dlg.addButton(
            "Switch without\nsaving", QMessageBox.DestructiveRole
        )
        btn_cancel = dlg.addButton("Cancel", QMessageBox.RejectRole)
        dlg.setDefaultButton(btn_cancel)
        dlg.setEscapeButton(btn_cancel)

        apply_dialog_platform_style(dlg)

        all_buttons = (btn_save, btn_discard, btn_cancel)
        button_size = all_buttons[0].sizeHint()
        for button in all_buttons[1:]:
            button_size = button_size.expandedTo(button.sizeHint())
        for button in all_buttons:
            button.setMinimumSize(button_size)

        try:
            dlg.exec_()
        except AttributeError:
            dlg.exec()

        clicked = dlg.clickedButton()
        if clicked is not btn_save and clicked is not btn_discard:
            return

        if clicked is btn_save:
            try:
                self.on_save_clicked()
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                AttributeError,
                TypeError,
            ):
                LOG.exception("[cytometric] save before switching failed")
                QMessageBox.warning(
                    self,
                    "Save failed",
                    "Your data could not be saved, so Curation Mode "
                    "stays open. See the log for details.",
                )
                return

        stop_position_preloader(self)
        getattr(self, "stop_autosave", lambda: None)()
        self.track_df = None
        self.filtered_df = None
        self.df_subset = None
        self.folder_list = []
        self.folder = None
        self.tracking_path = None
        self._clear_curation_ui()

        open_experiment_loader_window(self)

    def _clear_curation_ui(self) -> None:
        """Blank the viewers, dynamics plots, and ID tree after data was cleared.

        Makes the switch away from Curation Mode visible instead of leaving
        the last session's images/plots/tree on screen.
        """
        self.ident = None
        self.unique_ids = None
        self.unique_outliers_ids = None
        self.current_ident_index = 0
        self.current_TrackNumber_plot = None
        self.current_time_index = 0
        self.current_outlier_index = 0

        if getattr(self, "tree_widget", None) is not None:
            self.tree_widget.clear()

        for viewer in (
            getattr(self, "viewer_1", None),
            getattr(self, "viewer_2", None),
        ):
            if viewer is not None:
                with contextlib.suppress(
                    RuntimeError, AttributeError, TypeError
                ):
                    viewer.layers.clear()
                    self.add_empty_segmentation_image_layer(viewer)
        self._viewers_dirty = False

        _, _, max_plots = _plot_counts(self)
        _clear_all_rows(self, max_plots)
        lineage_tree(self)
        self._refresh_all_row_igt()
        self._refresh_all_row_summaries()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Confirm exit with Close/Save & Close/Cancel.

        Close releases the session resources and quits, Save & Close saves
        first and then quits, Cancel only dismisses the popup.
        """
        dlg = QMessageBox(self)
        dlg.setWindowTitle("Confirm Exit")
        dlg.setText("Are you sure you want to close SECQUOIA?")
        dlg.setInformativeText("Any unsaved changes will be lost.")
        dlg.setIcon(QMessageBox.Warning)

        btn_yes = dlg.addButton("Close", QMessageBox.AcceptRole)
        btn_export = dlg.addButton("Save && Close", QMessageBox.ActionRole)
        btn_no = dlg.addButton("Cancel", QMessageBox.RejectRole)
        dlg.setDefaultButton(btn_no)
        dlg.setEscapeButton(btn_no)

        apply_dialog_platform_style(dlg)

        try:
            dlg.exec_()
        except AttributeError:
            dlg.exec()

        clicked = dlg.clickedButton()

        if clicked is not btn_yes and clicked is not btn_export:
            event.ignore()
            return

        if clicked is btn_export:
            try:
                self.on_save_clicked()
            except (
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                AttributeError,
                TypeError,
            ):
                LOG.exception("[close] save before exit failed")
                QMessageBox.warning(
                    self,
                    "Save failed",
                    "Your data could not be saved, so SECQUOIA stays "
                    "open. See the log for details.",
                )
                event.ignore()
                return

        try:
            detach_cell_inspector(self)
            stop_position_preloader(self)
            getattr(self, "stop_autosave", lambda: None)()
            cleanup_memmaps(self)
        except (RuntimeError, AttributeError, TypeError) as e:
            LOG.warning("[close] cleanup warning: %s", e)

        event.accept()

    def export_all(self) -> None:
        """Export tracking data, project state, and masks."""
        save_track_df(self)
        save_project_state(self)
        if self.tracking_format == "tTt":
            self.clt_parser.export_quantifications_to_clt(
                df=self.track_df,
                user=self.user,
                output_root=self.tracking_path,
                t_offset=t_rebase_offset(self),
            )
        save_masks_incremental(self)

    def _after_show(self) -> None:
        """Maximize the window and finalize layout sizing."""
        self.setWindowState(Qt.WindowMaximized)
        self.main_layout.activate()
        self._set_splitter_equal_soon()

    def _force_max_layout(self, ratio: float = 0.30) -> None:
        """Force Qt to recompute the window layout without changing window state."""
        self.setUpdatesEnabled(False)

        self.main_layout.invalidate()
        self.main_layout.activate()
        QApplication.processEvents()

        self._apply_splitter_sizes(ratio)

    def _apply_splitter_sizes(self, ratio: float = 0.30) -> None:
        """Adjust the splitter sizes according to the current window width."""
        if hasattr(self, "splitter") and self.splitter is not None:
            total_width = max(1, self.width())
            left_width = int(ratio * total_width)
            right_width = max(1, total_width - left_width)
            self.splitter.setSizes([left_width, right_width])

        self.main_layout.activate()
        self.updateGeometry()
        self.setUpdatesEnabled(True)

    def update_window_title(self) -> None:
        """Update the window title according to the current position."""
        experiment_name = getattr(self, "experiment_name", "Unknown")

        position_number = position_number_at_current_index(self)
        if position_number is None:
            self.setWindowTitle(f"SECQUOIA - {experiment_name}")
            return

        self.setWindowTitle(
            f"SECQUOIA - {experiment_name} - Position {position_number}"
        )

    def on_checkbox_toggled(
        self, button: QAbstractButton, checked: bool
    ) -> None:
        """Update the tree list when the filter checkbox changes."""
        if not checked:
            return
        if button is self.ALL:
            update_list(self)
        elif button is self.Outliers:
            _update_outlier_list(self)
