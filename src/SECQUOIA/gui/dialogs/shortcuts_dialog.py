"""Window where the user changes the keyboard shortcuts of the main window.

The window lists every action by section. The user picks an action, sees its
keys, and adds a key (pressed in a key box) or removes one. A key already used
by another action is refused with a red message naming that action; a key that
napari also uses is accepted with an orange warning. Changes stay inside the
window until OK; OK saves only the actions that differ from the defaults and
applies them at once; Cancel changes nothing.

3D update (Module 16): new module. A key napari cannot read is refused for viewer actions, and Reset action is refused with a red message when a default key now belongs to another action.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from SECQUOIA.gui.main_window import shortcuts as sc

_RED = "color: #ff6b6b;"
_ORANGE = "color: #ffb02e;"


class ShortcutsDialog(QDialog):
    """Edit a private copy of the keys of every active action."""

    def __init__(self, keys: Mapping[str, Sequence[str]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.resize(560, 620)
        self._keys: dict[str, tuple[str, ...]] = {}
        for action in sc.active_actions():
            given = keys.get(action.id, action.default_keys)
            self._keys[action.id] = tuple(
                k for k in (sc.normalize_key(x) for x in given) if k
            )
        self._selected: str | None = None
        self._rows: dict[str, QTreeWidgetItem] = {}

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Action", "Keys"])
        sections: dict[str, QTreeWidgetItem] = {}
        for action in sc.active_actions():
            top = sections.get(action.section)
            if top is None:
                top = QTreeWidgetItem(self.tree, [action.section])
                top.setExpanded(True)
                sections[action.section] = top
            row = QTreeWidgetItem(top, [action.text, ""])
            row.setData(0, Qt.UserRole, action.id)
            self._rows[action.id] = row
            self._refresh_row(action.id)
        self.tree.setColumnWidth(0, 320)
        self.tree.currentItemChanged.connect(self._on_current_changed)

        self.key_edit = QKeySequenceEdit()
        self.key_edit.setMaximumSequenceLength(1)
        self.add_button = QPushButton("Add key")
        self.remove_button = QPushButton("Remove key")
        self.reset_button = QPushButton("Reset action")
        self.reset_all_button = QPushButton("Reset all")
        self.keys_list = QListWidget()
        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )

        self.add_button.clicked.connect(self._on_add_clicked)
        self.remove_button.clicked.connect(self._on_remove_clicked)
        self.reset_button.clicked.connect(self.reset_action)
        self.reset_all_button.clicked.connect(self.reset_all)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        edit_row = QHBoxLayout()
        edit_row.addWidget(QLabel("New key:"))
        edit_row.addWidget(self.key_edit)
        edit_row.addWidget(self.add_button)
        edit_row.addWidget(self.remove_button)
        edit_row.addWidget(self.reset_button)
        bottom = QHBoxLayout()
        bottom.addWidget(self.reset_all_button)
        bottom.addStretch(1)
        bottom.addWidget(self.buttons)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree, 3)
        layout.addLayout(edit_row)
        layout.addWidget(self.keys_list, 1)
        layout.addWidget(self.message)
        layout.addLayout(bottom)

    # -- helpers -----------------------------------------------------------
    def _refresh_row(self, action_id: str) -> None:
        """Show the action's keys in the second column of its tree row."""
        self._rows[action_id].setText(
            1, ", ".join(sc.display_key(k) for k in self._keys[action_id])
        )

    def _refresh_list(self) -> None:
        """Show the selected action's keys in the key list."""
        self.keys_list.clear()
        if self._selected is None:
            return
        for key in self._keys[self._selected]:
            item = QListWidgetItem(sc.display_key(key))
            item.setData(Qt.UserRole, key)
            self.keys_list.addItem(item)

    def _show_message(self, text: str, style: str = "") -> None:
        """Set the message line (empty text clears it)."""
        self.message.setStyleSheet(style)
        self.message.setText(text)

    def _on_current_changed(self, current, _previous) -> None:
        """Select the action of the clicked tree row (section rows select nothing)."""
        action_id = current.data(0, Qt.UserRole) if current else None
        if action_id:
            self.select_action(action_id)

    def _on_add_clicked(self) -> None:
        """Add the key typed in the key box, then empty the box."""
        key = self.key_edit.keySequence().toString(QKeySequence.PortableText)
        self.add_key(key)
        self.key_edit.clear()

    def _on_remove_clicked(self) -> None:
        """Remove the key selected in the key list."""
        item = self.keys_list.currentItem()
        if item is not None:
            self.remove_key(item.data(Qt.UserRole))

    # -- public ------------------------------------------------------------
    def select_action(self, action_id: str) -> None:
        """Select an action: show its keys and clear the message."""
        self._selected = action_id
        row = self._rows[action_id]
        if self.tree.currentItem() is not row:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(row)
            self.tree.blockSignals(False)
        self._refresh_list()
        self._show_message("")

    def add_key(self, key: str) -> bool:
        """Add a key to the selected action; return False when it is refused."""
        if self._selected is None:
            return False
        key = sc.normalize_key(key)
        if not key or key in self._keys[self._selected]:
            return False
        other = sc.find_conflict(self._selected, key, self._keys)
        shown = sc.display_key(key)
        if (
            other is None
            and sc.get_action(self._selected).scope == sc.VIEWER
            and not sc.napari_can_read(key)
        ):
            self._show_message(
                f"{shown} cannot be used in the viewers. Choose another key.",
                _RED,
            )
            return False
        if other is not None:
            self._show_message(
                f'{shown} is already used by "{other.text}". Choose another key.',
                _RED,
            )
            return False
        self._keys[self._selected] = (*self._keys[self._selected], key)
        self._refresh_row(self._selected)
        self._refresh_list()
        name = sc.napari_action_for(key)
        if name:
            self._show_message(
                f'{shown} is also napari\'s "{name}" in the viewers.', _ORANGE
            )
        else:
            self._show_message("")
        return True

    def remove_key(self, key: str) -> None:
        """Remove a key from the selected action."""
        if self._selected is None:
            return
        key = sc.normalize_key(key)
        self._keys[self._selected] = tuple(
            k for k in self._keys[self._selected] if k != key
        )
        self._refresh_row(self._selected)
        self._refresh_list()
        self._show_message("")

    def reset_action(self) -> None:
        """Give the selected action its default keys back."""
        if self._selected is None:
            return
        defaults = tuple(sc.get_action(self._selected).default_keys)
        for key in defaults:
            other = sc.find_conflict(self._selected, key, self._keys)
            if other is not None:
                self._show_message(
                    f'{sc.display_key(key)} is already used by "{other.text}". Choose another key.',
                    _RED,
                )
                return
        self._keys[self._selected] = defaults
        self._refresh_row(self._selected)
        self._refresh_list()
        self._show_message("")

    def reset_all(self) -> None:
        """Give every active action its default keys back."""
        defaults = sc.default_keys()
        for action_id in self._keys:
            self._keys[action_id] = tuple(defaults[action_id])
            self._refresh_row(action_id)
        self._refresh_list()
        self._show_message("")

    def keys(self) -> dict[str, tuple[str, ...]]:
        """Return a copy of the dialog's keys."""
        return dict(self._keys)


def open_shortcuts_dialog(main_window) -> None:
    """Open the window; on OK save the changes and apply them at once."""
    dlg = ShortcutsDialog(
        getattr(main_window, "_shortcut_keys", None) or sc.load_user_keys(),
        main_window,
    )
    if dlg.exec() == QDialog.Accepted:
        # Only the listed actions are saved: a hidden developer-only action
        # keeps its saved value.
        sc.save_user_keys(dlg.keys())
        main_window.apply_shortcuts()
