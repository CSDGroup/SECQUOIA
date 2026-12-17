"""The table of every main-window keyboard shortcut and the user's saved keys.

The module holds one list of actions (id, help text, help section, default
keys, scope and guard), the functions that read and save the user's own keys
in the SECQUOIA settings, and the helpers that turn keys into their Mac twins,
napari names and native display text, find conflicts, and keep help, menu and
tooltip texts in step with the current keys.

Keys are stored in Qt portable text (the same text on every system) under
``shortcuts/<action id>`` and shown to the user in native text.

3D update (Module 16): new module; the table of every main-window shortcut,
the user's saved keys, and the helpers that show keys in the help, the menus
and the tooltips.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from qtpy.QtGui import QKeySequence

from SECQUOIA.core.ground_truth import gt_annotation_mode
from SECQUOIA.gui.loading import experiment_paths

LOG = logging.getLogger(__name__)

WINDOW = "window"
VIEWER = "viewer"
SETTINGS_GROUP = "shortcuts"

_PORTABLE = QKeySequence.SequenceFormat.PortableText
_NATIVE = QKeySequence.SequenceFormat.NativeText


@dataclass(frozen=True)
class ShortcutAction:
    """One thing a key can do, with its default keys and where the key works."""

    id: str
    text: str
    section: str
    default_keys: tuple[str, ...]
    scope: str = WINDOW
    guard: bool = False
    developer_only: bool = False


_PM = "Project Management"
_VM = "View Menu Shortcuts"
_PN = "Position Navigation"
_TN = "Tree-IDs & Time Points Navigation"
_LT = "Lineage Tree Interactions"
_ME = "Mask Editing (Viewers)"
_CF = "Cell Fate Labeling"
_TB = "Tracking Toolbar"
_ON = "Outlier Navigation"
_AE = "Analysis and Export Tools"
_HP = "Help"
_GT = "Ground Truth Annotation (developer mode)"


def _a(
    id_, text, section, keys, scope=WINDOW, guard=False, developer_only=False
):
    """Build one table row (keys may be one text or a tuple of texts)."""
    if isinstance(keys, str):
        keys = (keys,)
    return ShortcutAction(
        id_, text, section, tuple(keys), scope, guard, developer_only
    )


ACTIONS: tuple[ShortcutAction, ...] = (
    _a("file.new", "Start a new project", _PM, "Ctrl+N"),
    _a("file.open", "Open a previous project", _PM, "Ctrl+O"),
    _a("file.save", "Save all data", _PM, "Ctrl+S"),
    _a("file.exit", "Exit SECQUOIA", _PM, "Esc"),
    _a("view.cell_inspector", "Open the Cell Inspector", _VM, "Ctrl+I"),
    _a(
        "view.lineage_params",
        "Open Lineage Tree parameters",
        _VM,
        "Ctrl+Shift+L",
        guard=True,
    ),
    _a(
        "view.channel_manager",
        "Open Channels & Masks manager",
        _VM,
        "Ctrl+Shift+C",
    ),
    _a(
        "view.plot_params",
        "Open Plot parameters",
        _VM,
        "Ctrl+Shift+D",
        guard=True,
    ),
    _a(
        "view.add_plot",
        "Add new Dynamics plot",
        _VM,
        "Ctrl+Shift+=",
        guard=True,
    ),
    _a(
        "view.remove_plot",
        "Remove Dynamics plot",
        _VM,
        "Ctrl+Shift+-",
        guard=True,
    ),
    _a(
        "view.time_marker",
        "Toggle Show Time Marker",
        _VM,
        "Ctrl+Shift+T",
        guard=True,
    ),
    _a("view.tracks", "Toggle Show Tracks", _VM, "Ctrl+Shift+K", guard=True),
    _a("view.ids", "Toggle Show IDs", _VM, "Ctrl+Shift+I", guard=True),
    _a(
        "view.tracking_bar",
        "Toggle Tracking bar",
        _VM,
        "Ctrl+Shift+B",
        guard=True,
    ),
    _a(
        "position.previous",
        "Previous position",
        _PN,
        "Ctrl+Shift+Left",
        guard=True,
    ),
    _a("position.next", "Next position", _PN, "Ctrl+Shift+Right", guard=True),
    _a("plane.next", "Next plane (3D)", _PN, "Ctrl+Shift+Up", guard=True),
    _a(
        "plane.next_viewer",
        "Next plane (3D), in the viewers",
        _PN,
        "PgUp",
        scope=VIEWER,
    ),
    _a(
        "plane.previous",
        "Previous plane (3D)",
        _PN,
        "Ctrl+Shift+Down",
        guard=True,
    ),
    _a(
        "plane.previous_viewer",
        "Previous plane (3D), in the viewers",
        _PN,
        "PgDown",
        scope=VIEWER,
    ),
    _a(
        "position.select",
        "Open Select Position window",
        _PN,
        "Ctrl+Shift+O",
        guard=True,
    ),
    _a("cell.next", "Next Tree-ID", _TN, "Down"),
    _a("cell.previous", "Previous Tree-ID", _TN, "Up"),
    _a("time.next", "Next time point", _TN, "Right"),
    _a("time.previous", "Previous time point", _TN, "Left"),
    _a(
        "cell.check",
        "Mark current Tree-ID as checked and jump to the next one",
        _TN,
        "0",
        guard=True,
    ),
    *(
        _a(
            f"channel.jump_{i}",
            f"Jump to channel w0{i}",
            _TN,
            f"Ctrl+{i}",
            guard=True,
        )
        for i in range(10)
    ),
    _a(
        "lineage.highlight_mode",
        "Activate painting/highlighting mode",
        _LT,
        "Ctrl+P",
        guard=True,
    ),
    _a(
        "lineage.highlight_color",
        "Change highlight colors",
        _LT,
        "Ctrl+Shift+P",
        guard=True,
    ),
    _a(
        "lineage.highlight_all",
        "Highlight entire tree",
        _LT,
        "Ctrl+A",
        guard=True,
    ),
    _a(
        "lineage.clear_highlights",
        "Clear all highlights",
        _LT,
        "Ctrl+Shift+A",
        guard=True,
    ),
    _a(
        "lineage.clear_paints",
        "Clear highlight paints",
        _LT,
        "Ctrl+Shift+R",
        guard=True,
    ),
    _a("lineage.reset_zoom", "Reset zoom", _LT, "Ctrl+Q", guard=True),
    _a("tool.erase", "Eraser tool", _ME, "1"),
    _a("tool.brush", "Paint tool", _ME, "2"),
    _a("tool.lasso", "Lasso tool", _ME, "3"),
    _a(
        "tool.toggle",
        "Toggle between Eraser & Paint",
        _ME,
        "Space",
        guard=True,
    ),
    _a("tool.pan", "Pan/Zoom tool", _ME, "6"),
    _a("brush.bigger", "Increase brush size", _ME, ("Alt+=", "Alt++")),
    _a("brush.smaller", "Decrease brush size", _ME, "Alt+-"),
    _a(
        "mask.grow",
        "Grow the selected mask by 1 px (Paint, Erase, Lasso)",
        _ME,
        "]",
        guard=True,
    ),
    _a(
        "mask.shrink", "Shrink the selected mask by 1 px", _ME, "[", guard=True
    ),
    _a("mask.show_all", "Show all masks", _ME, "Ctrl+M"),
    _a(
        "mask.show_current",
        "Show only current track's mask (undo Show all masks)",
        _ME,
        "Ctrl+Shift+M",
    ),
    _a("mask.new", "Create a new mask", _ME, "M"),
    _a("mask.undo", "Undo", _ME, "Ctrl+Z"),
    _a("mask.redo", "Redo", _ME, ("Ctrl+Shift+Z", "Ctrl+Y")),
    _a("fate.healthy", "Mark Healthy", _CF, "H"),
    _a("fate.dead", "Mark Dead", _CF, "D"),
    _a("fate.lost", "Mark Lost during tracking", _CF, "L"),
    _a("fate.out_of_focus", "Mark out of focus", _CF, "F"),
    _a("fate.low_signal", "Mark low signal", _CF, "K"),
    _a("fate.outlier", "Mark Outlier", _CF, "O"),
    _a("tracking.division", "Record cell division", _TB, "Ctrl+D"),
    _a(
        "outlier.next_id",
        "Jump to next Tree-ID with outlier or close mask",
        _ON,
        "Ctrl+Down",
        guard=True,
    ),
    _a(
        "outlier.previous_id",
        "Jump to previous Tree-ID with outlier or close mask",
        _ON,
        "Ctrl+Up",
        guard=True,
    ),
    _a(
        "outlier.next_point",
        "Next outlier or close mask in current Tree-ID",
        _ON,
        "Ctrl+Right",
        guard=True,
    ),
    _a(
        "outlier.previous_point",
        "Previous outlier or close mask in current Tree-ID",
        _ON,
        "Ctrl+Left",
        guard=True,
    ),
    _a(
        "outlier.parameters",
        "Show current outlier parameters",
        _ON,
        "Ctrl+Shift+H",
        guard=True,
    ),
    _a(
        "outlier.reset",
        "Reset all outliers and close-mask flags",
        _ON,
        "Ctrl+R",
    ),
    _a(
        "outlier.review",
        "Mark the flagged outlier or close mask as reviewed and jump to the next one",
        _ON,
        "C",
        guard=True,
    ),
    _a(
        "analysis.outlier_window",
        "Open Outlier Detection window",
        _AE,
        "Ctrl+H",
    ),
    _a(
        "analysis.cytometric", "Open Cytometric Analysis window", _AE, "Ctrl+F"
    ),
    _a(
        "export.images",
        "Open Export Single Images or Movies window",
        _AE,
        "Ctrl+E",
    ),
    _a("tools.ttt", "Open the tTt Data Format Transformer", _AE, "Ctrl+T"),
    _a("help.hotkeys", "Open this Hotkeys & Mouse window", _HP, "F1"),
    _a(
        "gt.accept",
        "Accept all open masks of the time point as assigned (Missed stays Missed) and jump to the next open time point",
        _GT,
        "X",
        guard=True,
        developer_only=True,
    ),
)

_BY_ID = {a.id: a for a in ACTIONS}


def active_actions() -> tuple[ShortcutAction, ...]:
    """Return ACTIONS without the developer-only ones when ground-truth mode is off."""
    if gt_annotation_mode() == 0:
        return tuple(a for a in ACTIONS if not a.developer_only)
    return ACTIONS


def get_action(action_id: str) -> ShortcutAction:
    """Return the action with this id (KeyError for an unknown id)."""
    return _BY_ID[action_id]


def default_keys() -> dict[str, tuple[str, ...]]:
    """Return every action id with its default keys."""
    return {a.id: a.default_keys for a in ACTIONS}


def normalize_key(key: str) -> str:
    """Return the key in Qt portable text, or '' when Qt cannot read it."""
    return QKeySequence.fromString(key, _PORTABLE).toString(_PORTABLE)


def _split_key(key: str) -> tuple[list[str], str]:
    """Split portable text into its modifier parts and its key part."""
    if key == "+":
        return [], "+"
    if key.endswith("++"):
        return key[:-2].split("+"), "+"
    if "+" not in key:
        return [], key
    head, last = key.rsplit("+", 1)
    return head.split("+"), last


def mac_twin(key: str) -> str | None:
    """Return the key with Ctrl and Meta swapped, or None when it has neither (or both)."""
    mods, last = _split_key(key)
    has_ctrl, has_meta = "Ctrl" in mods, "Meta" in mods
    if has_ctrl == has_meta:
        return None
    swap = {"Ctrl": "Meta", "Meta": "Ctrl"}
    return "+".join([*(swap.get(m, m) for m in mods), last])


def with_twins(keys: Iterable[str]) -> tuple[str, ...]:
    """Return the keys followed by their Meta/Ctrl twins, without duplicates."""
    keys = list(keys)
    out: list[str] = []
    for k in [*keys, *(mac_twin(k) for k in keys)]:
        if k and k not in out:
            out.append(k)
    return tuple(out)


_NAPARI_NAMES = {
    "PgUp": "PageUp",
    "PgDown": "PageDown",
    "Esc": "Escape",
    "Return": "Enter",
    "Del": "Delete",
    "Ins": "Insert",
}


def napari_key(key: str) -> str:
    """Return the key written the way napari's bind_key reads it."""
    mods, last = _split_key(key)
    return "+".join([*mods, _NAPARI_NAMES.get(last, last)])


def display_key(key: str) -> str:
    """Return the key in the user's own system words (native text)."""
    return QKeySequence.fromString(key, _PORTABLE).toString(_NATIVE)


def _as_keys(value) -> list | None:
    """Turn a stored value into a list of texts (None when it is unusable)."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list | tuple):
        return list(value)
    return None


def load_user_keys() -> dict[str, tuple[str, ...]]:
    """Return every action id with the user's keys (the defaults where nothing is saved)."""
    keys = default_keys()
    saved: set[str] = set()
    s = experiment_paths._settings()
    s.beginGroup(SETTINGS_GROUP)
    try:
        entries = [(name, s.value(name)) for name in s.childKeys()]
    finally:
        s.endGroup()
    for name, value in entries:
        if name not in _BY_ID:
            LOG.warning(
                "Ignoring the saved shortcut of unknown action %r", name
            )
            continue
        if _BY_ID[name].developer_only and gt_annotation_mode() == 0:
            continue
        texts = _as_keys(value)
        normalized = (
            [normalize_key(t) for t in texts if isinstance(t, str)]
            if texts is not None
            else []
        )
        if (
            texts is None
            or len(normalized) != len(texts)
            or not all(normalized)
        ):
            LOG.warning(
                "The saved keys of action %r cannot be read; using the defaults",
                name,
            )
            continue
        keys[name] = tuple(normalized)
        saved.add(name)
    for name in sorted(saved):
        if not _BY_ID[name].developer_only:
            continue
        others = set(
            with_twins(k for n in saved if n != name for k in keys[n])
        )
        if set(with_twins(keys[name])) & others:
            LOG.warning(
                "The saved key of developer action %r is also saved on another action; using the default",
                name,
            )
            keys[name] = _BY_ID[name].default_keys
            saved.discard(name)
    taken = set(with_twins(k for n in saved for k in keys[n]))
    for a in active_actions():
        if a.id in saved:
            continue
        kept = tuple(k for k in keys[a.id] if not set(with_twins([k])) & taken)
        if kept != keys[a.id]:
            LOG.warning(
                "Action %r lost a default key that the user gave to another action",
                a.id,
            )
            keys[a.id] = kept
    return keys


def save_user_keys(keys: Mapping[str, Sequence[str]]) -> None:
    """Save only the actions whose keys differ from the defaults."""
    s = experiment_paths._settings()
    for a in ACTIONS:
        if a.id not in keys:
            continue
        current = [normalize_key(k) for k in keys[a.id]]
        name = f"{SETTINGS_GROUP}/{a.id}"
        if tuple(current) == a.default_keys:
            s.remove(name)
        else:
            s.setValue(name, current)
    s.sync()


def find_conflict(
    action_id: str, key: str, keys: Mapping[str, Sequence[str]]
) -> ShortcutAction | None:
    """Return another active action that already uses this key (or its twin)."""
    wanted = set(with_twins([key]))
    for a in active_actions():
        if a.id != action_id and wanted & set(with_twins(keys.get(a.id, ()))):
            return a
    return None


def _napari_shortcuts() -> dict[str, list]:
    """Return napari's own shortcuts (read only); napari is imported only here."""
    from napari.settings import get_settings

    return dict(get_settings().shortcuts.shortcuts)


def napari_can_read(key: str) -> bool:
    """Return True if napari reads this key (it turns some keys into its empty key); napari is imported only here."""
    from napari.utils.key_bindings import coerce_keybinding

    # napari raises different errors for keys it cannot read.
    try:
        text = str(coerce_keybinding(napari_key(key)))
    except Exception:  # noqa: BLE001
        return False
    return bool(text) and not text.endswith("+")


def napari_action_for(key: str) -> str | None:
    """Return the name of the napari action that uses this key, or None."""
    wanted = normalize_key(key)
    if not wanted:
        return None
    for name, bindings in _napari_shortcuts().items():
        if any(normalize_key(str(b)) == wanted for b in bindings):
            return name.removeprefix("napari:").replace("_", " ")
    return None


_TEMPLATE_RE = re.compile(r"\{([a-z_]+\.[a-z0-9_]+)\}")


def fill_keys(template: str, keys: Mapping[str, Sequence[str]]) -> str:
    """Replace each {action id} by the first key of that action, or 'no key'."""

    def one(match: re.Match) -> str:
        if match.group(1) not in keys:
            return match.group(0)
        mine = keys[match.group(1)]
        return display_key(mine[0]) if mine else "no key"

    return _TEMPLATE_RE.sub(one, template)


def menu_text(
    base: str, action_id: str, keys: Mapping[str, Sequence[str]]
) -> str:
    """Return the menu text with the first key in brackets (no brackets without a key)."""
    mine = keys.get(action_id, ())
    return f"{base} ({display_key(mine[0])})" if mine else base


def _owner_keys(owner) -> Mapping[str, Sequence[str]]:
    """Return the owner's current keys, or the saved ones when it has none."""
    own = vars(owner).get("_shortcut_keys")
    return own if own is not None else load_user_keys()


def _apply(entry, keys) -> None:
    """Set one registered text from the keys."""
    widget, kind, text, action_id = entry
    if kind == "tip":
        widget.setToolTip(fill_keys(text, keys))
    else:
        widget.setText(menu_text(text, action_id, keys))


def _register(owner, entry) -> None:
    """Apply one text now and store it, replacing an earlier entry of the same widget."""
    _apply(entry, _owner_keys(owner))
    entries = vars(owner).setdefault("_key_texts", [])
    entries[:] = [
        e for e in entries if not (e[0] is entry[0] and e[1] == entry[1])
    ]
    entries.append(entry)


def show_key_tooltip(owner, widget, template: str) -> None:
    """Set the widget's tooltip now and register it to follow later key changes."""
    _register(owner, (widget, "tip", template, None))


def show_menu_key(owner, action, base: str, action_id: str) -> None:
    """Set the menu action's text now and register it to follow later key changes."""
    _register(owner, (action, "menu", base, action_id))


def refresh_key_texts(owner) -> None:
    """Set every registered text again from the owner's keys, dropping deleted widgets."""
    keys = owner._shortcut_keys
    alive = []
    for entry in vars(owner).get("_key_texts", []):
        try:
            _apply(entry, keys)
        except RuntimeError:
            continue
        alive.append(entry)
    vars(owner)["_key_texts"] = alive
