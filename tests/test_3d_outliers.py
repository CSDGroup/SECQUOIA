"""Outlier detection with 3D values (Module 7).

Checks that the 3D measurement columns can be used in outlier rules, that
2D rules are unchanged, and that the rules saved by the outlier window record
whether they were made for 2D or 3D data.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from SECQUOIA.config import CloseMaskSettings, Rule
from SECQUOIA.core.outlier_detection.detection import (
    RulesPack,
    resolve_feature_columns,
    run_threshold_rules,
    save_outlier_rules_to_disk,
)
from SECQUOIA.gui.outlier.detection.window import _resolve_feature_keys
from SECQUOIA.gui.outlier.rules import snapshot_outlier_ui_to_pack
from SECQUOIA.utils.plotting.feature_discovery import (
    _discover_features,
    feature_columns,
)

THREE_D_FEATURES = [
    "VolumeMorphology",
    "SphericityMorphology",
    "ZExtentMorphology",
    "TouchesZEdge",
    "ZMorphology",
]
FLAT_ONLY_FEATURES = ["PerimeterMorphology", "Eccentricity", "Orientation"]
COLUMNS_3D = [
    "AreaMorphologyM1",
    "PerimeterMorphologyM1",
    "EccentricityM1",
    "OrientationM1",
    *[f"{feat}M1" for feat in THREE_D_FEATURES],
    "MeanNoBgCorrectedCh01M1",
]
COLUMNS_2D = [
    "AreaMorphologyM1",
    "PerimeterMorphologyM1",
    "EccentricityM1",
    "OrientationM1",
    "MeanNoBgCorrectedCh01M1",
]


def _pack(rules, data=None) -> RulesPack:
    return RulesPack(
        version=1, m_n=1, ch_n=1, rules=rules, sliding_windows=[], data=data
    )


def _rule(feat, op, value) -> Rule:
    return Rule(feat=feat, masks=[1], channels=[], op1=op, val1=value)


def _rule_features(columns, *, three_d) -> list[str]:
    defs = _discover_features(feature_columns(columns, three_d=three_d))
    return _resolve_feature_keys(SimpleNamespace(_feature_defs=defs))


def test_the_3d_features_are_offered_for_rules_and_the_flat_ones_are_not():
    """In 3D the rule builder offers the five 3D features and hides the flat-only ones."""
    features = _rule_features(COLUMNS_3D, three_d=True)

    assert set(THREE_D_FEATURES) <= set(features)
    assert not set(FLAT_ONLY_FEATURES) & set(features)


def test_the_2d_rule_features_are_unchanged():
    """In 2D the rule builder offers every 2D feature, in column order."""
    assert _rule_features(COLUMNS_2D, three_d=False) == [
        "AreaMorphology",
        "PerimeterMorphology",
        "Eccentricity",
        "Orientation",
        "MeanNoBgCorrected",
    ]


def test_the_3d_columns_are_found_by_the_rules():
    """Each 3D feature resolves to its mask 1 column, with or without a channel filter."""
    df = pd.DataFrame({col: [1.0, 2.0] for col in COLUMNS_3D})

    for feat in THREE_D_FEATURES:
        assert resolve_feature_columns(df, feat, [1], None) == [f"{feat}M1"]
        assert resolve_feature_columns(df, feat, [1], ["01"]) == [f"{feat}M1"]


def test_a_z_extent_rule_flags_the_object_spanning_two_planes():
    """A rule ZExtentMorphology < 3 on mask 1 flags exactly the object spanning 2 planes."""
    df = pd.DataFrame({"ZExtentMorphologyM1": [4.0, 2.0, 3.0, 5.0]})

    out = run_threshold_rules(df, _pack([_rule("ZExtentMorphology", "<", 3)]))

    assert out["Outlier_detection"].tolist() == ["OK", "Outlier", "OK", "OK"]


def test_2d_rules_give_the_same_flags_as_before():
    """With 2D data, an area rule and a perimeter rule flag the same rows as before."""
    df = pd.DataFrame(
        {
            "AreaMorphologyM1": [100.0, 20.0, 300.0, 40.0],
            "PerimeterMorphologyM1": [40.0, 18.0, 90.0, 25.0],
        }
    )
    rules = [
        _rule("AreaMorphology", "<", 30),
        _rule("PerimeterMorphology", ">", 80),
    ]

    out = run_threshold_rules(df, _pack(rules))

    assert out["Outlier_detection"].tolist() == [
        "OK",
        "Outlier",
        "Outlier",
        "OK",
    ]


def test_a_rules_pack_keeps_the_dataset_type():
    """The dataset type is saved under "data" and read back unchanged."""
    pack = _pack([_rule("ZExtentMorphology", "<", 3)], data="3D")

    payload = json.loads(json.dumps(pack.to_dict()))

    assert payload["data"] == "3D"
    assert RulesPack.from_dict(payload) == pack


def test_the_rules_of_the_window_carry_the_dataset_type(dialog_main_window):
    """Rules built from the window are marked 2D for one plane and 3D for several."""
    dialog_main_window.z_values = [1]
    assert snapshot_outlier_ui_to_pack(dialog_main_window).data == "2D"

    dialog_main_window.z_values = [1, 2, 3]
    assert snapshot_outlier_ui_to_pack(dialog_main_window).data == "3D"


def test_a_saved_rules_file_carries_the_dataset_type(dialog_main_window):
    """The rules file saved for a 3D dataset contains "data": "3D"."""
    dialog_main_window.z_values = [1, 2, 3]
    payload = snapshot_outlier_ui_to_pack(dialog_main_window).to_dict()

    path = save_outlier_rules_to_disk(dialog_main_window, payload)

    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["data"] == "3D"


def _open_outlier_window(main_window, qtbot, *, three_d):
    from SECQUOIA.gui.outlier.detection.window import OutlierDetectionWindow

    main_window.z_values = [1, 2, 3] if three_d else [1]
    main_window.threshold = 5
    window = OutlierDetectionWindow(main_window)
    qtbot.addWidget(window)
    return window


def _write_rules_file(tmp_path, data):
    pack = RulesPack(
        version=1,
        m_n=2,
        ch_n=2,
        rules=[_rule("AreaMorphologyM1", ">", 50)],
        sliding_windows=[],
        close_masks=CloseMaskSettings(2.5, [1]),
        data=data,
    )
    path = tmp_path / f"rules_{data}.json"
    path.write_text(json.dumps(pack.to_dict()), encoding="utf-8")
    return path


def _choose_file(monkeypatch, path):
    from qtpy.QtWidgets import QFileDialog

    from SECQUOIA.gui.outlier.detection import load_tab

    class _ChooseFile:
        ExistingFile = QFileDialog.ExistingFile

        def __init__(self, *args):
            pass

        def setFileMode(self, mode):  # noqa: N802
            pass

        def exec_(self):
            return True

        def selectedFiles(self):  # noqa: N802
            return [str(path)]

    monkeypatch.setattr(load_tab, "QFileDialog", _ChooseFile)


def _record_messages(monkeypatch) -> list:
    from SECQUOIA.gui.outlier.detection import load_tab

    shown = []
    monkeypatch.setattr(
        load_tab.QMessageBox,
        "information",
        lambda parent, title, text, *args: shown.append((title, text)),
    )
    return shown


def _threshold_rows(window) -> list:
    return [
        (row["feat"].currentText(), row["val1"].value())
        for row in window.threshold_tab.rows_widgets
    ]


@pytest.mark.parametrize(("saved", "current"), [("3D", "2D"), ("2D", "3D")])
def test_a_rules_file_of_the_other_type_is_not_loaded(
    dialog_main_window, qtbot, tmp_path, monkeypatch, saved, current
):
    """A rules file saved for the other dataset type changes nothing and says why."""
    window = _open_outlier_window(
        dialog_main_window, qtbot, three_d=(current == "3D")
    )
    rows_before = _threshold_rows(window)
    distance_before = window.close_mask_tab.dist_spin.value()
    assert distance_before != 2.5
    window.tabs.setCurrentWidget(window.load_tab.page)
    _choose_file(monkeypatch, _write_rules_file(tmp_path, saved))
    shown = _record_messages(monkeypatch)

    window.load_tab._on_choose_clicked()

    assert shown == [
        (
            "Rules not loaded",
            (
                f"This rules file was saved for {saved} data and cannot be "
                f"used with this {current} dataset. Nothing was loaded."
            ),
        )
    ]
    assert _threshold_rows(window) == rows_before
    assert window.close_mask_tab.dist_spin.value() == distance_before
    assert window.tabs.currentWidget() is window.load_tab.page


@pytest.mark.parametrize("data", ["2D", "3D"])
def test_a_rules_file_of_the_same_type_loads(
    dialog_main_window, qtbot, tmp_path, monkeypatch, data
):
    """A rules file saved for the same dataset type loads as before, without a message."""
    window = _open_outlier_window(
        dialog_main_window, qtbot, three_d=(data == "3D")
    )
    _choose_file(monkeypatch, _write_rules_file(tmp_path, data))
    shown = _record_messages(monkeypatch)

    window.load_tab._on_choose_clicked()

    assert shown == []
    assert _threshold_rows(window) == [("AreaMorphologyM1", 50.0)]
    assert window.close_mask_tab.dist_spin.value() == 2.5
    assert window.tabs.currentWidget() is window.run_tab.page
