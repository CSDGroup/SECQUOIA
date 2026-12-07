"""Follow-up: the 3D feature lists leave out the flat-only features."""

from SECQUOIA.utils.plotting.feature_discovery import (
    _discover_features,
    feature_columns,
)

COLUMNS = [
    "t",
    "PerimeterMorphologyM1",
    "EccentricityM2",
    "OrientationM1",
    "VolumeMorphologyM1",
    "AreaMorphologyM1",
    "MeanNoBgCorrectedCh00M1",
]


def test_3d_feature_columns_drop_the_flat_only_ones():
    """In 3D the perimeter, eccentricity and orientation columns are left out, order kept."""
    assert feature_columns(COLUMNS, three_d=True) == [
        "t",
        "VolumeMorphologyM1",
        "AreaMorphologyM1",
        "MeanNoBgCorrectedCh00M1",
    ]


def test_2d_feature_columns_are_unchanged():
    """In 2D every column is kept."""
    assert feature_columns(COLUMNS, three_d=False) == COLUMNS


def test_3d_discovered_features_have_no_flat_only_feature():
    """The plot feature list built from 3D columns offers no flat-only feature."""
    defs = _discover_features(feature_columns(COLUMNS, three_d=True))
    assert not {"PerimeterMorphology", "Eccentricity", "Orientation"} & set(
        defs
    )
    assert "VolumeMorphology" in defs
