import pytest

from repo_ready.d28b_semver_range_101 import (
    Comparator,
    Version,
    VersionRange,
    matching_versions,
    max_satisfying,
    parse_range,
    parse_version,
)

RELEASES = ["0.0.1", "0.0.2", "0.1.0", "0.1.5", "0.2.0", "1.0.0", "1.2.3", "1.2.9", "1.3.0", "2.0.0"]


def test_parse_version():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


def test_version_orders_numerically():
    assert parse_version("1.10.0") > parse_version("1.2.0")
    assert sorted([Version(2, 0, 0), Version(0, 9, 9), Version(1, 0, 0)]) == [
        Version(0, 9, 9),
        Version(1, 0, 0),
        Version(2, 0, 0),
    ]


@pytest.mark.parametrize(
    "bad",
    ["", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.x", "-1.2.3", "1.2.3-rc1", "1.2.3+b1", " 1.2.3", "1.2.3\n"],
)
def test_parse_version_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


def test_parse_version_rejects_non_string():
    with pytest.raises(TypeError):
        parse_version(123)


def test_version_validates_fields():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, "2", 3)
    with pytest.raises(TypeError):
        Version(True, 0, 0)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("^1.2.3", ">=1.2.3 <2.0.0"),
        ("^0.2.3", ">=0.2.3 <0.3.0"),
        ("^0.0.3", ">=0.0.3 <0.0.4"),
        ("^0.0.0", ">=0.0.0 <0.0.1"),
        ("~1.2.3", ">=1.2.3 <1.3.0"),
        ("~0.0.1", ">=0.0.1 <0.1.0"),
        (">=1.0.0", ">=1.0.0"),
        ("<2.0.0", "<2.0.0"),
        (">=1.0.0 <1.3.0", ">=1.0.0 <1.3.0"),
        ("  ^1.0.0\t<1.2.0 ", ">=1.0.0 <2.0.0 <1.2.0"),
    ],
)
def test_parse_range_expands_terms(text, expected):
    assert str(parse_range(text)) == expected


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", "^", "^1.2", "~v1.2.3", ">= 1.2.3", "^1.2.3 || ^2.0.0", "^^1.2.3"],
)
def test_parse_range_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_range(bad)


def test_parse_range_rejects_non_string():
    with pytest.raises(TypeError):
        parse_range(None)


def test_comparator_rejects_unknown_operator():
    with pytest.raises(ValueError):
        Comparator(">", Version(1, 0, 0))


def test_range_boundaries():
    r = parse_range("^1.2.3")
    assert r.contains(Version(1, 2, 3))
    assert r.contains(Version(1, 99, 99))
    assert not r.contains(Version(1, 2, 2))
    assert not r.contains(Version(2, 0, 0))


def test_empty_version_range_matches_nothing():
    assert not VersionRange(()).contains(Version(0, 0, 0))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0"]),
        ("~1.2.3", ["1.2.3", "1.2.9"]),
        ("^0.1.0", ["0.1.0", "0.1.5"]),
        ("^0.0.1", ["0.0.1"]),
        (">=1.3.0", ["1.3.0", "2.0.0"]),
        ("<0.1.0", ["0.0.1", "0.0.2"]),
        (">=0.1.5 <1.0.0", ["0.1.5", "0.2.0"]),
        (">=2.0.0 <1.0.0", []),
    ],
)
def test_matching_versions(text, expected):
    assert matching_versions(text, RELEASES) == expected


def test_matching_versions_is_order_independent_and_deduplicated():
    shuffled = ["1.3.0", "1.2.3", "1.2.9", "1.2.3", "2.0.0"]
    assert matching_versions("^1.2.0", shuffled) == ["1.2.3", "1.2.9", "1.3.0"]
    assert matching_versions("^1.2.0", reversed(shuffled)) == ["1.2.3", "1.2.9", "1.3.0"]


def test_matching_versions_empty_candidates():
    assert matching_versions("^1.0.0", []) == []
    assert max_satisfying("^1.0.0", []) is None


def test_matching_versions_rejects_malformed_candidate():
    with pytest.raises(ValueError):
        matching_versions("^1.0.0", ["1.0.0", "not-a-version"])
    with pytest.raises(TypeError):
        matching_versions("^1.0.0", ["1.0.0", None])


def test_max_satisfying():
    assert max_satisfying("^1.0.0", RELEASES) == "1.3.0"
    assert max_satisfying("~0.1.0", RELEASES) == "0.1.5"
    assert max_satisfying("<0.0.1", RELEASES) is None
    assert max_satisfying(">=1.0.0", (v for v in RELEASES)) == "2.0.0"


def test_max_satisfying_rejects_malformed_range():
    with pytest.raises(ValueError):
        max_satisfying("", RELEASES)
