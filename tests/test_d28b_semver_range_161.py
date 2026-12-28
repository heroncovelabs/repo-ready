import pytest

from repo_ready.d28b_semver_range_161 import (
    Comparator,
    SemverRangeError,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
)

RELEASES = [
    "0.0.1",
    "0.0.2",
    "0.1.0",
    "0.1.5",
    "0.2.0",
    "1.0.0",
    "1.2.3",
    "1.2.9",
    "1.3.0",
    "1.10.0",
    "2.0.0",
]


def _strs(versions):
    return [str(v) for v in versions]


def test_parse_version():
    assert parse_version("3.2.1") == Version(3, 2, 1)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


def test_version_ordering_is_numeric():
    assert parse_version("1.10.0") > parse_version("1.2.0")
    assert sorted([Version(1, 0, 10), Version(1, 0, 2)]) == [
        Version(1, 0, 2),
        Version(1, 0, 10),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "1",
        "1.0",
        "1.0.0.0",
        "v1.0.0",
        "01.0.0",
        "1.00.0",
        "1.0.x",
        "-1.0.0",
        "1.0.0-rc.1",
        "1.0.0+build",
        " 1.0.0",
        "1.0.0 ",
        "1..0",
        "١.٠.٠",
    ],
)
def test_parse_version_rejects_malformed(bad):
    with pytest.raises(SemverRangeError):
        parse_version(bad)


@pytest.mark.parametrize("bad", [None, 1, 1.0, b"1.0.0", (1, 0, 0)])
def test_parse_version_rejects_non_string(bad):
    with pytest.raises(TypeError):
        parse_version(bad)


def test_version_validates_fields():
    with pytest.raises(SemverRangeError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, "0", 0)
    with pytest.raises(TypeError):
        Version(True, 0, 0)


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ">=1.2.3 <2.0.0"),
        ("^0.2.3", ">=0.2.3 <0.3.0"),
        ("^0.0.3", ">=0.0.3 <0.0.4"),
        ("^0.0.0", ">=0.0.0 <0.0.1"),
        ("~1.2.3", ">=1.2.3 <1.3.0"),
        ("~0.0.5", ">=0.0.5 <0.1.0"),
        (">=1.0.0", ">=1.0.0"),
        ("<2.0.0", "<2.0.0"),
        (">=1.0.0 <1.5.0", ">=1.0.0 <1.5.0"),
        ("  ^1.0.0\t<1.3.0 ", ">=1.0.0 <2.0.0 <1.3.0"),
    ],
)
def test_parse_range_expands_terms(spec, expected):
    assert str(parse_range(spec)) == expected


def test_parse_range_structure():
    assert parse_range("~1.2.3") == VersionRange(
        (
            Comparator(">=", Version(1, 2, 3)),
            Comparator("<", Version(1, 3, 0)),
        )
    )


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "1.2.3",
        "=1.2.3",
        ">1.2.3",
        "<=1.2.3",
        "^",
        "^ 1.2.3",
        "^1.2",
        "~v1.2.3",
        "^^1.2.3",
        ">=1.0.0 junk",
        "^1.0.0 || ^2.0.0",
        "1.0.0 - 2.0.0",
        "^1.x",
        "*",
    ],
)
def test_parse_range_rejects_malformed(bad):
    with pytest.raises(SemverRangeError):
        parse_range(bad)


@pytest.mark.parametrize("bad", [None, 1, ["^1.0.0"]])
def test_parse_range_rejects_non_string(bad):
    with pytest.raises(TypeError):
        parse_range(bad)


def test_comparator_and_range_validation():
    with pytest.raises(SemverRangeError):
        Comparator("^", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator(">=", "1.0.0")
    with pytest.raises(SemverRangeError):
        VersionRange(())


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0", "1.10.0"]),
        ("^0.1.0", ["0.1.0", "0.1.5"]),
        ("^0.0.1", ["0.0.1"]),
        ("~1.2.3", ["1.2.3", "1.2.9"]),
        ("~0.1.0", ["0.1.0", "0.1.5"]),
        (">=1.3.0", ["1.3.0", "1.10.0", "2.0.0"]),
        ("<0.1.0", ["0.0.1", "0.0.2"]),
        (">=0.1.5 <1.2.3", ["0.1.5", "0.2.0", "1.0.0"]),
        ("^1.0.0 <1.3.0", ["1.0.0", "1.2.3", "1.2.9"]),
    ],
)
def test_resolve_versions(spec, expected):
    assert _strs(resolve_versions(spec, RELEASES)) == expected


def test_boundaries_inclusive_lower_exclusive_upper():
    assert _strs(resolve_versions(">=1.0.0 <2.0.0", ["0.9.9", "1.0.0", "1.99.99", "2.0.0"])) == [
        "1.0.0",
        "1.99.99",
    ]


def test_contradictory_range_matches_nothing():
    assert resolve_versions(">=2.0.0 <1.0.0", RELEASES) == []


def test_empty_versions():
    assert resolve_versions("^1.0.0", []) == []
    assert max_satisfying("^1.0.0", []) is None


def test_resolution_is_sorted_deduplicated_and_order_independent():
    shuffled = ["1.10.0", "1.2.3", "1.3.0", "1.2.3", "1.2.9"]
    result = resolve_versions("^1.0.0", shuffled)
    assert _strs(result) == ["1.2.3", "1.2.9", "1.3.0", "1.10.0"]
    assert resolve_versions("^1.0.0", reversed(shuffled)) == result


def test_accepts_parsed_objects_and_generators():
    version_range = parse_range("~1.2.0")
    versions = (parse_version(v) for v in ["1.2.0", "1.2.5", "1.3.0"])
    assert resolve_versions(version_range, versions) == [Version(1, 2, 0), Version(1, 2, 5)]


def test_malformed_candidate_raises_even_if_out_of_range():
    with pytest.raises(SemverRangeError):
        resolve_versions("^1.0.0", ["1.0.0", "v9.0.0"])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", None])


def test_max_satisfying():
    assert max_satisfying("^1.2.3", RELEASES) == Version(1, 10, 0)
    assert max_satisfying("~1.2.3", RELEASES) == Version(1, 2, 9)
    assert max_satisfying("^3.0.0", RELEASES) is None


def test_contains():
    version_range = parse_range("^0.2.0")
    assert version_range.contains(Version(0, 2, 7))
    assert not version_range.contains(Version(0, 3, 0))
    assert not version_range.contains(Version(0, 1, 9))
