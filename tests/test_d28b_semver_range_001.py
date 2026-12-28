import pytest

from repo_ready.d28b_semver_range_001 import (
    Comparator,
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
    "2.1.0",
]


def _strs(versions):
    return [str(version) for version in versions]


# parse_version


def test_parse_version_happy_path():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)


def test_parse_version_large_components():
    assert parse_version("10.200.3000") == Version(10, 200, 3000)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-beta",
        "1.2.3+build",
        " 1.2.3",
        "1.2.3\n",
        "a.b.c",
        "-1.2.3",
        "1..3",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3", Version(1, 2, 3)])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_version_ordering_is_numeric():
    assert Version(1, 10, 0) > Version(1, 9, 9)
    assert sorted([Version(2, 0, 0), Version(0, 0, 1), Version(1, 0, 0)]) == [
        Version(0, 0, 1),
        Version(1, 0, 0),
        Version(2, 0, 0),
    ]


def test_version_str_round_trips():
    assert str(parse_version("3.14.159")) == "3.14.159"


def test_version_rejects_negative_and_non_int_components():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, "2", 3)
    with pytest.raises(TypeError):
        Version(True, 0, 0)


# parse_range


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ">=1.2.3 <2.0.0"),
        ("^0.2.3", ">=0.2.3 <0.3.0"),
        ("^0.0.3", ">=0.0.3 <0.0.4"),
        ("^0.0.0", ">=0.0.0 <0.0.1"),
        ("~1.2.3", ">=1.2.3 <1.3.0"),
        ("~0.0.3", ">=0.0.3 <0.1.0"),
        (">=1.0.0", ">=1.0.0"),
        ("<2.0.0", "<2.0.0"),
        (">=1.0.0 <1.5.0", ">=1.0.0 <1.5.0"),
    ],
)
def test_parse_range_expands_operators(spec, expected):
    assert str(parse_range(spec)) == expected


def test_parse_range_tolerates_surrounding_and_repeated_whitespace():
    assert parse_range("  >=1.0.0 \t <2.0.0  ") == parse_range(">=1.0.0 <2.0.0")


def test_parse_range_builds_comparators():
    assert parse_range("^1.2.3") == VersionRange(
        (Comparator(">=", Version(1, 2, 3)), Comparator("<", Version(2, 0, 0)))
    )


@pytest.mark.parametrize("spec", ["", "   ", "\t\n"])
def test_parse_range_rejects_empty(spec):
    with pytest.raises(ValueError, match="empty"):
        parse_range(spec)


@pytest.mark.parametrize(
    "spec",
    [
        "1.2.3",
        "=1.2.3",
        ">1.2.3",
        "<=1.2.3",
        "^",
        "~",
        ">=",
        "^1.2",
        "~1.x",
        "^v1.2.3",
        "^ 1.2.3",
        ">=1.0.0 || <0.5.0",
        "^1.2.3-beta",
        "*",
        "^^1.2.3",
    ],
)
def test_parse_range_rejects_malformed(spec):
    with pytest.raises(ValueError):
        parse_range(spec)


@pytest.mark.parametrize("value", [None, 1, ["^1.0.0"]])
def test_parse_range_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_range(value)


def test_range_and_comparator_validation():
    with pytest.raises(ValueError):
        VersionRange(())
    with pytest.raises(TypeError):
        VersionRange(("^1.0.0",))
    with pytest.raises(ValueError):
        Comparator(">", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator(">=", "1.0.0")
    with pytest.raises(TypeError):
        parse_range("^1.0.0").contains("1.0.0")


# boundaries


def test_caret_boundaries():
    version_range = parse_range("^1.2.3")
    assert not version_range.contains(Version(1, 2, 2))
    assert version_range.contains(Version(1, 2, 3))
    assert version_range.contains(Version(1, 99, 99))
    assert not version_range.contains(Version(2, 0, 0))


def test_tilde_boundaries():
    version_range = parse_range("~1.2.3")
    assert not version_range.contains(Version(1, 2, 2))
    assert version_range.contains(Version(1, 2, 3))
    assert version_range.contains(Version(1, 2, 99))
    assert not version_range.contains(Version(1, 3, 0))


def test_ge_is_inclusive_and_lt_is_exclusive():
    assert parse_range(">=1.0.0").contains(Version(1, 0, 0))
    assert not parse_range("<1.0.0").contains(Version(1, 0, 0))
    assert parse_range("<1.0.0").contains(Version(0, 99, 99))


def test_contradictory_range_matches_nothing():
    assert resolve_versions(">=2.0.0 <1.0.0", RELEASES) == []


# resolve_versions


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0", "1.10.0"]),
        ("^0.1.0", ["0.1.0", "0.1.5"]),
        ("^0.0.1", ["0.0.1"]),
        ("~1.2.0", ["1.2.3", "1.2.9"]),
        (">=2.0.0", ["2.0.0", "2.1.0"]),
        ("<0.1.0", ["0.0.1", "0.0.2"]),
        (">=1.0.0 <1.3.0", ["1.0.0", "1.2.3", "1.2.9"]),
        ("^1.0.0 <1.3.0", ["1.0.0", "1.2.3", "1.2.9"]),
        ("^3.0.0", []),
    ],
)
def test_resolve_versions(spec, expected):
    assert _strs(resolve_versions(spec, RELEASES)) == expected


def test_resolve_versions_is_order_independent_and_deduplicated():
    shuffled = list(reversed(RELEASES)) + ["1.2.3", "1.2.3"]
    assert resolve_versions("^1.0.0", shuffled) == resolve_versions("^1.0.0", RELEASES)
    assert _strs(resolve_versions("~1.2.3", ["1.2.9", "1.2.3", "1.2.9"])) == [
        "1.2.3",
        "1.2.9",
    ]


def test_resolve_versions_accepts_parsed_inputs():
    version_range = parse_range("^1.0.0")
    candidates = [Version(1, 5, 0), "1.0.0", Version(2, 0, 0)]
    assert resolve_versions(version_range, candidates) == [
        Version(1, 0, 0),
        Version(1, 5, 0),
    ]


def test_resolve_versions_accepts_generators():
    assert _strs(resolve_versions(">=2.0.0", (v for v in RELEASES))) == [
        "2.0.0",
        "2.1.0",
    ]


def test_resolve_versions_empty_candidates():
    assert resolve_versions("^1.0.0", []) == []


def test_resolve_versions_rejects_malformed_candidates_even_if_unmatched():
    with pytest.raises(ValueError):
        resolve_versions("^1.0.0", ["1.0.0", "9.9"])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", None])


def test_resolve_versions_rejects_bad_spec():
    with pytest.raises(ValueError):
        resolve_versions("", RELEASES)
    with pytest.raises(TypeError):
        resolve_versions(None, RELEASES)


# max_satisfying


def test_max_satisfying_picks_highest_numerically():
    assert max_satisfying("^1.0.0", RELEASES) == Version(1, 10, 0)
    assert max_satisfying("~1.2.0", RELEASES) == Version(1, 2, 9)


def test_max_satisfying_returns_none_without_match():
    assert max_satisfying("^5.0.0", RELEASES) is None
    assert max_satisfying("^1.0.0", []) is None
