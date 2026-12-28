import pytest

from repo_ready.d28b_semver_range_041 import (
    Comparator,
    Version,
    VersionRange,
    filter_satisfying,
    max_satisfying,
    parse_range,
    parse_version,
)

RELEASES = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.2.3", "1.2.9", "1.3.0", "2.0.0"]


def _strs(versions):
    return [str(version) for version in versions]


def test_parse_version_happy_path():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


@pytest.mark.parametrize(
    "text",
    ["", " ", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03", "1.2.3-rc.1",
     "1.2.3+build", " 1.2.3", "1.2.3 ", "1.2.3\n", "a.b.c", "-1.2.3", "1..3"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", ["1.2.3"]])
def test_parse_version_rejects_non_strings(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_version_validation_and_ordering():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, True, 0)
    with pytest.raises(TypeError):
        Version(1, 2, "3")
    assert Version(1, 10, 0) > Version(1, 9, 99)
    assert Version(2, 0, 0) > Version(1, 99, 99)


@pytest.mark.parametrize(
    ("text", "lower", "upper"),
    [
        ("^1.2.3", "1.2.3", "2.0.0"),
        ("^0.2.3", "0.2.3", "0.3.0"),
        ("^0.0.3", "0.0.3", "0.0.4"),
        ("^0.0.0", "0.0.0", "0.0.1"),
        ("~1.2.3", "1.2.3", "1.3.0"),
        ("~0.0.3", "0.0.3", "0.1.0"),
    ],
)
def test_caret_and_tilde_bounds(text, lower, upper):
    (comparator,) = parse_range(text).comparators
    assert comparator.bounds() == (parse_version(lower), parse_version(upper))


def test_open_ended_bounds():
    assert parse_range(">=1.0.0").comparators[0].bounds() == (Version(1, 0, 0), None)
    assert parse_range("<1.0.0").comparators[0].bounds() == (None, Version(1, 0, 0))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0"]),
        ("^0.2.3", ["0.2.3", "0.2.9"]),
        ("^0.0.3", ["0.0.3"]),
        ("~1.2.3", ["1.2.3", "1.2.9"]),
        (">=1.3.0", ["1.3.0", "2.0.0"]),
        ("<0.2.3", ["0.0.3", "0.0.4"]),
        (">=0.2.9 <1.2.9", ["0.2.9", "0.3.0", "1.2.3"]),
        ("  >=1.0.0\t<2.0.0  ", ["1.2.3", "1.2.9", "1.3.0"]),
    ],
)
def test_filter_satisfying(text, expected):
    assert _strs(filter_satisfying(RELEASES, text)) == expected


def test_boundaries_inclusive_lower_exclusive_upper():
    version_range = parse_range(">=1.0.0 <2.0.0")
    assert version_range.matches(Version(1, 0, 0))
    assert version_range.matches(Version(1, 99, 99))
    assert not version_range.matches(Version(2, 0, 0))
    assert not version_range.matches(Version(0, 99, 99))


def test_deterministic_sorted_and_deduplicated():
    shuffled = ["1.3.0", "1.2.3", "1.10.0", "1.2.3", "1.2.10", "1.2.9"]
    expected = ["1.2.3", "1.2.9", "1.2.10", "1.3.0", "1.10.0"]
    assert _strs(filter_satisfying(shuffled, "^1.0.0")) == expected
    assert _strs(filter_satisfying(reversed(shuffled), "^1.0.0")) == expected


def test_max_satisfying():
    assert max_satisfying(RELEASES, "^1.2.3") == Version(1, 3, 0)
    assert max_satisfying(RELEASES, "~0.2.0") == Version(0, 2, 9)
    assert max_satisfying(RELEASES, ">=3.0.0") is None


def test_empty_versions():
    assert filter_satisfying([], "^1.0.0") == []
    assert max_satisfying([], "^1.0.0") is None


def test_unsatisfiable_range_matches_nothing():
    assert filter_satisfying(RELEASES, ">=2.0.0 <1.0.0") == []


def test_accepts_prebuilt_range_and_round_trips():
    version_range = parse_range(">=1.2.3 <2.0.0")
    assert str(version_range) == ">=1.2.3 <2.0.0"
    assert parse_range(str(version_range)) == version_range
    assert max_satisfying(RELEASES, version_range) == Version(1, 3, 0)


def test_malformed_candidate_version_raises():
    with pytest.raises(ValueError):
        filter_satisfying(["1.2.3", "not-a-version"], "^1.0.0")


@pytest.mark.parametrize(
    "text",
    ["", "   ", "1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", "^", "~", ">= 1.2.3", "^1.2",
     "^v1.2.3", "~1.2.3-beta", ">=1.2.3 || <2.0.0", "^^1.2.3", "^1.2.3,<2.0.0"],
)
def test_parse_range_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_range(text)


def test_parse_range_rejects_non_string():
    with pytest.raises(TypeError):
        parse_range(None)


def test_dataclass_validation():
    with pytest.raises(ValueError):
        Comparator("=", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator(">=", "1.0.0")
    with pytest.raises(ValueError):
        VersionRange(())
