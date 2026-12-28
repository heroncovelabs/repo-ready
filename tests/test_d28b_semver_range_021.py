import pytest

from repo_ready.d28b_semver_range_021 import (
    Comparator,
    SemverRangeError,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
)

RELEASES = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.2.2", "1.2.3",
            "1.2.9", "1.3.0", "1.9.9", "2.0.0", "2.1.0"]


def _strs(versions):
    return [str(v) for v in versions]


# --- parse_version ---------------------------------------------------------

def test_parse_version_happy_path():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


def test_parse_version_large_numbers():
    assert parse_version("999999999.0.1") == Version(999999999, 0, 1)


@pytest.mark.parametrize(
    "text",
    ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3",
     " 1.2.3", "1.2.3 ", "1.2.3\n", "1.2.3-beta", "1.2.3+build", "a.b.c", "1..3", "-1.2.3"],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(SemverRangeError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3"])
def test_parse_version_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_version_ordering_is_numeric():
    versions = [parse_version(v) for v in ["1.10.0", "1.2.0", "1.9.9", "0.99.99"]]
    assert _strs(sorted(versions)) == ["0.99.99", "1.2.0", "1.9.9", "1.10.0"]


def test_version_constructor_validation():
    with pytest.raises(SemverRangeError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, "2", 3)
    with pytest.raises(TypeError):
        Version(True, 0, 0)


def test_semver_range_error_is_value_error():
    assert issubclass(SemverRangeError, ValueError)


# --- parse_range -----------------------------------------------------------

def test_parse_range_single_and_compound():
    assert parse_range("^1.2.3") == VersionRange((Comparator("^", Version(1, 2, 3)),))
    compound = parse_range(">=1.0.0   <2.0.0")
    assert compound.comparators == (
        Comparator(">=", Version(1, 0, 0)),
        Comparator("<", Version(2, 0, 0)),
    )
    assert str(compound) == ">=1.0.0 <2.0.0"


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_parse_range_rejects_empty(text):
    with pytest.raises(SemverRangeError):
        parse_range(text)


@pytest.mark.parametrize(
    "text",
    ["1.2.3", ">1.2.3", "<=1.2.3", "=1.2.3", "^", "~", ">=", "^1.2", "~v1.2.3",
     "^ 1.2.3", ">=1.0.0 junk", "^^1.2.3", "^1.2.3-rc.1", "1.0.0 - 2.0.0",
     "^1.0.0 || ^2.0.0"],
)
def test_parse_range_rejects_malformed(text):
    with pytest.raises(SemverRangeError):
        parse_range(text)


def test_parse_range_rejects_non_string():
    with pytest.raises(TypeError):
        parse_range(None)


def test_direct_construction_validation():
    with pytest.raises(SemverRangeError):
        VersionRange(())
    with pytest.raises(SemverRangeError):
        Comparator(">", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator("^", "1.0.0")


# --- comparator semantics --------------------------------------------------

@pytest.mark.parametrize(
    ("spec", "lower", "upper"),
    [
        ("^1.2.3", "1.2.3", "2.0.0"),
        ("^0.2.3", "0.2.3", "0.3.0"),
        ("^0.0.3", "0.0.3", "0.0.4"),
        ("^0.0.0", "0.0.0", "0.0.1"),
        ("~1.2.3", "1.2.3", "1.3.0"),
        ("~0.0.3", "0.0.3", "0.1.0"),
    ],
)
def test_caret_and_tilde_bounds(spec, lower, upper):
    (comparator,) = parse_range(spec).comparators
    assert comparator.bounds() == (parse_version(lower), parse_version(upper))


def test_open_bounds():
    (gte,) = parse_range(">=1.0.0").comparators
    (lt,) = parse_range("<1.0.0").comparators
    assert gte.bounds() == (Version(1, 0, 0), None)
    assert lt.bounds() == (None, Version(1, 0, 0))


@pytest.mark.parametrize(
    ("spec", "version", "expected"),
    [
        (">=1.0.0", "1.0.0", True),
        (">=1.0.0", "0.9.9", False),
        ("<1.0.0", "1.0.0", False),
        ("<1.0.0", "0.9.9", True),
        ("<0.0.0", "0.0.0", False),
        ("^1.2.3", "1.2.3", True),
        ("^1.2.3", "1.99.99", True),
        ("^1.2.3", "2.0.0", False),
        ("^1.2.3", "1.2.2", False),
        ("~1.2.3", "1.2.99", True),
        ("~1.2.3", "1.3.0", False),
    ],
)
def test_matches_boundaries(spec, version, expected):
    assert parse_range(spec).matches(parse_version(version)) is expected


# --- resolution ------------------------------------------------------------

@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0", "1.9.9"]),
        ("^0.2.3", ["0.2.3", "0.2.9"]),
        ("^0.0.3", ["0.0.3"]),
        ("~1.2.3", ["1.2.3", "1.2.9"]),
        (">=2.0.0", ["2.0.0", "2.1.0"]),
        ("<0.2.3", ["0.0.3", "0.0.4"]),
        (">=1.2.3 <1.3.0", ["1.2.3", "1.2.9"]),
        ("^1.0.0 ~1.9.0", ["1.9.9"]),
    ],
)
def test_resolve_versions(spec, expected):
    assert _strs(resolve_versions(spec, RELEASES)) == expected


def test_resolve_is_deterministic_and_deduplicated():
    shuffled = list(reversed(RELEASES)) + ["1.2.3", "1.2.9"]
    assert resolve_versions("^1.2.3", shuffled) == resolve_versions("^1.2.3", RELEASES)
    assert _strs(resolve_versions("~1.2.3", shuffled)) == ["1.2.3", "1.2.9"]


def test_resolve_accepts_version_objects_and_parsed_range():
    version_range = parse_range("^1.0.0")
    candidates = [Version(1, 5, 0), "1.0.0", Version(1, 0, 0)]
    assert _strs(resolve_versions(version_range, candidates)) == ["1.0.0", "1.5.0"]


def test_resolve_empty_and_unsatisfiable():
    assert resolve_versions("^1.0.0", []) == []
    assert resolve_versions(">=2.0.0 <1.0.0", RELEASES) == []
    assert resolve_versions("^9.0.0", RELEASES) == []


def test_resolve_rejects_malformed_candidate():
    with pytest.raises(SemverRangeError):
        resolve_versions("^1.0.0", ["1.0.0", "1.0"])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", None])


def test_resolve_rejects_malformed_range():
    with pytest.raises(SemverRangeError):
        resolve_versions("", RELEASES)


def test_max_satisfying():
    assert max_satisfying("^1.2.3", RELEASES) == Version(1, 9, 9)
    assert max_satisfying("~0.2.0", RELEASES) == Version(0, 2, 9)
    assert max_satisfying("^3.0.0", RELEASES) is None
    assert max_satisfying("<1.0.0", []) is None
