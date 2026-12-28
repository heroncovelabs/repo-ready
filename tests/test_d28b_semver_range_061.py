import pytest

from repo_ready.d28b_semver_range_061 import (
    Comparator,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
)

CANDIDATES = [
    "0.0.1",
    "0.0.2",
    "0.1.0",
    "0.1.5",
    "0.2.0",
    "1.0.0",
    "1.2.2",
    "1.2.3",
    "1.2.9",
    "1.3.0",
    "1.9.9",
    "2.0.0",
    "2.1.0",
]


def _strs(versions):
    return [str(v) for v in versions]


# -- parse_version ---------------------------------------------------------


def test_parse_version_happy_path():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


def test_parse_version_large_numbers():
    assert parse_version("999999999999.0.1") == Version(999999999999, 0, 1)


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
        "-1.2.3",
        "1.2.3-beta",
        "1.2.3+build",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "a.b.c",
        "1..3",
        "1.2.x",
        "１.2.3",
    ],
)
def test_parse_version_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3", ["1.2.3"]])
def test_parse_version_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_version_ordering():
    versions = [Version(1, 10, 0), Version(1, 2, 0), Version(0, 9, 9), Version(1, 2, 10)]
    assert sorted(versions) == [
        Version(0, 9, 9),
        Version(1, 2, 0),
        Version(1, 2, 10),
        Version(1, 10, 0),
    ]


def test_version_validates_fields():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, "2", 3)
    with pytest.raises(TypeError):
        Version(True, 0, 0)


# -- comparators and ranges ------------------------------------------------


@pytest.mark.parametrize(
    "spec, lower, upper",
    [
        ("^1.2.3", "1.2.3", "2.0.0"),
        ("^0.2.3", "0.2.3", "0.3.0"),
        ("^0.0.3", "0.0.3", "0.0.4"),
        ("^0.0.0", "0.0.0", "0.0.1"),
        ("~1.2.3", "1.2.3", "1.3.0"),
        ("~0.0.3", "0.0.3", "0.1.0"),
        (">=1.2.3", "1.2.3", None),
        ("<1.2.3", None, "1.2.3"),
    ],
)
def test_comparator_bounds(spec, lower, upper):
    (comparator,) = parse_range(spec).comparators
    assert comparator.lower == (None if lower is None else parse_version(lower))
    assert comparator.upper == (None if upper is None else parse_version(upper))


def test_parse_range_multiple_comparators_and_str():
    r = parse_range("  >=1.2.0   <2.0.0 ")
    assert r == VersionRange(
        (Comparator(">=", Version(1, 2, 0)), Comparator("<", Version(2, 0, 0)))
    )
    assert str(r) == ">=1.2.0 <2.0.0"


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_parse_range_rejects_empty(text):
    with pytest.raises(ValueError, match="empty"):
        parse_range(text)


@pytest.mark.parametrize(
    "text",
    [
        "1.2.3",
        "=1.2.3",
        ">1.2.3",
        "<=1.2.3",
        "^",
        "~",
        ">=",
        "^^1.2.3",
        "~>1.2.3",
        "^ 1.2.3",
        ">= 1.2.3",
        "^1.2",
        "~1.x",
        "^v1.2.3",
        ">=01.0.0",
        ">=1.0.0 || <0.5.0",
        ">=1.0.0,<2.0.0",
        "*",
    ],
)
def test_parse_range_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_range(text)


@pytest.mark.parametrize("value", [None, 1, ["^1.0.0"]])
def test_parse_range_rejects_non_string(value):
    with pytest.raises(TypeError):
        parse_range(value)


def test_range_and_comparator_construction_validation():
    with pytest.raises(ValueError):
        VersionRange(())
    with pytest.raises(ValueError):
        Comparator(">", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator(">=", "1.0.0")


@pytest.mark.parametrize(
    "spec, version, expected",
    [
        ("^1.2.3", "1.2.3", True),
        ("^1.2.3", "1.99.99", True),
        ("^1.2.3", "2.0.0", False),
        ("^1.2.3", "1.2.2", False),
        ("~1.2.3", "1.2.99", True),
        ("~1.2.3", "1.3.0", False),
        (">=1.0.0", "1.0.0", True),
        (">=1.0.0", "0.99.99", False),
        ("<1.0.0", "0.99.99", True),
        ("<1.0.0", "1.0.0", False),
        ("<0.0.0", "0.0.0", False),
        (">=0.0.0", "0.0.0", True),
    ],
)
def test_range_matches_boundaries(spec, version, expected):
    assert parse_range(spec).matches(parse_version(version)) is expected


# -- resolve_versions / max_satisfying -------------------------------------


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ["1.2.3", "1.2.9", "1.3.0", "1.9.9"]),
        ("^0.1.0", ["0.1.0", "0.1.5"]),
        ("^0.0.1", ["0.0.1"]),
        ("~1.2.3", ["1.2.3", "1.2.9"]),
        (">=2.0.0", ["2.0.0", "2.1.0"]),
        ("<0.1.0", ["0.0.1", "0.0.2"]),
        (">=1.0.0 <1.3.0", ["1.0.0", "1.2.2", "1.2.3", "1.2.9"]),
        ("^1.0.0 ~1.2.0", ["1.2.2", "1.2.3", "1.2.9"]),
        (">=2.0.0 <1.0.0", []),
        ("^3.0.0", []),
    ],
)
def test_resolve_versions(spec, expected):
    assert _strs(resolve_versions(spec, CANDIDATES)) == expected


def test_resolve_versions_accepts_parsed_range():
    assert _strs(resolve_versions(parse_range("~0.1.0"), CANDIDATES)) == ["0.1.0", "0.1.5"]


def test_resolve_versions_is_order_independent_and_deduplicated():
    shuffled = ["1.9.9", "1.2.3", "1.3.0", "1.2.3", "1.2.9", "1.9.9"]
    expected = ["1.2.3", "1.2.9", "1.3.0", "1.9.9"]
    assert _strs(resolve_versions("^1.2.3", shuffled)) == expected
    assert _strs(resolve_versions("^1.2.3", reversed(shuffled))) == expected


def test_resolve_versions_empty_candidates():
    assert resolve_versions("^1.0.0", []) == []
    assert max_satisfying("^1.0.0", iter([])) is None


def test_resolve_versions_rejects_malformed_candidate():
    with pytest.raises(ValueError, match="malformed version"):
        resolve_versions("^1.0.0", ["1.0.0", "1.0"])


def test_resolve_versions_rejects_bad_input_types():
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", "1.0.0")
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", None])
    with pytest.raises(TypeError):
        resolve_versions(None, ["1.0.0"])


def test_resolve_versions_rejects_malformed_range():
    with pytest.raises(ValueError):
        resolve_versions("", ["1.0.0"])


def test_max_satisfying():
    assert max_satisfying("^1.2.3", CANDIDATES) == Version(1, 9, 9)
    assert max_satisfying("~1.2.3", list(reversed(CANDIDATES))) == Version(1, 2, 9)
    assert max_satisfying("<0.0.1", CANDIDATES) is None
