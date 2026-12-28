import pytest

from repo_ready.d28b_semver_range_181 import (
    Comparator,
    Version,
    VersionRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
)


def _strs(versions):
    return [str(v) for v in versions]


def test_parse_version():
    assert parse_version("1.2.3") == Version(1, 2, 3)
    assert parse_version("0.0.0") == Version(0, 0, 0)
    assert str(parse_version("10.20.30")) == "10.20.30"


@pytest.mark.parametrize(
    "bad",
    ["", "1", "1.2", "1.2.3.4", "v1.2.3", "01.2.3", "1.02.3", "1.2.03", "-1.2.3",
     "1.2.x", "1.2.3-rc.1", "1.2.3+build", " 1.2.3", "1.2.3 ", "1.2.3\n", "١.2.3"],
)
def test_parse_version_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


@pytest.mark.parametrize("bad", [None, 1, 1.2, b"1.2.3"])
def test_parse_version_rejects_non_strings(bad):
    with pytest.raises(TypeError):
        parse_version(bad)


def test_version_ordering_is_numeric():
    assert Version(1, 10, 0) > Version(1, 9, 9)
    assert Version(2, 0, 0) > Version(1, 99, 99)
    assert sorted([Version(1, 0, 10), Version(1, 0, 2)]) == [Version(1, 0, 2), Version(1, 0, 10)]


def test_version_validation():
    with pytest.raises(ValueError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(1, True, 0)
    with pytest.raises(TypeError):
        Version(1, 0, "3")


@pytest.mark.parametrize(
    "spec, expected",
    [
        (">=1.2.3", ">=1.2.3"),
        ("<2.0.0", "<2.0.0"),
        ("~1.2.3", ">=1.2.3 <1.3.0"),
        ("~0.0.5", ">=0.0.5 <0.1.0"),
        ("^1.2.3", ">=1.2.3 <2.0.0"),
        ("^0.2.3", ">=0.2.3 <0.3.0"),
        ("^0.0.3", ">=0.0.3 <0.0.4"),
        ("^0.0.0", ">=0.0.0 <0.0.1"),
        (">=1.0.0 <1.5.0", ">=1.0.0 <1.5.0"),
        ("  >=1.0.0\t<1.5.0 ", ">=1.0.0 <1.5.0"),
    ],
)
def test_parse_range_desugars(spec, expected):
    assert str(parse_range(spec)) == expected


def test_parse_range_structure():
    assert parse_range("^1.2.3") == VersionRange(
        (Comparator(">=", Version(1, 2, 3)), Comparator("<", Version(2, 0, 0)))
    )


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", ">= 1.2.3", "^", "~1.2",
     "^v1.2.3", "^^1.2.3", "~>1.2.3", ">=1.2.3 || <0.5.0", "1.2.3 - 2.0.0", "*",
     "^1.2.x", ">=1.2.3,<2.0.0"],
)
def test_parse_range_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_range(bad)


@pytest.mark.parametrize("bad", [None, 3, [">=1.0.0"]])
def test_parse_range_rejects_non_strings(bad):
    with pytest.raises(TypeError):
        parse_range(bad)


CANDIDATES = ["0.0.3", "0.0.4", "0.2.3", "0.2.9", "0.3.0", "1.2.2", "1.2.3",
              "1.2.10", "1.3.0", "1.10.0", "2.0.0"]


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("^1.2.3", ["1.2.3", "1.2.10", "1.3.0", "1.10.0"]),
        ("~1.2.3", ["1.2.3", "1.2.10"]),
        ("^0.2.3", ["0.2.3", "0.2.9"]),
        ("^0.0.3", ["0.0.3"]),
        (">=1.3.0", ["1.3.0", "1.10.0", "2.0.0"]),
        ("<0.2.3", ["0.0.3", "0.0.4"]),
        (">=0.2.9 <1.2.3", ["0.2.9", "0.3.0", "1.2.2"]),
        ("^1.0.0 ~1.2.0", ["1.2.2", "1.2.3", "1.2.10"]),
    ],
)
def test_resolve_versions(spec, expected):
    assert _strs(resolve_versions(spec, CANDIDATES)) == expected


def test_boundaries_lower_inclusive_upper_exclusive():
    assert _strs(resolve_versions(">=1.0.0 <2.0.0", ["0.9.9", "1.0.0", "1.99.99", "2.0.0"])) == [
        "1.0.0",
        "1.99.99",
    ]
    assert resolve_versions("<0.0.0", ["0.0.0", "1.0.0"]) == []


def test_resolve_is_order_independent_and_deduplicated():
    shuffled = ["1.10.0", "1.2.3", "1.3.0", "1.2.3", "1.2.10"]
    assert _strs(resolve_versions("^1.2.3", shuffled)) == ["1.2.3", "1.2.10", "1.3.0", "1.10.0"]
    assert resolve_versions("^1.2.3", reversed(shuffled)) == resolve_versions("^1.2.3", shuffled)


def test_resolve_accepts_parsed_range_and_generator():
    version_range = parse_range("~1.2.0")
    assert _strs(resolve_versions(version_range, (v for v in CANDIDATES))) == [
        "1.2.2",
        "1.2.3",
        "1.2.10",
    ]


def test_resolve_empty_and_unsatisfiable():
    assert resolve_versions("^1.0.0", []) == []
    assert resolve_versions(">=1.0.0 <1.0.0", CANDIDATES) == []


def test_resolve_rejects_malformed_candidates():
    with pytest.raises(ValueError):
        resolve_versions("^1.0.0", ["1.0.0", "v1.1.0"])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", None])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", "1.0.0")
    with pytest.raises(ValueError):
        resolve_versions("", ["1.0.0"])


def test_max_satisfying():
    assert max_satisfying("^1.2.3", CANDIDATES) == Version(1, 10, 0)
    assert max_satisfying("~0.2.0", CANDIDATES) == Version(0, 2, 9)
    assert max_satisfying("^3.0.0", CANDIDATES) is None
    assert max_satisfying("^1.0.0", []) is None


def test_model_validation():
    with pytest.raises(ValueError):
        Comparator(">", Version(1, 0, 0))
    with pytest.raises(TypeError):
        Comparator(">=", "1.0.0")
    with pytest.raises(ValueError):
        VersionRange(())
    with pytest.raises(TypeError):
        VersionRange((">=1.0.0",))
    with pytest.raises(TypeError):
        parse_range("^1.0.0").contains("1.5.0")
