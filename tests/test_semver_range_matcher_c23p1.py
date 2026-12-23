import pytest

from repo_ready.semver_range_matcher_c23p1 import (
    SemverError,
    Version,
    compare_versions,
    filter_satisfying,
    max_satisfying,
    parse_range,
    parse_version,
    satisfies,
    sort_versions,
)


# --- parse_version ---------------------------------------------------------


def test_parse_basic_version() -> None:
    assert parse_version("1.2.3") == Version(1, 2, 3)


def test_parse_prerelease_and_build() -> None:
    v = parse_version("1.0.0-alpha.1+build.5")
    assert v == Version(1, 0, 0, ("alpha", "1"), ("build", "5"))
    assert v.core == (1, 0, 0)


@pytest.mark.parametrize("text", ["0.0.0", "1.2.3-0", "1.2.3-0a.x-y", "1.2.3+001", "10.20.30"])
def test_str_round_trips(text: str) -> None:
    assert str(parse_version(text)) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3 ",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3+",
        "1.2.3+a..b",
        "1.2.x",
        "-1.2.3",
    ],
)
def test_parse_rejects_malformed(text: str) -> None:
    with pytest.raises(SemverError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError):
        parse_version(value)  # type: ignore[arg-type]


def test_semver_error_is_value_error() -> None:
    assert issubclass(SemverError, ValueError)


# --- compare / sort --------------------------------------------------------


def test_spec_precedence_chain() -> None:
    chain = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "2.0.0",
    ]
    for lower, higher in zip(chain, chain[1:]):
        assert compare_versions(lower, higher) == -1
        assert compare_versions(higher, lower) == 1


def test_numeric_components_compare_numerically() -> None:
    assert compare_versions("1.10.0", "1.9.0") == 1
    assert compare_versions("1.0.0-10", "1.0.0-9") == 1


def test_build_metadata_ignored_in_precedence() -> None:
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions(Version(1, 0, 0), "1.0.0") == 0


def test_sort_versions_is_deterministic() -> None:
    raw = ["2.0.0", "1.0.0+b", "1.0.0-rc.1", "1.0.0+a", "0.9.9", "1.0.0", "1.0.0-alpha"]
    expected = ["0.9.9", "1.0.0-alpha", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+b", "2.0.0"]
    assert [str(v) for v in sort_versions(raw)] == expected
    assert [str(v) for v in sort_versions(reversed(raw))] == expected


def test_sort_versions_empty() -> None:
    assert sort_versions([]) == []


def test_sort_versions_rejects_invalid_entry() -> None:
    with pytest.raises(SemverError):
        sort_versions(["1.0.0", "bogus"])


# --- satisfies -------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "range_text", "expected"),
    [
        # exact
        ("1.2.3", "1.2.3", True),
        ("1.2.3", "=1.2.3", True),
        ("1.2.3+build", "1.2.3", True),
        ("1.2.4", "1.2.3", False),
        ("1.2.3-rc.1", "1.2.3", False),
        # >= / <=
        ("1.2.3", ">=1.2.3", True),
        ("2.0.0", ">=1.2.3", True),
        ("1.2.2", ">=1.2.3", False),
        ("1.2.3-rc.1", ">=1.2.3", False),
        ("1.2.3", "<=1.2.3", True),
        ("1.2.3-rc.1", "<=1.2.3", True),
        ("1.2.4", "<=1.2.3", False),
        # tilde
        ("1.2.3", "~1.2.3", True),
        ("1.2.99", "~1.2.3", True),
        ("1.3.0", "~1.2.3", False),
        ("1.3.0-alpha", "~1.2.3", False),
        ("1.2.2", "~1.2.3", False),
        ("0.0.5", "~0.0.1", True),
        # caret, major > 0
        ("1.2.3", "^1.2.3", True),
        ("1.9.9", "^1.2.3", True),
        ("2.0.0", "^1.2.3", False),
        ("2.0.0-rc.1", "^1.2.3", False),
        ("1.2.2", "^1.2.3", False),
        # caret, 0.x
        ("0.2.9", "^0.2.3", True),
        ("0.3.0", "^0.2.3", False),
        # caret, 0.0.x
        ("0.0.3", "^0.0.3", True),
        ("0.0.4", "^0.0.3", False),
        # pre-release lower bounds
        ("1.2.3-beta", "^1.2.3-alpha", True),
        ("1.2.3", "^1.2.3-alpha", True),
        ("1.2.3-0", "^1.2.3-alpha", False),
        # conjunction
        ("1.5.0", ">=1.2.0 <=2.0.0", True),
        ("2.0.1", ">=1.2.0 <=2.0.0", False),
        ("1.4.0", "  ^1.2.0   <=1.4.0 ", True),
        ("1.5.0", "^1.2.0 <=1.4.0", False),
    ],
)
def test_satisfies(version: str, range_text: str, expected: bool) -> None:
    assert satisfies(version, range_text) is expected


def test_satisfies_accepts_version_object() -> None:
    assert satisfies(Version(1, 4, 0), "^1.0.0")


@pytest.mark.parametrize(
    "range_text",
    ["", "   ", "1.2", "^", ">=", "> 1.2.3", ">1.2.3", "<1.2.3", "==1.2.3", "~>1.2.3", "^1.x", "1.2.3 || 2.0.0", "^v1.2.3"],
)
def test_parse_range_rejects_malformed(range_text: str) -> None:
    with pytest.raises(SemverError):
        parse_range(range_text)


def test_parse_range_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_range(None)  # type: ignore[arg-type]


def test_satisfies_rejects_invalid_version() -> None:
    with pytest.raises(SemverError):
        satisfies("1.2", "^1.0.0")


def test_parse_range_returns_comparators_in_order() -> None:
    comparators = parse_range(">=1.0.0 ^1.2.0")
    assert [(c.op, str(c.version)) for c in comparators] == [(">=", "1.0.0"), ("^", "1.2.0")]


# --- filter / max ----------------------------------------------------------


CANDIDATES = ["1.3.0", "2.0.0", "1.2.3", "1.10.0", "0.9.0", "1.2.10", "2.0.0-rc.1"]


def test_filter_satisfying_sorted() -> None:
    assert [str(v) for v in filter_satisfying(CANDIDATES, "^1.2.3")] == [
        "1.2.3",
        "1.2.10",
        "1.3.0",
        "1.10.0",
    ]
    assert [str(v) for v in filter_satisfying(CANDIDATES, "~1.2.0")] == ["1.2.3", "1.2.10"]


def test_filter_satisfying_no_match() -> None:
    assert filter_satisfying(CANDIDATES, ">=3.0.0") == []


def test_max_satisfying() -> None:
    assert max_satisfying(CANDIDATES, "^1.2.3") == Version(1, 10, 0)
    assert max_satisfying(CANDIDATES, "<=2.0.0") == Version(2, 0, 0)
    assert max_satisfying(CANDIDATES, "2.0.0-rc.1") == Version(2, 0, 0, ("rc", "1"))


def test_max_satisfying_none_and_empty() -> None:
    assert max_satisfying(CANDIDATES, "^3.0.0") is None
    assert max_satisfying([], "^1.0.0") is None


def test_max_satisfying_prefers_last_build_deterministically() -> None:
    assert str(max_satisfying(["1.0.0+b", "1.0.0+a"], "1.0.0")) == "1.0.0+b"


def test_filter_rejects_bad_range_even_with_no_versions() -> None:
    with pytest.raises(SemverError):
        filter_satisfying([], "nope")
