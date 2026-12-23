import pytest

from repo_ready.semver_range_matcher_a23p1 import (
    Comparator,
    SemverError,
    Version,
    VersionRange,
    compare_versions,
    filter_satisfying,
    max_satisfying,
    parse_range,
    parse_version,
    satisfies,
    sort_versions,
)


# --- parse_version -----------------------------------------------------------


def test_parse_plain_version() -> None:
    assert parse_version("1.2.3") == Version(1, 2, 3)


def test_parse_prerelease_and_build() -> None:
    version = parse_version("1.2.3-rc.1+build.005")
    assert version.prerelease == ("rc", 1)
    assert version.build == ("build", "005")


def test_parse_tolerates_leading_v() -> None:
    assert parse_version("v0.0.0") == Version(0, 0, 0)


def test_parse_hyphenated_identifiers() -> None:
    assert parse_version("1.0.0-x-y.0a").prerelease == ("x-y", "0a")


def test_str_round_trips() -> None:
    for text in ("1.2.3", "1.2.3-alpha.1", "1.2.3+sha.abc", "10.20.30-rc.0+b.1"):
        assert str(parse_version(text)) == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "a.b.c",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-alpha..1",
        "1.2.3-01",
        "1.2.3-al$pha",
        "1.2.3+bu_ild",
        "V1.2.3",
        "vv1.2.3",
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


# --- ordering ----------------------------------------------------------------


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
        "10.0.0",
    ]
    for lower, higher in zip(chain, chain[1:]):
        assert compare_versions(lower, higher) == -1
        assert compare_versions(higher, lower) == 1


def test_compare_ignores_build_metadata() -> None:
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions(parse_version("1.0.0"), "1.0.0") == 0


def test_compare_numeric_prerelease_numerically() -> None:
    assert compare_versions("1.0.0-2", "1.0.0-10") == -1
    assert compare_versions("1.0.0-10", "1.0.0-a") == -1


def test_compare_rejects_invalid() -> None:
    with pytest.raises(SemverError):
        compare_versions("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_versions(1, "1.0.0")  # type: ignore[arg-type]


def test_sort_versions_is_deterministic() -> None:
    inputs = ["2.0.0", "1.0.0+b", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "0.9.9", "1.0.0-beta"]
    expected = ["0.9.9", "1.0.0-beta", "1.0.0-rc.1", "1.0.0", "1.0.0+a", "1.0.0+b", "2.0.0"]
    assert [str(v) for v in sort_versions(inputs)] == expected
    assert [str(v) for v in sort_versions(reversed(inputs))] == expected


def test_sort_versions_empty_and_mixed_types() -> None:
    assert sort_versions([]) == []
    assert sort_versions([Version(1, 0, 0), "0.1.0"]) == [Version(0, 1, 0), Version(1, 0, 0)]


def test_sort_versions_rejects_invalid_entry() -> None:
    with pytest.raises(SemverError):
        sort_versions(["1.0.0", "bogus"])


def test_version_comparison_with_other_type() -> None:
    assert Version(1, 0, 0) != "1.0.0"
    with pytest.raises(TypeError):
        Version(1, 0, 0) < "1.0.0"  # type: ignore[operator]


# --- parse_range -------------------------------------------------------------


def test_parse_range_expands_caret() -> None:
    assert parse_range("^1.2.3") == VersionRange(
        (Comparator(">=", Version(1, 2, 3)), Comparator("<", Version(2, 0, 0, (0,))))
    )


def test_parse_range_exact_forms_are_equivalent() -> None:
    assert parse_range("1.2.3") == parse_range("=1.2.3")


def test_parse_range_conjunction() -> None:
    parsed = parse_range("  >=1.0.0   <=2.0.0 ")
    assert [c.op for c in parsed.comparators] == [">=", "<="]


@pytest.mark.parametrize(
    "text",
    ["", "   ", "^", "~", ">=", ">1.0.0", "<1.0.0", "==1.0.0", "^1.2", "~1", "1.x", "*", ">= 1.0.0", "^1.0.0 ||"],
)
def test_parse_range_rejects_malformed(text: str) -> None:
    with pytest.raises(SemverError):
        parse_range(text)


def test_comparator_rejects_unknown_operator() -> None:
    with pytest.raises(SemverError):
        Comparator(">", Version(1, 0, 0))


def test_parse_range_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_range(None)  # type: ignore[arg-type]


# --- satisfies ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "spec", "expected"),
    [
        # exact
        ("1.2.3", "1.2.3", True),
        ("1.2.3+build", "=1.2.3", True),
        ("1.2.4", "1.2.3", False),
        ("1.2.3-rc.1", "1.2.3", False),
        # >= / <=
        ("1.2.3", ">=1.2.3", True),
        ("1.2.2", ">=1.2.3", False),
        ("1.2.3-rc.1", ">=1.2.3", False),
        ("1.2.3", "<=1.2.3", True),
        ("1.2.4", "<=1.2.3", False),
        ("1.2.3-rc.1", "<=1.2.3", True),
        # caret, major > 0
        ("1.2.3", "^1.2.3", True),
        ("1.9.9", "^1.2.3", True),
        ("1.2.2", "^1.2.3", False),
        ("2.0.0", "^1.2.3", False),
        ("2.0.0-alpha", "^1.2.3", False),
        # caret, major == 0
        ("0.2.9", "^0.2.3", True),
        ("0.3.0", "^0.2.3", False),
        ("0.0.3", "^0.0.3", True),
        ("0.0.4", "^0.0.3", False),
        ("0.0.4-rc.1", "^0.0.3", False),
        # tilde
        ("1.2.9", "~1.2.3", True),
        ("1.3.0", "~1.2.3", False),
        ("1.3.0-0", "~1.2.3", False),
        ("0.0.5", "~0.0.3", True),
        # prerelease bounds
        ("1.2.3-beta", "^1.2.3-alpha", True),
        ("1.2.3-alpha", "^1.2.3-beta", False),
        # conjunction
        ("1.5.0", ">=1.0.0 <=2.0.0", True),
        ("2.0.1", ">=1.0.0 <=2.0.0", False),
        ("1.5.0", ">=2.0.0 <=1.0.0", False),
    ],
)
def test_satisfies(version: str, spec: str, expected: bool) -> None:
    assert satisfies(version, spec) is expected


def test_satisfies_accepts_parsed_objects() -> None:
    assert satisfies(Version(1, 4, 0), parse_range("~1.4.0"))


def test_satisfies_rejects_invalid_inputs() -> None:
    with pytest.raises(SemverError):
        satisfies("1.2", "^1.0.0")
    with pytest.raises(SemverError):
        satisfies("1.2.0", "^1.0")
    with pytest.raises(TypeError):
        satisfies("1.2.0", 1)  # type: ignore[arg-type]


# --- filter_satisfying / max_satisfying -------------------------------------


AVAILABLE = ["2.0.0", "1.3.0", "1.2.3", "1.2.10", "2.0.0-rc.1", "1.2.4-beta", "0.9.0"]


def test_filter_satisfying_sorted() -> None:
    result = filter_satisfying(AVAILABLE, "^1.2.3")
    assert [str(v) for v in result] == ["1.2.3", "1.2.4-beta", "1.2.10", "1.3.0"]


def test_filter_satisfying_no_matches() -> None:
    assert filter_satisfying(AVAILABLE, ">=3.0.0") == []


def test_max_satisfying() -> None:
    assert max_satisfying(AVAILABLE, "~1.2.0") == Version(1, 2, 10)
    assert max_satisfying(AVAILABLE, "<=2.0.0") == Version(2, 0, 0)
    assert max_satisfying(AVAILABLE, "^3.0.0") is None
    assert max_satisfying([], "^1.0.0") is None


def test_max_satisfying_rejects_invalid_range() -> None:
    with pytest.raises(SemverError):
        max_satisfying(AVAILABLE, "latest")
