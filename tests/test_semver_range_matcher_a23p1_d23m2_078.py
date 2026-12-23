import pytest

from repo_ready.semver_range_matcher_a23p1_d23m2_078 import (
    SemVer,
    SemVerError,
    compare_versions,
    filter_versions,
    max_satisfying,
    parse_range,
    parse_version,
    satisfies,
    sort_versions,
)


# --- parsing -----------------------------------------------------------------

def test_parse_plain_version() -> None:
    assert parse_version("1.2.3") == SemVer(1, 2, 3)


def test_parse_zero_version() -> None:
    assert parse_version("0.0.0") == SemVer(0, 0, 0)


def test_parse_prerelease_and_build() -> None:
    v = parse_version("10.0.0-alpha.1+build.5")
    assert v == SemVer(10, 0, 0, ("alpha", "1"), ("build", "5"))
    assert str(v) == "10.0.0-alpha.1+build.5"


def test_parse_ignores_surrounding_whitespace() -> None:
    assert parse_version("  1.0.0 \n") == SemVer(1, 0, 0)


def test_parse_alphanumeric_prerelease_with_leading_zero_digit_mix() -> None:
    assert parse_version("1.2.3-0a").prerelease == ("0a",)


def test_parse_build_allows_leading_zeros() -> None:
    assert parse_version("1.2.3+01").build == ("01",)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "1.2",
        "1",
        "1.2.3.4",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "v1.2.3",
        "1.2.3 4",
        "1.a.3",
        "-1.2.3",
        "1.2.3-",
        "1.2.3-a..b",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3+",
        "1.2.3+a..b",
        "1.2.3-rc_1",
    ],
)
def test_parse_rejects_malformed(bad: str) -> None:
    with pytest.raises(SemVerError):
        parse_version(bad)


@pytest.mark.parametrize("bad", [None, 123, 1.5, ["1.2.3"]])
def test_parse_rejects_non_string(bad: object) -> None:
    with pytest.raises(SemVerError):
        parse_version(bad)  # type: ignore[arg-type]


def test_semver_rejects_negative_component() -> None:
    with pytest.raises(SemVerError):
        SemVer(-1, 0, 0)


def test_semver_str_round_trip_without_build() -> None:
    assert str(SemVer(0, 4, 1)) == "0.4.1"


# --- ordering ----------------------------------------------------------------

SPEC_ORDER = [
    "0.9.9",
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.2",
    "1.0.0-alpha.10",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-rc.1",
    "1.0.0",
    "2.0.0",
]


def test_sort_follows_semver_precedence_example() -> None:
    shuffled = ["2.0.0", "1.0.0-rc.1", "1.0.0-alpha.10", "0.9.9", "1.0.0",
                "1.0.0-beta", "1.0.0-alpha", "1.0.0-alpha.beta", "1.0.0-alpha.2",
                "1.0.0-alpha.1"]
    assert [str(v) for v in sort_versions(shuffled)] == SPEC_ORDER


def test_sort_is_independent_of_input_order() -> None:
    forward = sort_versions(SPEC_ORDER)
    backward = sort_versions(list(reversed(SPEC_ORDER)))
    assert forward == backward


def test_sort_descending() -> None:
    result = sort_versions(SPEC_ORDER, descending=True)
    assert [str(v) for v in result] == list(reversed(SPEC_ORDER))


def test_sort_empty_input() -> None:
    assert sort_versions([]) == []


def test_sort_accepts_mixed_strings_and_objects() -> None:
    result = sort_versions([SemVer(2, 0, 0), "1.0.0"])
    assert [str(v) for v in result] == ["1.0.0", "2.0.0"]


def test_sort_rejects_malformed_entry() -> None:
    with pytest.raises(SemVerError):
        sort_versions(["1.0.0", "bogus"])


def test_build_metadata_breaks_ties_deterministically() -> None:
    result = sort_versions(["1.0.0+b", "1.0.0+a"])
    assert [str(v) for v in result] == ["1.0.0+a", "1.0.0+b"]


def test_compare_versions_returns_sign() -> None:
    assert compare_versions("1.0.0", "2.0.0") == -1
    assert compare_versions("2.0.0", "1.0.0") == 1
    assert compare_versions("1.2.3", "1.2.3") == 0


def test_compare_ignores_build_metadata() -> None:
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0


def test_prerelease_is_lower_than_release() -> None:
    assert compare_versions("1.0.0-rc.1", "1.0.0") == -1


def test_numeric_prerelease_identifiers_compare_numerically() -> None:
    assert compare_versions("1.0.0-alpha.2", "1.0.0-alpha.10") == -1


def test_numeric_identifier_sorts_below_alphanumeric() -> None:
    assert compare_versions("1.0.0-1", "1.0.0-a") == -1


def test_longer_prerelease_with_equal_prefix_is_greater() -> None:
    assert compare_versions("1.0.0-alpha", "1.0.0-alpha.1") == -1


# --- range parsing ----------------------------------------------------------

def test_parse_range_caret_expands_to_two_bounds() -> None:
    preds = parse_range("^1.2.3")
    assert [(p.op, str(p.version)) for p in preds] == [(">=", "1.2.3"), ("<", "2.0.0")]


def test_parse_range_caret_zero_minor_bound() -> None:
    preds = parse_range("^0.2.3")
    assert [(p.op, str(p.version)) for p in preds] == [(">=", "0.2.3"), ("<", "0.3.0")]


def test_parse_range_caret_zero_zero_bound() -> None:
    preds = parse_range("^0.0.3")
    assert [(p.op, str(p.version)) for p in preds] == [(">=", "0.0.3"), ("<", "0.0.4")]


def test_parse_range_tilde_bound() -> None:
    preds = parse_range("~1.2.3")
    assert [(p.op, str(p.version)) for p in preds] == [(">=", "1.2.3"), ("<", "1.3.0")]


def test_parse_range_exact_without_operator() -> None:
    preds = parse_range("1.2.3")
    assert [(p.op, str(p.version)) for p in preds] == [("=", "1.2.3")]


def test_parse_range_explicit_equals() -> None:
    preds = parse_range("=1.2.3")
    assert [(p.op, str(p.version)) for p in preds] == [("=", "1.2.3")]


def test_parse_range_ge_and_le() -> None:
    preds = parse_range(">=1.0.0 <=2.0.0")
    assert [(p.op, str(p.version)) for p in preds] == [(">=", "1.0.0"), ("<=", "2.0.0")]


@pytest.mark.parametrize(
    "bad",
    ["", "   ", ">1.0.0", "<1.0.0", "==1.0.0", "^", "~", "^1.2", "~1.2",
     ">=", "1.0.0 ^", "1.0", "~v1.2.3", "^1.2.3-01"],
)
def test_parse_range_rejects_malformed(bad: str) -> None:
    with pytest.raises(SemVerError):
        parse_range(bad)


def test_parse_range_rejects_non_string() -> None:
    with pytest.raises(SemVerError):
        parse_range(None)  # type: ignore[arg-type]


# --- satisfies ---------------------------------------------------------------

@pytest.mark.parametrize(
    "version, expected",
    [
        ("1.2.3", True),
        ("1.9.9", True),
        ("1.3.0", True),
        ("2.0.0", False),
        ("1.2.2", False),
        ("1.2.3-beta", False),
        ("2.0.0-alpha", True),
    ],
)
def test_caret_major_range(version: str, expected: bool) -> None:
    assert satisfies(version, "^1.2.3") is expected


@pytest.mark.parametrize(
    "version, expected",
    [("0.2.3", True), ("0.2.9", True), ("0.3.0", False), ("0.2.2", False)],
)
def test_caret_zero_minor_range(version: str, expected: bool) -> None:
    assert satisfies(version, "^0.2.3") is expected


@pytest.mark.parametrize(
    "version, expected",
    [("0.0.3", True), ("0.0.4", False), ("0.0.2", False)],
)
def test_caret_zero_zero_range(version: str, expected: bool) -> None:
    assert satisfies(version, "^0.0.3") is expected


@pytest.mark.parametrize(
    "version, expected",
    [("1.2.3", True), ("1.2.9", True), ("1.3.0", False), ("1.2.2", False)],
)
def test_tilde_range(version: str, expected: bool) -> None:
    assert satisfies(version, "~1.2.3") is expected


def test_ge_range() -> None:
    assert satisfies("1.2.3", ">=1.2.3") is True
    assert satisfies("1.2.2", ">=1.2.3") is False


def test_le_range() -> None:
    assert satisfies("1.2.3", "<=1.2.3") is True
    assert satisfies("1.2.4", "<=1.2.3") is False


def test_combined_comparators_all_must_hold() -> None:
    assert satisfies("1.5.0", ">=1.0.0 <=1.9.0") is True
    assert satisfies("1.9.1", ">=1.0.0 <=1.9.0") is False
    assert satisfies("0.9.0", ">=1.0.0 <=1.9.0") is False


def test_exact_range() -> None:
    assert satisfies("1.2.3", "1.2.3") is True
    assert satisfies("1.2.3", "=1.2.3") is True
    assert satisfies("1.2.4", "1.2.3") is False
    assert satisfies("1.2.3-rc.1", "1.2.3") is False


def test_build_metadata_ignored_in_satisfies() -> None:
    assert satisfies("1.2.3+build.9", "1.2.3") is True


def test_satisfies_accepts_semver_object() -> None:
    assert satisfies(SemVer(1, 4, 0), "^1.2.3") is True


def test_satisfies_rejects_bad_version() -> None:
    with pytest.raises(SemVerError):
        satisfies("1.2", "^1.0.0")


# --- filtering and selection -------------------------------------------------

CANDIDATES = ["1.2.3", "1.9.0", "2.0.0", "1.9.0-rc.1", "1.2.2", "0.9.0"]


def test_filter_versions_sorted_ascending() -> None:
    result = filter_versions(CANDIDATES, "^1.2.3")
    assert [str(v) for v in result] == ["1.2.3", "1.9.0-rc.1", "1.9.0"]


def test_filter_versions_no_match_is_empty() -> None:
    assert filter_versions(CANDIDATES, ">=3.0.0") == []


def test_filter_versions_empty_candidates() -> None:
    assert filter_versions([], "^1.0.0") == []


def test_max_satisfying_picks_highest_match() -> None:
    result = max_satisfying(CANDIDATES, "^1.2.3")
    assert result == SemVer(1, 9, 0)


def test_max_satisfying_prerelease_loses_to_release() -> None:
    result = max_satisfying(["1.9.0-rc.1"], "^1.2.3")
    assert result == SemVer(1, 9, 0, ("rc", "1"))


def test_max_satisfying_none_when_nothing_matches() -> None:
    assert max_satisfying(CANDIDATES, "~3.0.0") is None


def test_max_satisfying_empty_candidates() -> None:
    assert max_satisfying([], "^1.0.0") is None


def test_max_satisfying_rejects_malformed_range() -> None:
    with pytest.raises(SemVerError):
        max_satisfying(CANDIDATES, "^1.2")
