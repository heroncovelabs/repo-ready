import dataclasses

import pytest

from repo_ready.d28b_semver_range_191 import (
    Comparator,
    SemVer,
    SemverRange,
    max_satisfying,
    parse_range,
    parse_version,
    resolve_versions,
    satisfies,
)


def v(text: str) -> SemVer:
    return parse_version(text)


def texts(versions) -> list[str]:
    return [str(x) for x in versions]


# --- parse_version -------------------------------------------------------

def test_parse_plain_version():
    ver = parse_version("1.2.3")
    assert (ver.major, ver.minor, ver.patch) == (1, 2, 3)
    assert ver.prerelease == () and ver.build == ()
    assert ver.is_release


def test_parse_prerelease_and_build():
    ver = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
    assert ver.prerelease == ("alpha", "1")
    assert ver.build == ("exp", "sha", "5114f85")
    assert not ver.is_release
    assert str(ver) == "1.0.0-alpha.1+exp.sha.5114f85"


def test_parse_zero_and_large_components():
    assert v("0.0.0").core() == (0, 0, 0)
    big = 10**30
    assert v(f"{big}.0.0").major == big


def test_parse_build_allows_leading_zeros():
    assert v("1.0.0+001").build == ("001",)


@pytest.mark.parametrize("bad", ["", "1", "1.2", "1.2.3.4", "1.2.x", "01.2.3", "1.02.3",
                                 "1.2.03", "1.2.-3", "1.2.+3", "1..2", "1.2.3-", "1.2.3+",
                                 "1.2.3-01", "1.2.3-a..b", "1.2.3-a_b", " 1.2.3", "1.2.3 ",
                                 "1.2.3+a+b", "v1.2.3", "1.2.3-é"])
def test_parse_version_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_version(bad)


@pytest.mark.parametrize("bad", [None, 1, 1.2, b"1.2.3", ["1.2.3"], ("1", "2", "3"), True])
def test_parse_version_rejects_wrong_type(bad):
    with pytest.raises(TypeError):
        parse_version(bad)


# --- SemVer validation ---------------------------------------------------

def test_semver_rejects_negative_component():
    with pytest.raises(ValueError):
        SemVer(-1, 0, 0)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_non_int_component(field):
    kwargs = {"major": 1, "minor": 0, "patch": 0, field: "1"}
    with pytest.raises(TypeError):
        SemVer(**kwargs)


def test_semver_rejects_bool_component():
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)


def test_semver_rejects_list_identifiers():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["alpha"])
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=[["x"]])


def test_semver_rejects_non_str_identifier():
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=(1,))


def test_semver_rejects_leading_zero_numeric_prerelease():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("01",))


def test_semver_rejects_empty_identifier():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, build=("",))


def test_semver_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        v("1.0.0").major = 2


# --- ordering ------------------------------------------------------------

def test_precedence_orders_core_numerically():
    ordered = sorted(map(v, ["1.10.0", "1.2.0", "1.2.10", "1.2.9"]), key=SemVer.sort_key)
    assert texts(ordered) == ["1.2.0", "1.2.9", "1.2.10", "1.10.0"]


def test_prerelease_sorts_before_release():
    assert SemVer.sort_key(v("1.0.0-rc.1")) < SemVer.sort_key(v("1.0.0"))


def test_semver_prerelease_precedence_example():
    ordered = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
    ]
    shuffled = list(reversed(ordered))
    assert texts(sorted(map(v, shuffled), key=SemVer.sort_key)) == ordered


def test_numeric_identifier_lower_than_alphanumeric():
    assert SemVer.sort_key(v("1.0.0-1")) < SemVer.sort_key(v("1.0.0-a"))


def test_build_metadata_ignored_for_precedence_but_breaks_ties():
    a, b = v("1.0.0+build.1"), v("1.0.0+build.2")
    assert a.precedence_key() == b.precedence_key()
    assert SemVer.sort_key(a) < SemVer.sort_key(b)


# --- parse_range ---------------------------------------------------------

def test_caret_range_parses_to_comparator():
    rng = parse_range("^1.2.3")
    assert rng == SemverRange((Comparator("^", v("1.2.3")),))


def test_and_clauses_parse_in_order():
    rng = parse_range("  >=1.2.0   <2.0.0 ")
    assert [c.op for c in rng.comparators] == [">=", "<"]


@pytest.mark.parametrize("bad", ["", "   ", "1.2.3", "=1.2.3", ">1.2.3", "<=1.2.3", "!=1.2.3",
                                 "^ 1.2.3", "^", ">=", "*", "1.x", "^1.2.3,~1.0.0",
                                 "^1.2.3 || ^2.0.0"])
def test_parse_range_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_range(bad)


@pytest.mark.parametrize("bad", [None, 1, ["^1.2.3"], b"^1.2.3", ("^1.2.3",)])
def test_parse_range_rejects_wrong_type(bad):
    with pytest.raises(TypeError):
        parse_range(bad)


def test_comparator_rejects_unknown_op_and_types():
    with pytest.raises(ValueError):
        Comparator("<=", v("1.0.0"))
    with pytest.raises(TypeError):
        Comparator(None, v("1.0.0"))
    with pytest.raises(TypeError):
        Comparator("^", "1.0.0")


def test_semver_range_rejects_empty_and_wrong_items():
    with pytest.raises(ValueError):
        SemverRange(())
    with pytest.raises(TypeError):
        SemverRange([Comparator("^", v("1.0.0"))])
    with pytest.raises(TypeError):
        SemverRange(("^1.0.0",))


def test_satisfies_rejects_non_semver_version_object():
    with pytest.raises(TypeError):
        parse_range("^1.0.0").satisfies("1.0.0")


# --- caret semantics -----------------------------------------------------

@pytest.mark.parametrize("candidate,expected", [
    ("1.2.3", True), ("1.9.9", True), ("1.2.2", False), ("2.0.0", False), ("0.9.9", False),
])
def test_caret_major_nonzero(candidate, expected):
    assert satisfies(candidate, "^1.2.3") is expected


@pytest.mark.parametrize("candidate,expected", [
    ("0.2.3", True), ("0.2.9", True), ("0.3.0", False), ("0.2.2", False),
])
def test_caret_zero_major(candidate, expected):
    assert satisfies(candidate, "^0.2.3") is expected


@pytest.mark.parametrize("candidate,expected", [
    ("0.0.3", True), ("0.0.4", False), ("0.0.2", False), ("0.1.0", False),
])
def test_caret_zero_minor_and_patch_is_exact_patch(candidate, expected):
    assert satisfies(candidate, "^0.0.3") is expected


def test_caret_zero_zero_zero_only_matches_patch_zero():
    assert satisfies("0.0.0", "^0.0.0")
    assert not satisfies("0.0.1", "^0.0.0")


def test_caret_with_prerelease_base_includes_later_prereleases_of_same_core():
    assert satisfies("1.2.3-rc.1", "^1.2.3-rc.0")
    assert not satisfies("1.2.3-rc.0", "^1.2.3-rc.1")


# --- tilde semantics -----------------------------------------------------

@pytest.mark.parametrize("candidate,expected", [
    ("1.2.3", True), ("1.2.99", True), ("1.3.0", False), ("1.2.2", False), ("2.0.0", False),
])
def test_tilde(candidate, expected):
    assert satisfies(candidate, "~1.2.3") is expected


def test_tilde_zero_minor_upper_bound():
    assert satisfies("0.0.9", "~0.0.1")
    assert not satisfies("0.1.0", "~0.0.1")


# --- comparison operators ------------------------------------------------

def test_gte_and_lt_range():
    assert satisfies("1.2.0", ">=1.2.0 <2.0.0")
    assert satisfies("1.99.99", ">=1.2.0 <2.0.0")
    assert not satisfies("2.0.0", ">=1.2.0 <2.0.0")
    assert not satisfies("1.1.9", ">=1.2.0 <2.0.0")


def test_lt_is_strict():
    assert not satisfies("3.0.0", "<3.0.0")
    assert satisfies("2.9.9", "<3.0.0")


def test_gte_is_inclusive():
    assert satisfies("3.0.0", ">=3.0.0")


def test_prerelease_is_below_release_in_comparison():
    assert satisfies("1.0.0-rc.1", "<1.0.0")
    assert not satisfies("1.0.0", "<1.0.0")


def test_build_metadata_does_not_affect_satisfies():
    assert satisfies("1.5.0+meta", ">=1.5.0 <1.5.1")


def test_satisfies_accepts_semver_and_range_objects():
    assert satisfies(v("1.4.0"), parse_range("^1.2.0"))


def test_satisfies_type_errors():
    with pytest.raises(TypeError):
        satisfies(None, "^1.0.0")
    with pytest.raises(TypeError):
        satisfies("1.0.0", None)
    with pytest.raises(ValueError):
        satisfies("1.0", "^1.0.0")


# --- resolve_versions ----------------------------------------------------

CANDIDATES = [
    "1.0.0", "1.2.0", "1.2.3", "1.2.10", "1.3.0", "2.0.0", "2.1.0-beta.1", "1.2.4-rc.1", "0.9.0",
]


def test_resolve_caret_sorted_ascending():
    assert texts(resolve_versions("^1.2.0", CANDIDATES)) == ["1.2.0", "1.2.3", "1.2.10", "1.3.0"]


def test_resolve_excludes_prereleases():
    assert "1.2.4-rc.1" not in texts(resolve_versions("^1.2.0", CANDIDATES))
    assert "2.1.0-beta.1" not in texts(resolve_versions(">=2.0.0", CANDIDATES))


def test_resolve_is_order_independent_and_deduplicated():
    shuffled = ["1.3.0", "1.2.0", "1.2.0", "1.2.10", "1.2.3", "1.0.0"]
    assert texts(resolve_versions("~1.2.0", shuffled)) == ["1.2.0", "1.2.3", "1.2.10"]


def test_resolve_mixes_str_and_semver_inputs():
    assert texts(resolve_versions("<1.1.0", [v("1.0.0"), "1.0.1", "1.1.0"])) == ["1.0.0", "1.0.1"]


def test_resolve_accepts_range_object_and_generator():
    gen = (c for c in ["1.0.0", "2.0.0"])
    assert texts(resolve_versions(parse_range(">=1.0.0 <2.0.0"), gen)) == ["1.0.0"]


def test_resolve_build_variants_are_kept_in_deterministic_order():
    out = resolve_versions("^1.0.0", ["1.0.0+b", "1.0.0+a"])
    assert texts(out) == ["1.0.0+a", "1.0.0+b"]


def test_resolve_empty_candidates_returns_empty_tuple():
    assert resolve_versions("^1.0.0", []) == ()


def test_resolve_no_match_returns_empty_tuple():
    assert resolve_versions("^9.0.0", CANDIDATES) == ()


def test_resolve_returns_tuple():
    assert isinstance(resolve_versions("^1.0.0", ["1.0.0"]), tuple)


def test_resolve_rejects_str_candidates():
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", "1.0.0")


def test_resolve_rejects_bytes_candidates():
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", b"1.0.0")


def test_resolve_rejects_non_iterable_candidates():
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", 1)
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", None)


def test_resolve_rejects_malformed_candidate_entry():
    with pytest.raises(ValueError):
        resolve_versions("^1.0.0", ["1.0.0", "not-a-version"])


def test_resolve_rejects_wrong_type_candidate_entry():
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", ["1.0.0", ["1", "0", "0"]])
    with pytest.raises(TypeError):
        resolve_versions("^1.0.0", [None])


def test_resolve_rejects_bad_range_even_with_empty_candidates():
    with pytest.raises(ValueError):
        resolve_versions("", [])
    with pytest.raises(TypeError):
        resolve_versions(None, [])


def test_resolve_rejects_invalid_range_token():
    with pytest.raises(ValueError):
        resolve_versions("=1.0.0", ["1.0.0"])


# --- max_satisfying ------------------------------------------------------

def test_max_satisfying_returns_highest_release():
    assert str(max_satisfying("^1.2.0", CANDIDATES)) == "1.3.0"


def test_max_satisfying_none_when_no_match():
    assert max_satisfying("^9.0.0", CANDIDATES) is None


def test_max_satisfying_none_for_empty_candidates():
    assert max_satisfying(">=0.0.0", []) is None


def test_max_satisfying_numeric_not_lexical():
    assert str(max_satisfying("^1.0.0", ["1.9.0", "1.10.0"])) == "1.10.0"


def test_max_satisfying_rejects_bad_candidates():
    with pytest.raises(TypeError):
        max_satisfying("^1.0.0", 5)
