import itertools

import pytest

from repo_ready.d28d_semver_sort_049 import SemVer, compare_semver, parse_semver, sort_semver

# Precedence example from the SemVer 2.0.0 specification, section 11.
SPEC_ORDER = [
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-beta.2",
    "1.0.0-beta.11",
    "1.0.0-rc.1",
    "1.0.0",
]


def test_parse_core_version():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
    assert v == SemVer(1, 0, 0, ("alpha", "1"), ("exp", "sha", "5114f85"))


def test_parse_build_only():
    assert parse_semver("1.0.0+20130313144700") == SemVer(1, 0, 0, (), ("20130313144700",))


@pytest.mark.parametrize(
    "text",
    [
        "0.0.0",
        "0.0.4",
        "10.20.30",
        "1.0.0-0",
        "1.0.0-0A.is.legal",
        "1.0.0-x-y-z.--",
        "1.0.0--",
        "1.0.0-alpha+001",
        "1.0.0+0.build.1-rc.10000aaa-kk-0.1",
        "99999999999999999999999.999999999999999999.99999999999999999",
    ],
)
def test_round_trip_valid(text):
    assert str(parse_semver(text)) == text


def test_large_numbers_are_exact():
    v = parse_semver("18446744073709551616.0.0-18446744073709551617")
    assert v.major == 2**64
    assert compare_semver(v, "18446744073709551616.0.0-18446744073709551616") == 1


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "1",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-+",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3-alpha_beta",
        "1.2.3+build!",
        "1.2.3+a+b",
        "a.b.c",
        "1.2.3-é",
        "١.2.3",
    ],
)
def test_parse_rejects_malformed(text):
    with pytest.raises(ValueError, match="invalid semantic version"):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(value):
    with pytest.raises(TypeError, match="version must be a str"):
        parse_semver(value)


def test_build_numeric_with_leading_zero_is_allowed():
    assert parse_semver("1.0.0+001").build == ("001",)


def test_semver_is_immutable():
    v = parse_semver("1.2.3")
    with pytest.raises(AttributeError):
        v.major = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-alpha", "1.0.0"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-999", "1.0.0-a"),
        ("1.0.0-Z", "1.0.0-a"),
        ("1.0.0-alpha", "1.0.0-alpha.0"),
        ("0.9.9", "1.0.0-0"),
    ],
)
def test_compare_ordering(lower, higher):
    assert compare_semver(lower, higher) == -1
    assert compare_semver(higher, lower) == 1


def test_compare_spec_chain():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_semver(lower, higher) == -1


def test_compare_equal_and_build_ignored():
    assert compare_semver("1.0.0", "1.0.0") == 0
    assert compare_semver("1.0.0+a", "1.0.0+b") == 0
    assert compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1") == 0


def test_compare_accepts_semver_instances():
    assert compare_semver(parse_semver("1.0.0"), "1.0.1") == -1


def test_compare_rejects_malformed():
    with pytest.raises(ValueError):
        compare_semver("1.0.0", "1.0")
    with pytest.raises(TypeError):
        compare_semver(None, "1.0.0")  # type: ignore[arg-type]


def test_sort_empty():
    assert sort_semver([]) == []


def test_sort_spec_order_from_sampled_permutations():
    for perm in itertools.islice(itertools.permutations(SPEC_ORDER), 0, None, 997):
        assert [str(v) for v in sort_semver(perm)] == SPEC_ORDER


def test_sort_reverse():
    result = sort_semver(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_numeric_not_lexical():
    result = sort_semver(["1.10.0", "1.2.0", "1.1.0", "10.0.0", "2.0.0"])
    assert [str(v) for v in result] == ["1.1.0", "1.2.0", "1.10.0", "2.0.0", "10.0.0"]


def test_sort_build_ties_are_deterministic():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a", "1.0.0+a.1"]
    expected = ["1.0.0", "1.0.0+a", "1.0.0+a.1", "1.0.0+b"]
    for perm in itertools.permutations(items):
        assert [str(v) for v in sort_semver(perm)] == expected


def test_sort_keeps_duplicates():
    result = sort_semver(["1.0.0", "0.1.0", "1.0.0"])
    assert [str(v) for v in result] == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_accepts_generator_and_instances():
    result = sort_semver(v for v in [parse_semver("2.0.0"), "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_malformed_index():
    with pytest.raises(ValueError, match=r"item 1: invalid semantic version: '1\.0'"):
        sort_semver(["1.0.0", "1.0", "bad"])


def test_sort_reports_non_string_index():
    with pytest.raises(TypeError, match="item 2: version must be a str"):
        sort_semver(["1.0.0", "2.0.0", 3])  # type: ignore[list-item]


@pytest.mark.parametrize("value", ["1.0.0", b"1.0.0"])
def test_sort_rejects_single_string(value):
    with pytest.raises(TypeError, match="not a single string"):
        sort_semver(value)  # type: ignore[arg-type]
