import random

import pytest

from repo_ready.d28d_semver_sort_159 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)

# Precedence example from the SemVer 2.0.0 specification, item 11.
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


def test_parse_core_only():
    v = parse_semver("1.2.3")
    assert v == SemVer(1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert v.is_prerelease is False


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
    assert (v.major, v.minor, v.patch) == (1, 0, 0)
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("exp", "sha", "5114f85")
    assert v.is_prerelease is True


def test_parse_build_only():
    v = parse_semver("1.0.0+20130313144700")
    assert v.prerelease == ()
    assert v.build == ("20130313144700",)


def test_hyphens_inside_identifiers():
    v = parse_semver("1.0.0-x-y-z.--+b-1.-")
    assert v.prerelease == ("x-y-z", "--")
    assert v.build == ("b-1", "-")


def test_build_allows_leading_zeros():
    assert parse_semver("1.0.0+001").build == ("001",)


def test_zero_and_large_boundary_values():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = "99999999999999999999"
    v = parse_semver(f"{big}.0.0-{big}")
    assert v.major == int(big)
    assert compare_semver(v, f"{big}.0.0") == -1


@pytest.mark.parametrize(
    "text",
    ["0.0.0", "1.2.3-rc.1", "1.0.0-0.3.7", "1.0.0+build.1", "2.0.0-x.7.z.92+meta-data"],
)
def test_str_round_trips(text):
    assert str(parse_semver(text)) == text


@pytest.mark.parametrize(
    "bad",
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
        "1.2.x",
        " 1.2.3",
        "1.2.3 ",
        "1.2.3\n",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-+b",
        "1.2.3-alpha.",
        "1.2.3-.alpha",
        "1.2.3-alpha..1",
        "1.2.3+b..1",
        "1.2.3-01",
        "1.2.3-alpha.00",
        "1.2.3-al_pha",
        "1.2.3+b+c",
        "1.2.3-é",
        "١.2.3",
    ],
)
def test_malformed_strings_raise(bad):
    with pytest.raises(SemVerError):
        parse_semver(bad)


def test_semver_error_is_value_error():
    assert issubclass(SemVerError, ValueError)


@pytest.mark.parametrize("bad", [None, 1, 1.0, b"1.0.0", ["1.0.0"]])
def test_non_string_input_raises_type_error(bad):
    with pytest.raises(TypeError):
        parse_semver(bad)


def test_dataclass_validates_fields():
    with pytest.raises(SemVerError):
        SemVer(-1, 0, 0)
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)
    with pytest.raises(TypeError):
        SemVer(1, "0", 0)
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["alpha"])
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=(1,))
    with pytest.raises(SemVerError):
        SemVer(1, 0, 0, prerelease=("",))
    with pytest.raises(SemVerError):
        SemVer(1, 0, 0, prerelease=("007",))
    with pytest.raises(SemVerError):
        SemVer(1, 0, 0, build=("a.b",))


def test_semver_is_frozen_and_hashable():
    v = parse_semver("1.0.0")
    with pytest.raises(AttributeError):
        v.major = 2
    assert len({v, parse_semver("1.0.0")}) == 1


def test_spec_precedence_chain():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_semver(lower, higher) == -1
        assert compare_semver(higher, lower) == 1


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-999", "1.0.0-a"),
        ("1.0.0-Z", "1.0.0-a"),
        ("1.0.0-a", "1.0.0-a.0"),
        ("1.0.0-rc.1", "1.0.0"),
        ("0.9.9", "1.0.0-alpha"),
    ],
)
def test_compare_ordering(lower, higher):
    assert compare_semver(lower, higher) == -1
    assert compare_semver(higher, lower) == 1


def test_compare_ignores_build_metadata():
    assert compare_semver("1.0.0+a", "1.0.0+b") == 0
    assert compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert parse_semver("1.0.0+a") != parse_semver("1.0.0+b")


def test_compare_accepts_semver_instances():
    assert compare_semver(SemVer(1, 0, 0), "1.0.0") == 0


def test_compare_rejects_malformed():
    with pytest.raises(SemVerError):
        compare_semver("1.0.0", "1.0")
    with pytest.raises(TypeError):
        compare_semver(None, "1.0.0")


def test_sort_spec_order_from_shuffled_input():
    shuffled = list(SPEC_ORDER)
    random.Random(159).shuffle(shuffled)
    assert [str(v) for v in sort_semver(shuffled)] == SPEC_ORDER


def test_sort_reverse():
    result = sort_semver(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_empty_input():
    assert sort_semver([]) == []
    assert sort_semver(iter(())) == []


def test_sort_build_ties_are_input_order_independent():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a", "0.1.0"]
    expected = ["0.1.0", "1.0.0", "1.0.0+a", "1.0.0+b"]
    assert [str(v) for v in sort_semver(items)] == expected
    assert [str(v) for v in sort_semver(reversed(items))] == expected


def test_sort_keeps_duplicates():
    assert [str(v) for v in sort_semver(["1.0.0", "0.1.0", "1.0.0"])] == [
        "0.1.0",
        "1.0.0",
        "1.0.0",
    ]


def test_sort_accepts_generator_and_instances():
    result = sort_semver(v for v in ["2.0.0", SemVer(1, 0, 0)])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_index_of_malformed_entry():
    with pytest.raises(SemVerError, match="entry 1"):
        sort_semver(["1.0.0", "1.0", "2.0.0"])
    with pytest.raises(TypeError, match="entry 2"):
        sort_semver(["1.0.0", "2.0.0", None])
