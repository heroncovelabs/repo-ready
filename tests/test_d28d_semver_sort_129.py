import random

import pytest

from repo_ready.d28d_semver_sort_129 import (
    SemVer,
    SemVerError,
    compare_versions,
    parse_semver,
    precedence_key,
    sort_versions,
)

# Precedence example from section 11 of the SemVer 2.0.0 spec.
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


def test_parse_plain_release():
    v = parse_semver("1.2.3")
    assert v == SemVer(1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert v.is_prerelease is False


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
    assert v == SemVer(1, 0, 0, ("alpha", "1"), ("exp", "sha", "5114f85"))
    assert v.is_prerelease is True


def test_parse_build_only():
    assert parse_semver("1.0.0+20130313144700").build == ("20130313144700",)


def test_prerelease_may_contain_hyphens():
    v = parse_semver("1.0.0-x-y-z.--")
    assert v.prerelease == ("x-y-z", "--")


def test_build_allows_leading_zeros():
    assert parse_semver("1.0.0+001.0a").build == ("001", "0a")


def test_alphanumeric_prerelease_with_leading_zero_is_allowed():
    assert parse_semver("1.0.0-0a.00x").prerelease == ("0a", "00x")


def test_zero_and_huge_boundaries():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = "99999999999999999999999"
    v = parse_semver(f"{big}.{big}.{big}")
    assert v.major == int(big)
    assert str(v) == f"{big}.{big}.{big}"


@pytest.mark.parametrize(
    "text",
    ["1.2.3", "0.0.0-0", "1.0.0-alpha.1+exp.sha.5114f85", "1.0.0+001", "2.0.0-x-y"],
)
def test_str_round_trips(text):
    assert str(parse_semver(text)) == text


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
        "1.2.3\n",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "-1.2.3",
        "1.-2.3",
        "a.b.c",
        "1..3",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-+build",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3+a+b",
        "1.2.3-01",
        "1.2.3-alpha.007",
        "1.2.3-alpha_beta",
        "1.2.3-é",
        "１.2.3",
        "1.2.3-١",
    ],
)
def test_malformed_strings_rejected(text):
    with pytest.raises(SemVerError):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 123, 1.2, b"1.2.3", ["1.2.3"]])
def test_non_string_rejected(value):
    with pytest.raises(SemVerError, match="must be a string"):
        parse_semver(value)


def test_semver_error_is_value_error():
    assert issubclass(SemVerError, ValueError)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"major": -1, "minor": 0, "patch": 0},
        {"major": True, "minor": 0, "patch": 0},
        {"major": 1.0, "minor": 0, "patch": 0},
        {"major": 1, "minor": "0", "patch": 0},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ["alpha"]},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": (1,)},
        {"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)},
    ],
)
def test_constructor_validates(kwargs):
    with pytest.raises(SemVerError):
        SemVer(**kwargs)


def test_semver_is_frozen():
    v = SemVer(1, 0, 0)
    with pytest.raises(AttributeError):
        v.major = 2  # type: ignore[misc]


def test_spec_precedence_chain():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_versions(lower, higher) == -1
        assert compare_versions(higher, lower) == 1


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-999", "1.0.0-a"),
        ("1.0.0-B", "1.0.0-a"),
        ("1.0.0-rc.1", "1.0.0-rc.1.0"),
        ("0.9.9", "1.0.0-alpha"),
    ],
)
def test_pairwise_precedence(lower, higher):
    assert compare_versions(lower, higher) == -1
    assert compare_versions(higher, lower) == 1


def test_build_metadata_ignored_for_precedence():
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert precedence_key(parse_semver("1.0.0+a")) == precedence_key(
        parse_semver("1.0.0")
    )
    # Equality stays structural.
    assert parse_semver("1.0.0+a") != parse_semver("1.0.0")


def test_compare_accepts_semver_instances():
    assert compare_versions(SemVer(1, 0, 0), "1.0.0") == 0


def test_compare_rejects_malformed():
    with pytest.raises(SemVerError):
        compare_versions("1.0.0", "1.0")


def test_sort_empty():
    assert sort_versions([]) == []
    assert sort_versions(iter(())) == []


def test_sort_spec_order_from_shuffled_input():
    shuffled = list(SPEC_ORDER)
    random.Random(129).shuffle(shuffled)
    assert [str(v) for v in sort_versions(shuffled)] == SPEC_ORDER


def test_sort_reverse():
    result = sort_versions(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_is_deterministic_across_input_orders():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a", "1.0.0-rc.1+z", "1.0.0-rc.1", "0.1.0"]
    expected = ["0.1.0", "1.0.0-rc.1", "1.0.0-rc.1+z", "1.0.0", "1.0.0+a", "1.0.0+b"]
    rng = random.Random(129)
    for _ in range(20):
        rng.shuffle(items)
        assert [str(v) for v in sort_versions(items)] == expected


def test_sort_keeps_duplicates():
    result = sort_versions(["1.0.0", "1.0.0", "0.1.0"])
    assert [str(v) for v in result] == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_accepts_mixed_inputs():
    result = sort_versions([SemVer(2, 0, 0), "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_malformed_index():
    with pytest.raises(SemVerError, match=r"item 1: .*'1\.0'"):
        sort_versions(["1.0.0", "1.0", "2.0.0"])


def test_sort_rejects_non_string_item():
    with pytest.raises(SemVerError, match="item 0"):
        sort_versions([None])  # type: ignore[list-item]
