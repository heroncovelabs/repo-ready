import random

import pytest

from repo_ready.d28d_semver_sort_149 import (
    SemVer,
    SemVerError,
    compare_semver,
    parse_semver,
    sort_semver,
)


def test_parse_release():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build():
    version = parse_semver("1.0.0-alpha.1.x-y+build.007.sha-5114f85")
    assert version.prerelease == ("alpha", 1, "x-y")
    assert version.build == ("build", "007", "sha-5114f85")
    assert version.is_prerelease


def test_parse_build_only():
    version = parse_semver("1.0.0+20130313144700")
    assert version.prerelease == ()
    assert version.build == ("20130313144700",)
    assert not version.is_prerelease


def test_parse_zero_and_large_numbers():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = 2**64
    assert parse_semver(f"{big}.0.0-{big}").major == big
    assert parse_semver(f"{big}.0.0-{big}").prerelease == (big,)


def test_parse_alphanumeric_with_leading_zero_digits():
    assert parse_semver("1.0.0-0abc").prerelease == ("0abc",)
    assert parse_semver("1.0.0--").prerelease == ("-",)


@pytest.mark.parametrize(
    "text",
    [
        "1.2.3",
        "0.0.0-0",
        "1.0.0-alpha.beta.1",
        "1.0.0-rc.1+build.1",
        "1.0.0+001",
        "10.20.30--x.-y",
    ],
)
def test_str_round_trip(text):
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
        "1.2.3-",
        "1.2.3+",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3-alpha_beta",
        "1.2.3+build!",
        "1.2.3-é",
        "١.2.3",
        "a.b.c",
        "1.2.3-rc+",
    ],
)
def test_parse_rejects_malformed(text):
    with pytest.raises(SemVerError):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(value):
    with pytest.raises(SemVerError, match="must be a str"):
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
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ["a"]},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": ("1",)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": (-1,)},
        {"major": 1, "minor": 0, "patch": 0, "prerelease": (True,)},
        {"major": 1, "minor": 0, "patch": 0, "build": ("a.b",)},
        {"major": 1, "minor": 0, "patch": 0, "build": (1,)},
        {"major": 1, "minor": 0, "patch": 0, "build": "a"},
    ],
)
def test_constructor_validation(kwargs):
    with pytest.raises(SemVerError):
        SemVer(**kwargs)


def test_semver_is_frozen():
    version = SemVer(1, 0, 0)
    with pytest.raises(AttributeError):
        version.major = 2  # type: ignore[misc]


SPEC_ORDER = [
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-beta.2",
    "1.0.0-beta.11",
    "1.0.0-rc.1",
    "1.0.0",
    "2.0.0",
    "2.1.0",
    "2.1.1",
]


def test_compare_follows_spec_order():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_semver(lower, higher) == -1
        assert compare_semver(higher, lower) == 1


def test_compare_numeric_not_lexical():
    assert compare_semver("1.10.0", "1.9.0") == 1
    assert compare_semver("1.0.0-10", "1.0.0-9") == 1
    assert compare_semver("1.0.0-9", "1.0.0-a") == -1


def test_compare_ignores_build_metadata():
    assert compare_semver("1.0.0+a", "1.0.0+b") == 0
    assert compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1") == 0


def test_compare_accepts_semver_instances():
    assert compare_semver(SemVer(1, 0, 0), "1.0.0") == 0


def test_compare_rejects_malformed():
    with pytest.raises(SemVerError):
        compare_semver("1.0.0", "1.0")


def test_sort_empty():
    assert sort_semver([]) == []


def test_sort_spec_order_from_shuffled_input():
    shuffled = SPEC_ORDER[:]
    random.Random(149).shuffle(shuffled)
    assert [str(v) for v in sort_semver(shuffled)] == SPEC_ORDER


def test_sort_reverse():
    result = sort_semver(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_tie_break_on_build_is_deterministic():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a.1", "1.0.0+a"]
    expected = ["1.0.0", "1.0.0+a", "1.0.0+a.1", "1.0.0+b"]
    assert [str(v) for v in sort_semver(items)] == expected
    assert [str(v) for v in sort_semver(reversed(items))] == expected


def test_sort_keeps_duplicates():
    assert [str(v) for v in sort_semver(["1.0.0", "0.1.0", "1.0.0"])] == [
        "0.1.0",
        "1.0.0",
        "1.0.0",
    ]


def test_sort_accepts_generator_and_instances():
    result = sort_semver(v for v in [SemVer(2, 0, 0), "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_index_of_malformed_item():
    with pytest.raises(SemVerError, match="item 2"):
        sort_semver(["1.0.0", "2.0.0", "v3.0.0"])


def test_sort_rejects_non_string_item():
    with pytest.raises(SemVerError, match="item 0"):
        sort_semver([None])


@pytest.mark.parametrize("value", ["1.0.0", b"1.0.0"])
def test_sort_rejects_bare_string(value):
    with pytest.raises(SemVerError, match="not a string"):
        sort_semver(value)
