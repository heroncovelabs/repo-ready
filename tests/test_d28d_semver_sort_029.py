import random

import pytest

from repo_ready.d28d_semver_sort_029 import (
    SemVer,
    compare_versions,
    parse_semver,
    sort_versions,
)


def test_parse_core_version():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1.x-y+build.001.sha-5114f85")
    assert v == SemVer(1, 0, 0, ("alpha", 1, "x-y"), ("build", "001", "sha-5114f85"))
    assert v.is_prerelease is True


def test_parse_build_only():
    v = parse_semver("1.0.0+20130313144700")
    assert v.prerelease == ()
    assert v.build == ("20130313144700",)
    assert v.is_prerelease is False


def test_parse_zero_and_large_numbers():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = 2**70
    assert parse_semver(f"{big}.0.{big}") == SemVer(big, 0, big)


def test_parse_alphanumeric_identifiers_with_digits():
    assert parse_semver("1.0.0-0a.01a.-").prerelease == ("0a", "01a", "-")


@pytest.mark.parametrize(
    "text",
    [
        "1.2.3",
        "0.0.0",
        "1.0.0-alpha",
        "1.0.0-0.3.7",
        "1.0.0-x.7.z.92",
        "1.0.0-alpha+001",
        "1.0.0+21AF26D3----117B344092BD",
        "1.0.0-rc.1+build.1",
    ],
)
def test_str_round_trip(text):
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
        "1.2.3-",
        "1.2.3+",
        "1.2.3-+b",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3-alpha_beta",
        "1.2.3+build!",
        "1.2.3 ",
        " 1.2.3",
        "1.2.3\n",
        "1.a.3",
        "1.2.3-é",
        "１.2.3",
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError, match="invalid semantic version"):
        parse_semver(bad)


@pytest.mark.parametrize("bad", [None, 1, 1.2, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(bad):
    with pytest.raises(TypeError):
        parse_semver(bad)


def test_semver_is_frozen():
    v = parse_semver("1.2.3")
    with pytest.raises(AttributeError):
        v.major = 2  # type: ignore[misc]


# Precedence chain taken from the SemVer 2.0.0 specification, item 11.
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


def test_compare_spec_chain_pairwise():
    for i, lower in enumerate(SPEC_ORDER):
        for higher in SPEC_ORDER[i + 1 :]:
            assert compare_versions(lower, higher) == -1
            assert compare_versions(higher, lower) == 1
        assert compare_versions(lower, lower) == 0


def test_compare_numeric_not_lexical():
    assert compare_versions("1.10.0", "1.2.0") == 1
    assert compare_versions("1.0.0-rc.10", "1.0.0-rc.9") == 1


def test_compare_numeric_identifier_below_alphanumeric():
    assert compare_versions("1.0.0-1", "1.0.0-a") == -1
    assert compare_versions("1.0.0-999", "1.0.0-0a") == -1


def test_compare_alphanumeric_is_ascii_order():
    assert compare_versions("1.0.0-Beta", "1.0.0-alpha") == -1
    assert compare_versions("1.0.0--", "1.0.0-0a") == -1


def test_compare_ignores_build_metadata():
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0


def test_compare_accepts_semver_instances():
    assert compare_versions(SemVer(1, 0, 0), "1.0.0-rc.1") == 1


def test_compare_rejects_invalid():
    with pytest.raises(ValueError):
        compare_versions("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_versions("1.0.0", None)


def test_sort_empty():
    assert sort_versions([]) == []


def test_sort_spec_order_from_shuffle():
    shuffled = list(SPEC_ORDER)
    random.Random(29).shuffle(shuffled)
    assert [str(v) for v in sort_versions(shuffled)] == SPEC_ORDER


def test_sort_reverse():
    result = sort_versions(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_is_deterministic_for_build_ties():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a.2", "1.0.0+a"]
    expected = ["1.0.0", "1.0.0+a", "1.0.0+a.2", "1.0.0+b"]
    for seed in range(5):
        shuffled = list(items)
        random.Random(seed).shuffle(shuffled)
        assert [str(v) for v in sort_versions(shuffled)] == expected


def test_sort_keeps_duplicates():
    result = sort_versions(["1.0.0", "0.1.0", "1.0.0"])
    assert [str(v) for v in result] == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_accepts_generator_and_instances():
    result = sort_versions(v for v in ["2.0.0", SemVer(1, 0, 0)])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_does_not_mutate_input():
    items = ["2.0.0", "1.0.0"]
    sort_versions(items)
    assert items == ["2.0.0", "1.0.0"]


def test_sort_reports_index_of_malformed_item():
    with pytest.raises(ValueError, match=r"item 1: invalid semantic version: 'nope'"):
        sort_versions(["1.0.0", "nope", "2.0.0"])


def test_sort_reports_index_of_non_string_item():
    with pytest.raises(TypeError, match="item 2"):
        sort_versions(["1.0.0", "2.0.0", 3])


@pytest.mark.parametrize("bad", ["1.0.0", b"1.0.0"])
def test_sort_rejects_bare_string(bad):
    with pytest.raises(TypeError):
        sort_versions(bad)
