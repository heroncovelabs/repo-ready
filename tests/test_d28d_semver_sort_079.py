import itertools

import pytest

from repo_ready.d28d_semver_sort_079 import (
    SemVerError,
    Version,
    compare_versions,
    parse_version,
    sort_versions,
)


def test_parse_core_version():
    v = parse_version("1.2.3")
    assert v == Version(1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert v.is_prerelease is False


def test_parse_prerelease_and_build():
    v = parse_version("1.0.0-alpha.1+exp.sha.5114f85")
    assert (v.major, v.minor, v.patch) == (1, 0, 0)
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("exp", "sha", "5114f85")
    assert v.is_prerelease is True


def test_parse_build_only():
    v = parse_version("1.0.0+20130313144700")
    assert v.prerelease == ()
    assert v.build == ("20130313144700",)


@pytest.mark.parametrize(
    "text",
    [
        "0.0.0",
        "1.0.0-0",
        "1.0.0-x-y-z.--",
        "1.0.0-0A.is.legal",
        "1.0.0-alpha+001",
        "1.0.0+21AF26D3----117B344092BD",
        "1.0.0-rc.1+build.1",
        "99999999999999999999.0.0",
    ],
)
def test_round_trip(text):
    assert str(parse_version(text)) == text


def test_large_numbers_preserved():
    v = parse_version("18446744073709551616.0.0-99999999999999999999")
    assert v.major == 2**64
    assert compare_versions(v, "18446744073709551616.0.0") == -1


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
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3-al_pha",
        "1.2.3+bu!ld",
        "1.2.3-α",
        "١.2.3",
        "a.b.c",
        "1.2.3-+",
    ],
)
def test_malformed_strings_rejected(text):
    with pytest.raises(SemVerError):
        parse_version(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.2.3", ["1.2.3"]])
def test_non_string_rejected(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_semver_error_is_value_error():
    assert issubclass(SemVerError, ValueError)


def test_version_constructor_validates():
    with pytest.raises(SemVerError):
        Version(-1, 0, 0)
    with pytest.raises(TypeError):
        Version(True, 0, 0)
    with pytest.raises(TypeError):
        Version("1", 0, 0)
    with pytest.raises(SemVerError):
        Version(1, 0, 0, prerelease=("01",))
    with pytest.raises(SemVerError):
        Version(1, 0, 0, prerelease=("",))
    with pytest.raises(SemVerError):
        Version(1, 0, 0, build=("a b",))
    with pytest.raises(TypeError):
        Version(1, 0, 0, prerelease=["alpha"])
    with pytest.raises(TypeError):
        Version(1, 0, 0, build=(1,))


def test_version_is_frozen():
    v = parse_version("1.0.0")
    with pytest.raises(AttributeError):
        v.major = 2


SPEC_ORDER = [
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
    "2.1.0",
    "2.1.1",
    "10.0.0",
]


def test_compare_follows_spec_precedence():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_versions(lower, higher) == -1
        assert compare_versions(higher, lower) == 1


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("1.0.0-1", "1.0.0-alpha"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-Z", "1.0.0-a"),
        ("1.0.0-a", "1.0.0-a.0"),
        ("1.0.0-999", "1.0.0--"),
        ("0.0.0", "0.0.1"),
        ("1.9.9", "1.10.0"),
    ],
)
def test_compare_edge_cases(lower, higher):
    assert compare_versions(lower, higher) == -1
    assert compare_versions(higher, lower) == 1


def test_compare_ignores_build_metadata():
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert compare_versions(parse_version("1.2.3"), "1.2.3") == 0


def test_compare_rejects_invalid_operands():
    with pytest.raises(SemVerError):
        compare_versions("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_versions("1.0.0", 1)


def test_sort_empty():
    assert sort_versions([]) == []
    assert sort_versions(iter(())) == []


def test_sort_spec_order_from_reversed_input():
    result = sort_versions(reversed(SPEC_ORDER))
    assert [str(v) for v in result] == SPEC_ORDER


def test_sort_reverse():
    result = sort_versions(SPEC_ORDER, reverse=True)
    assert [str(v) for v in result] == SPEC_ORDER[::-1]


def test_sort_is_independent_of_input_order():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a", "1.0.0+1", "1.0.0+01", "1.0.0-rc.1+z"]
    expected = ["1.0.0-rc.1+z", "1.0.0", "1.0.0+01", "1.0.0+1", "1.0.0+a", "1.0.0+b"]
    for perm in itertools.permutations(items):
        assert [str(v) for v in sort_versions(perm)] == expected


def test_sort_keeps_duplicates():
    result = sort_versions(["1.0.0", "0.1.0", "1.0.0"])
    assert [str(v) for v in result] == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_accepts_version_objects():
    a = parse_version("2.0.0")
    result = sort_versions([a, "1.0.0"])
    assert result == [Version(1, 0, 0), a]


def test_sort_rejects_malformed_record():
    with pytest.raises(SemVerError, match="1.0"):
        sort_versions(["1.0.0", "1.0", "2.0.0"])
    with pytest.raises(TypeError):
        sort_versions(["1.0.0", None])
