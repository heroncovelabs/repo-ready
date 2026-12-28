from __future__ import annotations

import pytest

from repo_ready.d28d_semver_sort_139 import (
    SemVer,
    SemVerError,
    compare_semver,
    is_valid_semver,
    parse_semver,
    sort_semver,
)

# Precedence example chain from the SemVer 2.0.0 specification (item 11).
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


def test_parse_core_version() -> None:
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build() -> None:
    version = parse_semver("1.0.0-alpha.1+exp.sha.5114f85")
    assert version.prerelease == ("alpha", "1")
    assert version.build == ("exp", "sha", "5114f85")
    assert version.is_prerelease


def test_parse_build_only() -> None:
    version = parse_semver("1.0.0+20130313144700")
    assert version.prerelease == ()
    assert version.build == ("20130313144700",)
    assert not version.is_prerelease


@pytest.mark.parametrize(
    "text",
    [
        "0.0.0",
        "1.0.0-0",
        "1.0.0-0A.is.legal",
        "1.0.0-x-y-z.--",
        "1.0.0--",
        "1.0.0+001",
        "1.0.0-rc.1+build.1",
        "99999999999999999999.0.0",
    ],
)
def test_valid_versions_round_trip(text: str) -> None:
    assert is_valid_semver(text)
    assert str(parse_semver(text)) == text


def test_large_numbers_are_exact() -> None:
    version = parse_semver("99999999999999999999.0.0")
    assert version.major == 99999999999999999999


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
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3+build..1",
        "1.2.3-al_pha",
        "1.2.3+bu!ld",
        "1.2.3-é",
        "a.b.c",
        "١.2.3",
    ],
)
def test_malformed_versions_rejected(text: str) -> None:
    assert not is_valid_semver(text)
    with pytest.raises(SemVerError):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 1, 1.0, b"1.2.3", ["1.2.3"]])
def test_non_string_input(value: object) -> None:
    assert not is_valid_semver(value)
    with pytest.raises(TypeError):
        parse_semver(value)  # type: ignore[arg-type]


def test_semver_error_is_value_error() -> None:
    assert issubclass(SemVerError, ValueError)


def test_constructor_validates_fields() -> None:
    with pytest.raises(SemVerError):
        SemVer(-1, 0, 0)
    with pytest.raises(TypeError):
        SemVer(True, 0, 0)
    with pytest.raises(TypeError):
        SemVer(1, "0", 0)  # type: ignore[arg-type]
    with pytest.raises(SemVerError):
        SemVer(1, 0, 0, prerelease=("01",))
    with pytest.raises(SemVerError):
        SemVer(1, 0, 0, build=("",))
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["alpha"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=(1,))  # type: ignore[arg-type]


def test_spec_precedence_chain() -> None:
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_semver(lower, higher) == -1
        assert compare_semver(higher, lower) == 1


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("1.0.0", "2.0.0", -1),
        ("2.0.0", "2.1.0", -1),
        ("2.1.0", "2.1.1", -1),
        ("1.10.0", "1.9.0", 1),
        ("1.0.0-2", "1.0.0-10", -1),
        ("1.0.0-999", "1.0.0-a", -1),
        ("1.0.0-B", "1.0.0-a", -1),
        ("1.0.0-alpha", "1.0.0-alpha.0", -1),
        ("1.0.0-rc.1", "0.9.9", 1),
        ("1.0.0", "1.0.0", 0),
        ("1.0.0+a", "1.0.0+b", 0),
        ("1.0.0-rc.1+x", "1.0.0-rc.1", 0),
    ],
)
def test_compare(left: str, right: str, expected: int) -> None:
    assert compare_semver(left, right) == expected


def test_compare_accepts_semver_instances() -> None:
    assert compare_semver(SemVer(1, 0, 0), "1.0.1") == -1


def test_compare_rejects_malformed() -> None:
    with pytest.raises(SemVerError):
        compare_semver("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_semver("1.0.0", None)  # type: ignore[arg-type]


def test_sort_spec_order_from_reversed_input() -> None:
    result = sort_semver(reversed(SPEC_ORDER))
    assert [str(version) for version in result] == SPEC_ORDER


def test_sort_reverse() -> None:
    result = sort_semver(SPEC_ORDER, reverse=True)
    assert [str(version) for version in result] == SPEC_ORDER[::-1]


def test_sort_empty() -> None:
    assert sort_semver([]) == []


def test_sort_keeps_duplicates() -> None:
    result = sort_semver(["1.0.0", "0.1.0", "1.0.0"])
    assert [str(version) for version in result] == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_build_ties_are_input_order_independent() -> None:
    values = ["1.0.0+b", "1.0.0+a", "1.0.0-rc.1+z", "1.0.0+a.1"]
    expected = ["1.0.0-rc.1+z", "1.0.0+a", "1.0.0+a.1", "1.0.0+b"]
    assert [str(v) for v in sort_semver(values)] == expected
    assert [str(v) for v in sort_semver(reversed(values))] == expected


def test_sort_mixed_strings_and_instances() -> None:
    result = sort_semver(["2.0.0", SemVer(1, 0, 0)])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_index_of_malformed_entry() -> None:
    with pytest.raises(SemVerError, match=r"versions\[1\]"):
        sort_semver(["1.0.0", "1.0", "2.0.0"])
    with pytest.raises(TypeError, match=r"versions\[0\]"):
        sort_semver([None])  # type: ignore[list-item]


def test_sort_rejects_bare_string() -> None:
    with pytest.raises(TypeError):
        sort_semver("1.0.0")


def test_semver_is_frozen() -> None:
    version = parse_semver("1.2.3")
    with pytest.raises(AttributeError):
        version.major = 2  # type: ignore[misc]
