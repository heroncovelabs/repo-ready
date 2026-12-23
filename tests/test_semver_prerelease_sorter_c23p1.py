import itertools

import pytest

from repo_ready.semver_prerelease_sorter_c23p1 import (
    SemVer,
    SemVerError,
    compare_versions,
    parse_semver,
    precedence_key,
    sort_versions,
)


def test_parse_core_only() -> None:
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build() -> None:
    version = parse_semver("1.0.0-alpha.1+build.001.sha-5114f85")
    assert version == SemVer(1, 0, 0, ("alpha", "1"), ("build", "001", "sha-5114f85"))
    assert version.is_prerelease


def test_parse_build_only() -> None:
    version = parse_semver("2.0.0+20130313144700")
    assert version.prerelease == ()
    assert version.build == ("20130313144700",)
    assert not version.is_prerelease


@pytest.mark.parametrize(
    "text",
    [
        "0.0.0",
        "10.20.30",
        "1.0.0-0",
        "1.0.0-0A.is.legal",
        "1.0.0-x-y-z.--",
        "1.0.0--",
        "1.0.0-alpha+001",
        "1.0.0+0.build.1-rc.10000aaa-kk-0.1",
        "99999999999999999999.0.0",
    ],
)
def test_round_trip(text: str) -> None:
    assert str(parse_semver(text)) == text


def test_large_numbers_are_exact() -> None:
    assert parse_semver("99999999999999999999.0.0").major == 99999999999999999999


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
    ],
)
def test_parse_rejects_invalid(text: str) -> None:
    with pytest.raises(SemVerError, match="invalid semantic version"):
        parse_semver(text)


def test_semver_error_is_value_error() -> None:
    assert issubclass(SemVerError, ValueError)


@pytest.mark.parametrize("value", [None, 123, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError, match="version must be a string"):
        parse_semver(value)  # type: ignore[arg-type]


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
    "1.10.0",
    "2.0.0",
    "10.0.0",
]


def test_spec_example_order() -> None:
    shuffled = SPEC_ORDER[7:] + SPEC_ORDER[:7][::-1]
    assert sorted(shuffled) != SPEC_ORDER
    assert sort_versions(shuffled) == SPEC_ORDER


def test_reverse_order() -> None:
    assert sort_versions(SPEC_ORDER, reverse=True) == SPEC_ORDER[::-1]


@pytest.mark.parametrize(
    ("lower", "higher"),
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-alpha", "1.0.0"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-999", "1.0.0-a"),
        ("1.0.0-1", "1.0.0-1a"),
        ("1.0.0-Z", "1.0.0-a"),
        ("1.0.0-alpha", "1.0.0-alpha.0"),
        ("1.0.0-rc.1", "1.0.0-rc.1.0"),
        ("1.0.0-a.b", "1.0.0-a-b"),
        ("0.9.9", "1.0.0-0"),
    ],
)
def test_compare_lower_higher(lower: str, higher: str) -> None:
    assert compare_versions(lower, higher) == -1
    assert compare_versions(higher, lower) == 1
    assert precedence_key(parse_semver(lower)) < precedence_key(parse_semver(higher))


def test_build_metadata_ignored_for_precedence() -> None:
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert compare_versions("1.2.3", "1.2.3") == 0


def test_compare_rejects_invalid() -> None:
    with pytest.raises(SemVerError):
        compare_versions("1.0.0", "1.0")
    with pytest.raises(SemVerError):
        compare_versions("01.0.0", "1.0.0")


def test_ties_are_broken_deterministically() -> None:
    versions = ["1.0.0+zeta", "1.0.0", "1.0.0+alpha", "1.0.0-rc.1+b", "1.0.0-rc.1+a"]
    expected = ["1.0.0-rc.1+a", "1.0.0-rc.1+b", "1.0.0", "1.0.0+alpha", "1.0.0+zeta"]
    for permutation in itertools.permutations(versions):
        assert sort_versions(permutation) == expected


def test_duplicates_are_kept() -> None:
    assert sort_versions(["1.0.0", "0.1.0", "1.0.0"]) == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_empty_and_generator() -> None:
    assert sort_versions([]) == []
    assert sort_versions(v for v in ["2.0.0", "1.0.0"]) == ["1.0.0", "2.0.0"]


def test_sort_does_not_mutate_input() -> None:
    versions = ["2.0.0", "1.0.0"]
    sort_versions(versions)
    assert versions == ["2.0.0", "1.0.0"]


def test_sort_rejects_invalid_entry() -> None:
    with pytest.raises(SemVerError, match="'1.0'"):
        sort_versions(["1.0.0", "1.0", "2.0.0"])


def test_sort_rejects_non_string_entry() -> None:
    with pytest.raises(TypeError):
        sort_versions(["1.0.0", 2])  # type: ignore[list-item]


def test_sort_rejects_bare_string() -> None:
    with pytest.raises(TypeError, match="not a string"):
        sort_versions("1.0.0")
