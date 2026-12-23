import random

import pytest

from repo_ready.semver_prerelease_sorter_a23p1 import (
    SemVer,
    SemVerError,
    compare_versions,
    parse_version,
    sort_version_strings,
    sort_versions,
)

# The ordering example from SemVer 2.0 section 11.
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


def test_parse_release_version():
    v = parse_version("1.2.3")
    assert v == SemVer(1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert v.is_prerelease is False


def test_parse_prerelease_and_build():
    v = parse_version("1.0.0-alpha.1+build.001.sha-5114f85")
    assert (v.major, v.minor, v.patch) == (1, 0, 0)
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("build", "001", "sha-5114f85")
    assert v.is_prerelease is True


def test_parse_build_only():
    v = parse_version("1.0.0+20130313144700")
    assert v.prerelease == ()
    assert v.build == ("20130313144700",)


def test_prerelease_may_contain_hyphens():
    v = parse_version("1.0.0-x-y-z.--")
    assert v.prerelease == ("x-y-z", "--")


def test_large_numbers_are_parsed_exactly():
    v = parse_version("99999999999999999999.0.1")
    assert v.major == 99999999999999999999


@pytest.mark.parametrize(
    "text",
    [
        "0.0.0",
        "1.2.3",
        "1.0.0-0.3.7",
        "1.0.0-alpha+001",
        "1.0.0-rc.1+build.1",
        "10.20.30-x.7.z.92",
    ],
)
def test_str_round_trips(text):
    assert str(parse_version(text)) == text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("1", "MAJOR.MINOR.PATCH"),
        ("1.2", "MAJOR.MINOR.PATCH"),
        ("1.2.3.4", "MAJOR.MINOR.PATCH"),
        ("v1.2.3", "major"),
        (" 1.2.3", "major"),
        ("1.2.3 ", "patch"),
        ("01.2.3", "leading zero"),
        ("1.02.3", "leading zero"),
        ("1.2.03", "leading zero"),
        ("1.a.3", "minor"),
        ("1..3", "minor"),
        ("-1.2.3", "MAJOR.MINOR.PATCH"),
        ("1.2.3-", "empty pre-release"),
        ("1.2.3+", "empty build"),
        ("1.2.3-+build", "empty pre-release"),
        ("1.2.3-alpha..1", "empty pre-release identifier"),
        ("1.2.3-alpha.", "empty pre-release identifier"),
        ("1.2.3-01", "leading zero"),
        ("1.2.3-alpha.007", "leading zero"),
        ("1.2.3-alpha_beta", "invalid character"),
        ("1.2.3-alpha+build+again", "invalid character"),
        ("1.2.3+build..1", "empty build identifier"),
        ("1.2.3+bu!ld", "invalid character"),
        ("1.2.3-é", "invalid character"),
        ("١.2.3", "major"),
    ],
)
def test_invalid_versions_raise(text, message):
    with pytest.raises(SemVerError, match=message):
        parse_version(text)


def test_semver_error_is_value_error():
    with pytest.raises(ValueError):
        parse_version("not-a-version")


@pytest.mark.parametrize("value", [None, 123, 1.0, b"1.2.3"])
def test_non_string_raises_type_error(value):
    with pytest.raises(TypeError):
        parse_version(value)


def test_build_metadata_allows_leading_zeros():
    assert parse_version("1.0.0+001.0002").build == ("001", "0002")


def test_compare_spec_order_pairwise():
    for i, lower in enumerate(SPEC_ORDER):
        for higher in SPEC_ORDER[i + 1 :]:
            assert compare_versions(lower, higher) == -1
            assert compare_versions(higher, lower) == 1
        assert compare_versions(lower, lower) == 0


@pytest.mark.parametrize(
    ("lower", "higher"),
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-rc.1", "1.0.0"),
        ("0.9.9", "1.0.0-alpha"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-999", "1.0.0-a"),
        ("1.0.0-Beta", "1.0.0-alpha"),
        ("1.0.0-alpha", "1.0.0-alpha.0"),
        ("1.0.0-a.b", "1.0.0-a.b.c"),
        ("1.0.0-1a", "1.0.0-a"),
    ],
)
def test_compare_precedence(lower, higher):
    assert compare_versions(lower, higher) == -1
    assert compare_versions(higher, lower) == 1


def test_compare_ignores_build_metadata():
    assert compare_versions("1.0.0+a", "1.0.0+b") == 0
    assert compare_versions("1.0.0-rc.1+x", "1.0.0-rc.1") == 0


def test_compare_accepts_parsed_versions():
    assert compare_versions(parse_version("1.0.0"), "1.0.1") == -1


def test_compare_rejects_invalid_input():
    with pytest.raises(SemVerError):
        compare_versions("1.0.0", "1.0")


def test_sort_spec_order_from_shuffled_input():
    shuffled = list(SPEC_ORDER)
    random.Random(1234).shuffle(shuffled)
    assert shuffled != SPEC_ORDER
    assert sort_version_strings(shuffled) == SPEC_ORDER


def test_sort_reverse():
    assert sort_version_strings(SPEC_ORDER, reverse=True) == SPEC_ORDER[::-1]


def test_sort_versions_returns_semver_objects():
    result = sort_versions(["1.0.1", "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(1, 0, 1)]


def test_sort_mixed_inputs():
    result = sort_versions([parse_version("2.0.0"), "1.0.0"])
    assert [str(v) for v in result] == ["1.0.0", "2.0.0"]


def test_sort_numeric_fields_not_lexicographic():
    assert sort_version_strings(["1.10.0", "1.2.0", "1.9.0"]) == [
        "1.2.0",
        "1.9.0",
        "1.10.0",
    ]


def test_sort_equal_precedence_is_deterministic():
    versions = ["1.0.0+zeta", "1.0.0+alpha", "1.0.0", "1.0.0+beta"]
    expected = ["1.0.0", "1.0.0+alpha", "1.0.0+beta", "1.0.0+zeta"]
    for seed in range(5):
        shuffled = list(versions)
        random.Random(seed).shuffle(shuffled)
        assert sort_version_strings(shuffled) == expected


def test_sort_keeps_duplicates():
    assert sort_version_strings(["1.0.0", "0.1.0", "1.0.0"]) == [
        "0.1.0",
        "1.0.0",
        "1.0.0",
    ]


def test_sort_empty_and_generator_inputs():
    assert sort_versions([]) == []
    assert sort_version_strings(v for v in ["0.2.0", "0.1.0"]) == ["0.1.0", "0.2.0"]


def test_sort_does_not_mutate_input():
    versions = ["2.0.0", "1.0.0"]
    sort_version_strings(versions)
    assert versions == ["2.0.0", "1.0.0"]


def test_sort_rejects_invalid_entry():
    with pytest.raises(SemVerError, match="leading zero"):
        sort_version_strings(["1.0.0", "1.0.0-01"])


def test_sort_rejects_bare_string():
    with pytest.raises(TypeError):
        sort_versions("1.0.0")


def test_sort_rejects_non_string_entry():
    with pytest.raises(TypeError):
        sort_versions(["1.0.0", 2])
