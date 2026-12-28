import dataclasses
import random

import pytest

from repo_ready.d28d_semver_sort_009 import (
    SemVer,
    compare_semver,
    parse_semver,
    precedence_key,
    sort_semver,
)

# Precedence chain from the SemVer 2.0.0 spec, section 11.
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
    v = parse_semver("1.0.0+20130313144700")
    assert v.prerelease == ()
    assert v.build == ("20130313144700",)


def test_parse_boundary_values():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = "9" * 30
    v = parse_semver(f"{big}.0.0")
    assert v.major == int(big)


@pytest.mark.parametrize(
    "text",
    [
        "1.0.0-0",
        "1.0.0-x-y-z.--",
        "1.0.0-0a",
        "1.0.0-0A.is.legal",
        "1.0.0--",
        "1.0.0+001",
        "1.0.0+-",
        "1.0.0-rc.1+build.1",
    ],
)
def test_parse_accepts_valid_identifiers(text):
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
        "1.2.3-al_pha",
        "1.2.3+bu!ld",
        "1.2.3-é",
        "١.2.3",
        "a.b.c",
        "1.2.3-rc+b+c",
    ],
)
def test_parse_rejects_malformed(text):
    with pytest.raises(ValueError, match="invalid semantic version"):
        parse_semver(text)


@pytest.mark.parametrize("value", [None, 123, 1.0, b"1.2.3", ["1.2.3"], True])
def test_parse_rejects_non_string(value):
    with pytest.raises(TypeError, match="must be a str"):
        parse_semver(value)


def test_semver_is_frozen():
    v = parse_semver("1.2.3")
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.major = 2  # type: ignore[misc]


def test_str_round_trip():
    text = "10.20.30-rc.1.x+meta.7"
    assert str(parse_semver(text)) == text


@pytest.mark.parametrize(
    "lower, higher",
    [
        ("1.0.0", "2.0.0"),
        ("2.0.0", "2.1.0"),
        ("2.1.0", "2.1.1"),
        ("1.9.0", "1.10.0"),
        ("1.0.0-alpha", "1.0.0"),
        ("1.0.0-1", "1.0.0-alpha"),
        ("1.0.0-2", "1.0.0-10"),
        ("1.0.0-alpha", "1.0.0-alpha.0"),
        ("1.0.0-Beta", "1.0.0-alpha"),
        ("0.9.9", "1.0.0-0"),
    ],
)
def test_compare_ordering(lower, higher):
    assert compare_semver(lower, higher) == -1
    assert compare_semver(higher, lower) == 1


def test_compare_spec_chain():
    for lower, higher in zip(SPEC_ORDER, SPEC_ORDER[1:]):
        assert compare_semver(lower, higher) == -1


def test_compare_ignores_build_metadata():
    assert compare_semver("1.0.0+a", "1.0.0+b") == 0
    assert compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1") == 0


def test_compare_accepts_semver_instances():
    assert compare_semver(SemVer(1, 0, 0), "1.0.0") == 0
    assert compare_semver(parse_semver("1.0.1"), SemVer(1, 0, 0)) == 1


def test_compare_rejects_invalid_operands():
    with pytest.raises(ValueError):
        compare_semver("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_semver("1.0.0", None)  # type: ignore[arg-type]


def test_precedence_key_matches_compare():
    keys = [precedence_key(v) for v in SPEC_ORDER]
    assert keys == sorted(keys)
    assert precedence_key("1.0.0+build") == precedence_key("1.0.0")


def test_sort_empty_input():
    assert sort_semver([]) == []
    assert sort_semver(iter(())) == []


def test_sort_spec_order_from_shuffles():
    rng = random.Random(9)
    for _ in range(20):
        shuffled = SPEC_ORDER[:]
        rng.shuffle(shuffled)
        assert sort_semver(shuffled) == SPEC_ORDER


def test_sort_reverse():
    assert sort_semver(SPEC_ORDER, reverse=True) == SPEC_ORDER[::-1]


def test_sort_numeric_not_lexical():
    assert sort_semver(["1.10.0", "1.2.0", "1.9.0"]) == ["1.2.0", "1.9.0", "1.10.0"]


def test_sort_keeps_duplicates():
    assert sort_semver(["1.0.0", "0.1.0", "1.0.0"]) == ["0.1.0", "1.0.0", "1.0.0"]


def test_sort_build_ties_are_deterministic():
    expected = ["1.0.0", "1.0.0+a", "1.0.0+b", "1.0.1"]
    assert sort_semver(["1.0.1", "1.0.0+b", "1.0.0", "1.0.0+a"]) == expected
    assert sort_semver(["1.0.0+a", "1.0.0", "1.0.1", "1.0.0+b"]) == expected


def test_sort_does_not_mutate_input():
    items = ["2.0.0", "1.0.0"]
    sort_semver(items)
    assert items == ["2.0.0", "1.0.0"]


def test_sort_reports_index_of_malformed_entry():
    with pytest.raises(ValueError, match=r"versions\[1\]"):
        sort_semver(["1.0.0", "1.0", "2.0.0"])


def test_sort_reports_index_of_non_string_entry():
    with pytest.raises(TypeError, match=r"versions\[2\]"):
        sort_semver(["1.0.0", "2.0.0", 3])  # type: ignore[list-item]


@pytest.mark.parametrize("value", ["1.0.0", b"1.0.0"])
def test_sort_rejects_single_string(value):
    with pytest.raises(TypeError, match="not a single string"):
        sort_semver(value)  # type: ignore[arg-type]
