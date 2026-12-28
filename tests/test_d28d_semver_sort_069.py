import dataclasses

import pytest

from repo_ready.d28d_semver_sort_069 import (
    SemVer,
    compare_semver,
    parse_semver,
    sort_semver,
)


# --- parsing -------------------------------------------------------------

def test_parse_core_version():
    v = parse_semver("1.2.3")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert str(v) == "1.2.3"


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+build.5")
    assert v.prerelease == ("alpha", "1")
    assert v.build == ("build", "5")
    assert str(v) == "1.0.0-alpha.1+build.5"


def test_parse_zero_core_and_large_numbers():
    v = parse_semver("0.0.0")
    assert (v.major, v.minor, v.patch) == (0, 0, 0)
    big = parse_semver("123456789.10.11")
    assert big.major == 123456789


def test_parse_build_may_have_leading_zeros():
    v = parse_semver("1.0.0+001")
    assert v.build == ("001",)


def test_parse_prerelease_hyphenated_identifier():
    v = parse_semver("1.0.0-x-y.z")
    assert v.prerelease == ("x-y", "z")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "1.2",
        "1.2.3.4",
        "v1.2.3",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3-01",
        "1.2.3-alpha..1",
        "1.2.3-",
        "1.2.3+",
        "1.2.3+a..b",
        "1.2.3+a_b",
        "1.2.3 ",
        " 1.2.3",
        "1.2.3\n",
        "-1.2.3",
        "1.2.3-α",
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_semver(bad)


@pytest.mark.parametrize("bad", [None, 123, 1.2, b"1.2.3", ["1.2.3"]])
def test_parse_rejects_non_strings(bad):
    with pytest.raises(TypeError):
        parse_semver(bad)


# --- dataclass validation -----------------------------------------------

def test_semver_is_frozen_dataclass():
    v = SemVer(1, 2, 3)
    assert dataclasses.is_dataclass(v)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.major = 9  # type: ignore[misc]


def test_semver_direct_construction_defaults():
    v = SemVer(0, 1, 0, ("rc", "1"), ("sha",))
    assert str(v) == "0.1.0-rc.1+sha"


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_negative_numbers(field):
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: -1}
    with pytest.raises(ValueError):
        SemVer(**kwargs)


@pytest.mark.parametrize("field", ["major", "minor", "patch"])
def test_semver_rejects_non_int_numbers(field):
    kwargs = {"major": 1, "minor": 1, "patch": 1, field: "1"}
    with pytest.raises(TypeError):
        SemVer(**kwargs)
    kwargs[field] = True
    with pytest.raises(TypeError):
        SemVer(**kwargs)


def test_semver_rejects_bad_identifiers():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("01",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, build=("",))
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease=["rc"])
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, build=(3,))


# --- comparison ----------------------------------------------------------

@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("1.0.0", "2.0.0", -1),
        ("1.10.0", "1.2.0", 1),
        ("1.2.10", "1.2.9", 1),
        ("1.0.0", "1.0.0", 0),
        ("1.0.0-alpha", "1.0.0", -1),
        ("1.0.0", "1.0.0-alpha", 1),
        ("1.0.0-alpha", "1.0.0-alpha.1", -1),
        ("1.0.0-alpha.1", "1.0.0-alpha.beta", -1),
        ("1.0.0-alpha.beta", "1.0.0-beta", -1),
        ("1.0.0-beta", "1.0.0-beta.2", -1),
        ("1.0.0-beta.2", "1.0.0-beta.11", -1),
        ("1.0.0-beta.11", "1.0.0-rc.1", -1),
        ("1.0.0-rc.1", "1.0.0", -1),
        ("1.0.0-2", "1.0.0-10", -1),
        ("1.0.0-2", "1.0.0-alpha", -1),
        ("1.0.0+build.1", "1.0.0+build.2", 0),
        ("1.0.0+zzz", "1.0.0", 0),
    ],
)
def test_compare_spec_examples(left, right, expected):
    assert compare_semver(left, right) == expected


def test_compare_accepts_semver_objects():
    assert compare_semver(SemVer(1, 0, 0), "1.0.0-rc.1") == 1


def test_compare_rejects_invalid_input():
    with pytest.raises(ValueError):
        compare_semver("1.0", "1.0.0")
    with pytest.raises(TypeError):
        compare_semver("1.0.0", None)


# --- sorting -------------------------------------------------------------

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


def test_sort_spec_example_order():
    shuffled = list(reversed(SPEC_ORDER))
    assert [str(v) for v in sort_semver(shuffled)] == SPEC_ORDER


def test_sort_returns_new_list_and_accepts_semver_objects():
    items = [SemVer(2, 0, 0), "1.0.0"]
    result = sort_semver(items)
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]
    assert items[0] == SemVer(2, 0, 0)


def test_sort_empty_input():
    assert sort_semver([]) == []
    assert sort_semver(iter([])) == []


def test_sort_single_item():
    assert [str(v) for v in sort_semver(["3.2.1"])] == ["3.2.1"]


def test_sort_build_metadata_tie_break_is_deterministic():
    result = [str(v) for v in sort_semver(["1.0.0+b", "1.0.0+a", "1.0.0"])]
    assert result == ["1.0.0", "1.0.0+a", "1.0.0+b"]
    result2 = [str(v) for v in sort_semver(["1.0.0+a", "1.0.0", "1.0.0+b"])]
    assert result2 == result


def test_sort_rejects_bare_string_and_malformed_items():
    with pytest.raises(TypeError):
        sort_semver("1.0.0")
    with pytest.raises(ValueError):
        sort_semver(["1.0.0", "bad"])
    with pytest.raises(TypeError):
        sort_semver([None])


# --- awkward edge cases --------------------------------------------------

def test_parse_zero_prerelease_identifiers():
    assert parse_semver("1.0.0-0").prerelease == ("0",)
    assert parse_semver("1.0.0-0A").prerelease == ("0A",)
    assert compare_semver("1.0.0-0", "1.0.0-0A") == -1


def test_numeric_prerelease_sorts_before_alphanumeric_at_same_position():
    assert compare_semver("1.0.0-1", "1.0.0-a") == -1
    assert compare_semver("1.0.0-10", "1.0.0-9a") == -1
    assert compare_semver("1.0.0-9a", "1.0.0-10") == 1


def test_semver_rejects_empty_and_non_tuple_identifiers():
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, prerelease=("",))
    with pytest.raises(ValueError):
        SemVer(1, 0, 0, build=("",))
    with pytest.raises(TypeError):
        SemVer(1, 0, 0, prerelease="rc")


def test_round_trip_preserves_text():
    for text in ("0.0.0", "1.0.0-rc.1", "1.0.0+exp.sha.5114f85", "2.1.0-x-y.z+a-b"):
        assert str(parse_semver(text)) == text


def test_sort_single_malformed_item_among_numbers_is_refused():
    with pytest.raises(ValueError):
        sort_semver(["1.0.0", "2.0.0", "3.x.0", "4.0.0"])


def test_parse_still_works_after_refused_input():
    with pytest.raises(ValueError):
        parse_semver("1.0")
    assert str(parse_semver("1.0.0")) == "1.0.0"
    assert [str(v) for v in sort_semver(["2.0.0", "1.0.0"])] == ["1.0.0", "2.0.0"]


def test_sort_first_and_last_positions():
    result = [str(v) for v in sort_semver(["0.0.1", "9.9.9", "0.0.0-rc.1"])]
    assert result == ["0.0.0-rc.1", "0.0.1", "9.9.9"]
