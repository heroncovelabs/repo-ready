import pytest

from repo_ready.d28d_semver_sort_169 import (
    SemVer,
    compare_semver,
    parse_semver,
    precedence_key,
    sort_semver,
)


def test_parse_plain_release():
    assert parse_semver("1.2.3") == SemVer(1, 2, 3)


def test_parse_prerelease_and_build():
    v = parse_semver("1.0.0-alpha.1+build.5.sha-0a1b")
    assert v == SemVer(1, 0, 0, ("alpha", "1"), ("build", "5", "sha-0a1b"))


def test_parse_build_only():
    v = parse_semver("1.0.0+001")
    assert v.prerelease == ()
    assert v.build == ("001",)


def test_parse_zero_and_large_numbers():
    assert parse_semver("0.0.0") == SemVer(0, 0, 0)
    big = 2**64
    assert parse_semver(f"{big}.0.1").major == big


@pytest.mark.parametrize(
    "text",
    [
        "1.0.0",
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-0.3.7",
        "1.0.0-x.7.z.92",
        "1.0.0-x-y-z.--",
        "1.0.0-0alpha",
        "1.0.0-alpha+001",
        "1.0.0+20130313144700",
        "1.0.0-beta+exp.sha.5114f85",
        "1.0.0+21AF26D3----117B344092BD",
    ],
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
        "1.2.3-alpha..1",
        "1.2.3-alpha.",
        "1.2.3+build..1",
        "1.2.3-01",
        "1.2.3-alpha.01",
        "1.2.3-al_pha",
        "1.2.3+bu!ld",
        "1.2.3-é",
        "１.2.3",
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError, match="invalid semantic version"):
        parse_semver(bad)


@pytest.mark.parametrize("bad", [None, 1, 1.0, b"1.0.0", ["1.0.0"]])
def test_parse_rejects_non_strings(bad):
    with pytest.raises(TypeError, match="must be a str"):
        parse_semver(bad)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"major": -1, "minor": 0, "patch": 0}, ValueError),
        ({"major": 1, "minor": "0", "patch": 0}, TypeError),
        ({"major": True, "minor": 0, "patch": 0}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ["rc"]}, TypeError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("01",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "prerelease": ("a.b",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "build": ("b!",)}, ValueError),
        ({"major": 1, "minor": 0, "patch": 0, "build": (1,)}, ValueError),
    ],
)
def test_constructor_rejects_invalid_fields(kwargs, error):
    with pytest.raises(error):
        SemVer(**kwargs)


def test_spec_precedence_chain():
    chain = [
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
    for lower, higher in zip(chain, chain[1:]):
        assert compare_semver(lower, higher) == -1
        assert compare_semver(higher, lower) == 1


def test_numeric_not_lexical_core_ordering():
    assert compare_semver("1.10.0", "1.9.0") == 1
    assert compare_semver("1.0.10", "1.0.9") == 1


def test_numeric_identifier_sorts_before_alphanumeric():
    assert compare_semver("1.0.0-1", "1.0.0-a") == -1
    assert compare_semver("1.0.0-999", "1.0.0-0a") == -1


def test_alphanumeric_identifiers_compare_in_ascii_order():
    assert compare_semver("1.0.0-Beta", "1.0.0-alpha") == -1
    assert compare_semver("1.0.0--", "1.0.0-0a") == -1


def test_build_metadata_ignored_for_precedence():
    assert compare_semver("1.0.0+a", "1.0.0+b") == 0
    assert compare_semver("1.0.0-rc.1+x", "1.0.0-rc.1") == 0
    assert precedence_key("1.0.0+a") == precedence_key("1.0.0")


def test_compare_accepts_semver_instances():
    assert compare_semver(SemVer(1, 0, 0), parse_semver("1.0.0")) == 0
    assert compare_semver(SemVer(1, 0, 0, ("rc",)), "1.0.0") == -1


def test_compare_rejects_invalid_operands():
    with pytest.raises(ValueError):
        compare_semver("1.0.0", "nope")
    with pytest.raises(TypeError):
        compare_semver(None, "1.0.0")


def test_sort_empty_input():
    assert sort_semver([]) == []


def test_sort_orders_by_precedence():
    result = sort_semver(["1.0.0", "1.0.0-rc.1", "0.9.0", "1.0.0-alpha", "1.10.0", "1.2.0"])
    assert [str(v) for v in result] == [
        "0.9.0",
        "1.0.0-alpha",
        "1.0.0-rc.1",
        "1.0.0",
        "1.2.0",
        "1.10.0",
    ]


def test_sort_reverse():
    result = sort_semver(["1.0.0-rc.1", "2.0.0", "1.0.0"], reverse=True)
    assert [str(v) for v in result] == ["2.0.0", "1.0.0", "1.0.0-rc.1"]


def test_sort_is_deterministic_for_equal_precedence():
    items = ["1.0.0+b", "1.0.0", "1.0.0+a"]
    expected = ["1.0.0", "1.0.0+a", "1.0.0+b"]
    assert [str(v) for v in sort_semver(items)] == expected
    assert [str(v) for v in sort_semver(reversed(items))] == expected


def test_sort_keeps_duplicates():
    result = sort_semver(["1.0.0", "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(1, 0, 0)]


def test_sort_accepts_generator_and_mixed_inputs():
    result = sort_semver(v for v in [SemVer(2, 0, 0), "1.0.0"])
    assert result == [SemVer(1, 0, 0), SemVer(2, 0, 0)]


def test_sort_reports_index_of_malformed_record():
    with pytest.raises(ValueError, match=r"record 1: invalid semantic version: 'v1\.0\.0'"):
        sort_semver(["1.0.0", "v1.0.0"])


def test_sort_reports_index_of_non_string_record():
    with pytest.raises(TypeError, match="record 2: version must be a str"):
        sort_semver(["1.0.0", "2.0.0", 3])


def test_semver_is_immutable_and_hashable():
    v = parse_semver("1.2.3-rc.1+b")
    with pytest.raises(AttributeError):
        v.major = 9
    assert len({v, parse_semver("1.2.3-rc.1+b")}) == 1
