from __future__ import annotations

import pytest

from repo_ready.pyproject_dependency_lister_c23p1 import (
    DependencyParseError,
    Requirement,
    Specifier,
    normalize_name,
    parse_requirement,
    parse_requirements,
)


def test_plain_name_has_no_extras_specifiers_url_or_marker() -> None:
    req = parse_requirement("requests")
    assert req == Requirement(
        name="requests",
        normalized_name="requests",
        extras=(),
        specifiers=(),
        url=None,
        marker=None,
    )


def test_name_is_normalized_per_pep_503() -> None:
    assert parse_requirement("Zope.Interface_x--y").normalized_name == "zope-interface-x-y"
    assert parse_requirement("Zope.Interface_x--y").name == "Zope.Interface_x--y"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", "a"),
        ("a.b", "a-b"),
        ("a_b", "a-b"),
        ("a---b", "a-b"),
        ("a._-b", "a-b"),
        ("Django", "django"),
    ],
)
def test_normalize_name_variants(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


def test_normalize_name_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_name(None)  # type: ignore[arg-type]


def test_extras_are_normalized_sorted_and_deduplicated() -> None:
    req = parse_requirement("pkg[Socks, tests_extra , socks]")
    assert req.extras == ("socks", "tests-extra")


def test_empty_extras_brackets_are_allowed() -> None:
    assert parse_requirement("pkg[]").extras == ()


def test_specifiers_without_parentheses_keep_written_order() -> None:
    req = parse_requirement("pkg >=1.0, <2.0 ,!=1.5")
    assert req.specifiers == (
        Specifier(">=", "1.0"),
        Specifier("<", "2.0"),
        Specifier("!=", "1.5"),
    )


def test_specifiers_inside_parentheses() -> None:
    req = parse_requirement("pkg (>=1.0,<2)")
    assert req.specifiers == (Specifier(">=", "1.0"), Specifier("<", "2"))


@pytest.mark.parametrize("op", ["~=", "===", "==", "!=", "<=", ">=", "<", ">"])
def test_every_operator_is_accepted(op: str) -> None:
    req = parse_requirement(f"pkg{op}1.2.3")
    assert req.specifiers == (Specifier(op, "1.2.3"),)


def test_wildcard_is_kept_in_version_for_equality_operators() -> None:
    assert parse_requirement("pkg==1.2.*").specifiers == (Specifier("==", "1.2.*"),)
    assert parse_requirement("pkg!=3.*").specifiers == (Specifier("!=", "3.*"),)


def test_pre_release_local_and_epoch_versions() -> None:
    req = parse_requirement("pkg>=1!2.0rc1+local.1")
    assert req.specifiers == (Specifier(">=", "1!2.0rc1+local.1"),)


def test_direct_url_reference() -> None:
    req = parse_requirement("pkg[extra] @ https://example.com/pkg.whl")
    assert req.extras == ("extra",)
    assert req.url == "https://example.com/pkg.whl"
    assert req.specifiers == ()
    assert req.marker is None


def test_direct_url_with_marker() -> None:
    req = parse_requirement("pkg @ file:///tmp/pkg.whl ; sys_platform == 'linux'")
    assert req.url == "file:///tmp/pkg.whl"
    assert req.marker == "sys_platform == 'linux'"


def test_marker_is_kept_as_stripped_source() -> None:
    req = parse_requirement('pkg ; python_version >= "3.11"  ')
    assert req.marker == 'python_version >= "3.11"'
    assert req.specifiers == ()


def test_marker_with_and_or_and_parentheses() -> None:
    marker = "(python_version < '3.8' or os_name == 'nt') and extra == 'dev'"
    req = parse_requirement(f"pkg[dev]>=1 ; {marker}")
    assert req.marker == marker
    assert req.extras == ("dev",)


@pytest.mark.parametrize(
    "marker",
    [
        "python_version in '3.10 3.11'",
        "'linux' in sys_platform",
        "platform_machine not in 'arm64 aarch64'",
        "platform.python_implementation == 'CPython'",
        "os.name != 'nt'",
        "implementation_version >= '3'",
        "extra == 'a' or extra == 'b' and python_version < '4'",
        "((python_version < '4'))",
    ],
)
def test_valid_markers_are_accepted(marker: str) -> None:
    assert parse_requirement(f"pkg ; {marker}").marker == marker


def test_marker_operator_spacing_is_normalized_for_not_in() -> None:
    req = parse_requirement("pkg ; 'x' not   in  sys_platform")
    assert req.marker == "'x' not   in  sys_platform"


def test_surrounding_whitespace_is_ignored() -> None:
    req = parse_requirement("   pkg[a]  (==1.0)   ")
    assert req.name == "pkg"
    assert req.extras == ("a",)
    assert req.specifiers == (Specifier("==", "1.0"),)


def test_name_with_dots_and_digits() -> None:
    req = parse_requirement("ruamel.yaml2>=0.17")
    assert req.normalized_name == "ruamel-yaml2"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "-pkg",
        "pkg-",
        "pkg name",
        "pkg>=",
        "pkg>=1.0,",
        "pkg,>=1.0",
        "pkg>=1.0 extra",
        "pkg==1.0.*.x*",
        "pkg>=1.*",
        "pkg~=1.*",
        "pkg===1.*",
        "pkg[",
        "pkg[a",
        "pkg[a,,b]",
        "pkg[bad name]",
        "pkg(>=1.0",
        "pkg>=1.0)",
        "pkg(>=1.0))",
        "pkg @",
        "pkg @ https://x y",
        "pkg ;",
        "pkg ;   ",
        "pkg ; python_version",
        "pkg ; python_version >=",
        "pkg ; python_version >= '3' and",
        "pkg ; (python_version >= '3'",
        "pkg ; python_version >= '3'))",
        "pkg ; python_version >> '3'",
        "pkg ; unknown_var == 'x'",
        "pkg ; not python_version",
        "pkg ; python_version == 'x' python_version == 'y'",
        "pkg ; ()",
        "pkg ; python_version == 3",
        "pkg ; python_version === 'x' 'y'",
        "pkg ; python_version == 'unterminated",
        "pkg ; python_version == `x`",
    ],
)
def test_invalid_strings_raise_parse_error(bad: str) -> None:
    with pytest.raises(DependencyParseError):
        parse_requirement(bad)


def test_parse_error_is_a_value_error() -> None:
    assert issubclass(DependencyParseError, ValueError)


@pytest.mark.parametrize("bad", [None, 3, b"requests", ["requests"]])
def test_non_string_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        parse_requirement(bad)  # type: ignore[arg-type]


def test_parse_requirements_preserves_order() -> None:
    reqs = parse_requirements(["Zed>=1", "alpha", "Mid[x]"])
    assert [r.normalized_name for r in reqs] == ["zed", "alpha", "mid"]


def test_parse_requirements_empty_iterable() -> None:
    assert parse_requirements([]) == []
    assert parse_requirements(iter(())) == []


def test_parse_requirements_rejects_single_string() -> None:
    with pytest.raises(TypeError):
        parse_requirements("requests")  # type: ignore[arg-type]


def test_parse_requirements_propagates_invalid_entry() -> None:
    with pytest.raises(DependencyParseError):
        parse_requirements(["ok", "bad name"])


def test_parsing_is_deterministic() -> None:
    text = "Pkg[B,a] (>=1,<2) ; python_version >= '3.11'"
    assert parse_requirement(text) == parse_requirement(text)
    assert parse_requirement(text).extras == ("a", "b")
