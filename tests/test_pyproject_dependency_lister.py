import tomllib
from pathlib import Path

import pytest

from repo_ready.pyproject_audit import PYPROJECT
from repo_ready.pyproject_dependency_lister import (
    DependencyEntry,
    Requirement,
    RequirementError,
    Specifier,
    list_pyproject_dependencies,
    normalize_name,
    parse_marker,
    parse_requirement,
    parse_specifiers,
)


# --- normalize_name -------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("requests", "requests"),
        ("Friendly_Bard", "friendly-bard"),
        ("FRIENDLY..bard", "friendly-bard"),
        ("a__b--c", "a-b-c"),
        ("zope.interface", "zope-interface"),
        ("x", "x"),
        ("Django2", "django2"),
    ],
)
def test_normalize_name_follows_pep503(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "-foo", "foo-", "_foo", "foo bar", "foo/bar", "foo!"])
def test_normalize_name_rejects_invalid_names(raw: str) -> None:
    with pytest.raises(RequirementError):
        normalize_name(raw)


# --- parse_specifiers -----------------------------------------------------


def test_parse_specifiers_blank_is_empty() -> None:
    assert parse_specifiers("") == ()
    assert parse_specifiers("   ") == ()


def test_parse_specifiers_keeps_order_and_strips_whitespace() -> None:
    assert parse_specifiers(" >=1.0 , <2.0 ") == (
        Specifier(">=", "1.0"),
        Specifier("<", "2.0"),
    )


@pytest.mark.parametrize("op", ["~=", "===", "==", "!=", "<=", ">=", "<", ">"])
def test_parse_specifiers_accepts_every_operator(op: str) -> None:
    version = "1.4" if op == "~=" else "1.0"
    assert parse_specifiers(f"{op}{version}") == (Specifier(op, version),)


def test_parse_specifiers_allows_wildcards_on_equality_only() -> None:
    assert parse_specifiers("==1.*") == (Specifier("==", "1.*"),)
    assert parse_specifiers("!=2.0.*") == (Specifier("!=", "2.0.*"),)


def test_parse_specifiers_allows_pre_post_dev_and_local_versions() -> None:
    assert parse_specifiers(">=1.0rc1,<2.0.post1,!=1.5.dev2,==1.0+local.1") == (
        Specifier(">=", "1.0rc1"),
        Specifier("<", "2.0.post1"),
        Specifier("!=", "1.5.dev2"),
        Specifier("==", "1.0+local.1"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "1.0",  # no operator
        ">=",  # no version
        ">=1.0,",  # trailing comma
        ">=1.0,,<2",  # empty clause
        ">=1.0 2.0",  # two versions in one clause
        "!1.0",  # unknown operator
        ">=1.*",  # wildcard on ordering operator
        "==*",  # bare wildcard
        "==1.*.2",  # wildcard not at the end
        "==1.**",  # repeated wildcard
        "~=1",  # compatible release needs two segments
        "~=v",  # compatible release without a release segment
    ],
)
def test_parse_specifiers_rejects_invalid_sets(text: str) -> None:
    with pytest.raises(RequirementError):
        parse_specifiers(text)


def test_specifier_str_round_trips() -> None:
    assert str(Specifier(">=", "1.2")) == ">=1.2"


# --- parse_marker ---------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("python_version < '3.8'", "python_version < '3.8'"),
        ("python_version<'3.8'", "python_version < '3.8'"),
        ('python_version>="3.11"', 'python_version >= "3.11"'),
        ("os.name == 'nt'", "os_name == 'nt'"),
        ("sys.platform == 'darwin'", "sys_platform == 'darwin'"),
        (
            "platform.python_implementation == 'CPython'",
            "platform_python_implementation == 'CPython'",
        ),
        (
            "sys_platform == 'win32' and python_version >= '3.11'",
            "sys_platform == 'win32' and python_version >= '3.11'",
        ),
        (
            "(os_name == 'nt' or sys_platform == 'win32') and python_version < '3.9'",
            "(os_name == 'nt' or sys_platform == 'win32') and python_version < '3.9'",
        ),
        ("extra == 'socks'", "extra == 'socks'"),
        ("python_version in '3.8 3.9'", "python_version in '3.8 3.9'"),
        ("python_version not   in '3.8'", "python_version not in '3.8'"),
        ("'3.8' in python_version", "'3.8' in python_version"),
        ("  python_version < '3'  ", "python_version < '3'"),
        ('python_version == "3.8"', 'python_version == "3.8"'),
        ("python_full_version ~= '3.8.1'", "python_full_version ~= '3.8.1'"),
        ("implementation_name === 'cpython'", "implementation_name === 'cpython'"),
        ("python_version != python_full_version", "python_version != python_full_version"),
    ],
)
def test_parse_marker_canonicalises(source: str, expected: str) -> None:
    assert parse_marker(source) == expected


def test_parse_marker_is_deterministic() -> None:
    source = "os.name=='nt'   and  ( sys.platform == 'win32' or python_version<'3' )"
    first = parse_marker(source)
    assert all(parse_marker(source) == first for _ in range(3))
    assert first == "os_name == 'nt' and (sys_platform == 'win32' or python_version < '3')"


def test_parse_marker_keeps_flat_precedence_text() -> None:
    # ``and`` binds tighter than ``or``; the canonical text keeps the written order.
    source = "sys_platform == 'a' or python_version < '3' and os_name == 'nt'"
    assert parse_marker(source) == source


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("unknown_var == 'x'", "unknown environment marker variable"),
        ("platform.foo == 'x'", "unknown environment marker variable"),
        ("python_version == 3.8", "unexpected character"),
        ("python_version ! '3'", "unexpected character"),
        ("python_version < 'unterminated", "unexpected character"),
        ("python_version ==", "incomplete comparison"),
        ("python_version", "missing operator"),
        ("python_version 'x'", "expected comparison operator"),
        ("(python_version < '3'", "unbalanced parenthesis"),
        ("python_version < '3')", "unexpected token"),
        ("python_version < '3' and", "incomplete environment marker"),
        ("python_version < '3' or or", "expected variable or string"),
        ("not python_version == '3'", "expected variable or string"),
        ("python_version not '3'", "expected comparison operator"),
        ("python_version < '3' python_version", "unexpected token"),
        ("()", "expected variable or string"),
    ],
)
def test_parse_marker_rejects_invalid_markers(source: str, fragment: str) -> None:
    with pytest.raises(RequirementError, match=fragment):
        parse_marker(source)


# --- parse_requirement: names, extras, specifiers -------------------------


def test_bare_name() -> None:
    req = parse_requirement("requests")
    assert req == Requirement(
        name="requests",
        normalized_name="requests",
        extras=(),
        specifiers=(),
        url=None,
        marker=None,
    )


def test_name_is_normalized_but_original_is_kept() -> None:
    req = parse_requirement("Friendly_Bard")
    assert req.name == "Friendly_Bard"
    assert req.normalized_name == "friendly-bard"


def test_extras_are_normalized_deduplicated_and_sorted() -> None:
    req = parse_requirement("foo[Security, bar_baz,security]")
    assert req.extras == ("bar-baz", "security")


def test_empty_extras_brackets() -> None:
    assert parse_requirement("foo[]").extras == ()
    assert parse_requirement("foo[ ]").extras == ()


def test_whitespace_between_name_and_extras_and_before_specifier() -> None:
    req = parse_requirement("  foo  [a] >= 1.0 ")
    assert req.name == "foo"
    assert req.extras == ("a",)
    assert req.specifiers == (Specifier(">=", "1.0"),)


def test_exact_pin_with_no_space() -> None:
    req = parse_requirement("requests==2.31.0")
    assert req.specifiers == (Specifier("==", "2.31.0"),)


def test_multiple_specifiers_in_document_order() -> None:
    req = parse_requirement("attrs>=23.1,<24,!=23.2.0")
    assert req.specifiers == (
        Specifier(">=", "23.1"),
        Specifier("<", "24"),
        Specifier("!=", "23.2.0"),
    )


def test_parenthesised_specifiers() -> None:
    req = parse_requirement("Django (>=4.2, <5.0)")
    assert req.name == "Django"
    assert req.normalized_name == "django"
    assert req.specifiers == (Specifier(">=", "4.2"), Specifier("<", "5.0"))


def test_compatible_release_specifier() -> None:
    assert parse_requirement("attrs~=23.1").specifiers == (Specifier("~=", "23.1"),)


def test_name_with_dots_and_digits() -> None:
    req = parse_requirement("zope.interface5>=5")
    assert req.normalized_name == "zope-interface5"


# --- parse_requirement: markers -------------------------------------------


def test_marker_is_parsed_and_canonicalised() -> None:
    req = parse_requirement("click[colors]>=8,<9 ; python_version<'3.11'")
    assert req.extras == ("colors",)
    assert req.specifiers == (Specifier(">=", "8"), Specifier("<", "9"))
    assert req.marker == "python_version < '3.11'"
    assert req.url is None


def test_marker_without_specifiers() -> None:
    req = parse_requirement('colorama ; sys_platform == "win32"')
    assert req.specifiers == ()
    assert req.marker == 'sys_platform == "win32"'


def test_marker_separator_inside_quotes_is_not_a_split_point() -> None:
    req = parse_requirement("foo ; extra == 'a;b'")
    assert req.marker == "extra == 'a;b'"


def test_marker_with_parenthesised_specifier_block() -> None:
    req = parse_requirement("foo (>=1) ; python_version>'3'")
    assert req.specifiers == (Specifier(">=", "1"),)
    assert req.marker == "python_version > '3'"


def test_empty_marker_is_rejected() -> None:
    with pytest.raises(RequirementError, match="empty"):
        parse_requirement("foo ; ")


def test_unknown_marker_variable_is_rejected() -> None:
    with pytest.raises(RequirementError, match="unknown environment marker variable"):
        parse_requirement("foo ; bogus == 'x'")


# --- parse_requirement: direct references ---------------------------------


def test_direct_url_reference() -> None:
    req = parse_requirement("pkg @ https://example.invalid/pkg-1.0.tar.gz")
    assert req.name == "pkg"
    assert req.url == "https://example.invalid/pkg-1.0.tar.gz"
    assert req.specifiers == ()
    assert req.marker is None


def test_direct_url_without_spaces_around_at() -> None:
    req = parse_requirement("pkg@https://example.invalid/pkg.whl")
    assert req.url == "https://example.invalid/pkg.whl"


def test_direct_url_with_marker_after_whitespace() -> None:
    req = parse_requirement("pkg @ https://example.invalid/pkg.whl ; python_version < '3.8'")
    assert req.url == "https://example.invalid/pkg.whl"
    assert req.marker == "python_version < '3.8'"


@pytest.mark.parametrize(
    "text",
    [
        "pkg @",
        "pkg @   ",
        "pkg @ https://a b",
        "pkg @ https://x.invalid/a.whl;python_version<'3.8'",
    ],
)
def test_invalid_direct_references(text: str) -> None:
    with pytest.raises(RequirementError):
        parse_requirement(text)


# --- parse_requirement: invalid input -------------------------------------


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("", "missing project name"),
        ("   ", "missing project name"),
        ("-foo", "missing project name"),
        ("foo-", "invalid version specifier"),
        ("foo[bar", "unterminated extras"),
        ("foo[bad extra]", "invalid extra"),
        ("foo[bar,]", "invalid extra"),
        ("foo[,bar]", "invalid extra"),
        ("foo (>=1", "unterminated version specifier"),
        ("foo 1.0", "invalid version specifier"),
        ("foo>=", "invalid version specifier"),
        ("foo>=1 2", "invalid version specifier"),
        ("foo>=1,,<2", "invalid version specifier"),
        ("foo>=1.*", "wildcard not allowed"),
        ("foo~=1", "release segments"),
        ("foo ! 1", "invalid version specifier"),
    ],
)
def test_invalid_requirements(text: str, fragment: str) -> None:
    with pytest.raises(RequirementError, match=fragment):
        parse_requirement(text)


def test_non_string_input_is_rejected() -> None:
    with pytest.raises(RequirementError, match="must be a string"):
        parse_requirement(None)  # type: ignore[arg-type]


def test_requirement_error_is_a_value_error() -> None:
    assert issubclass(RequirementError, ValueError)


def test_dataclasses_are_frozen() -> None:
    req = parse_requirement("foo")
    with pytest.raises(AttributeError):
        req.name = "bar"  # type: ignore[misc]


# --- list_pyproject_dependencies ------------------------------------------


DOCUMENT = """\
[build-system]
requires = ["setuptools>=68,<70"]
build-backend = "setuptools.build_meta"

[project]
name = "demo"
version = "1.0.0"
dependencies = [
    "Requests==2.31.0",
    "attrs~=23.1",
    "click[colors]>=8,<9; python_version >= '3.11'",
    "pkg @ https://example.invalid/pkg-1.0.tar.gz",
]

[project.optional-dependencies]
test = ["pytest>=7,<9"]
Docs_Extra = ["sphinx>=7"]
"""


def _write(root: Path, text: str) -> Path:
    (root / PYPROJECT).write_text(text, encoding="utf-8")
    return root


def test_lists_runtime_then_optional_groups_in_document_order(tmp_path: Path) -> None:
    entries = list_pyproject_dependencies(_write(tmp_path, DOCUMENT))
    assert [(entry.group, entry.requirement.name) for entry in entries] == [
        (None, "Requests"),
        (None, "attrs"),
        (None, "click"),
        (None, "pkg"),
        ("test", "pytest"),
        ("Docs_Extra", "sphinx"),
    ]
    assert all(isinstance(entry, DependencyEntry) for entry in entries)


def test_listed_requirements_are_fully_parsed(tmp_path: Path) -> None:
    entries = list_pyproject_dependencies(_write(tmp_path, DOCUMENT))
    requests, _, click, pkg, _, _ = (entry.requirement for entry in entries)
    assert requests.normalized_name == "requests"
    assert click.extras == ("colors",)
    assert click.marker == "python_version >= '3.11'"
    assert pkg.url == "https://example.invalid/pkg-1.0.tar.gz"


def test_listing_is_deterministic(tmp_path: Path) -> None:
    root = _write(tmp_path, DOCUMENT)
    assert list_pyproject_dependencies(root) == list_pyproject_dependencies(root)


def test_missing_project_table_gives_empty_list(tmp_path: Path) -> None:
    assert list_pyproject_dependencies(_write(tmp_path, "[tool.x]\na = 1\n")) == []


def test_project_without_dependency_keys_gives_empty_list(tmp_path: Path) -> None:
    assert list_pyproject_dependencies(_write(tmp_path, '[project]\nname = "demo"\n')) == []


def test_empty_optional_table_gives_no_optional_entries(tmp_path: Path) -> None:
    text = '[project]\nname = "demo"\ndependencies = ["foo"]\n[project.optional-dependencies]\n'
    entries = list_pyproject_dependencies(_write(tmp_path, text))
    assert [entry.group for entry in entries] == [None]


def test_optional_group_with_empty_list_is_skipped(tmp_path: Path) -> None:
    text = '[project]\nname = "demo"\n[project.optional-dependencies]\ndev = []\n'
    assert list_pyproject_dependencies(_write(tmp_path, text)) == []


def test_accepts_str_path(tmp_path: Path) -> None:
    _write(tmp_path, DOCUMENT)
    assert len(list_pyproject_dependencies(Path(str(tmp_path)))) == 6


def test_dependencies_must_be_a_list_of_strings(tmp_path: Path) -> None:
    with pytest.raises(RequirementError, match="project.dependencies must be a list of strings"):
        list_pyproject_dependencies(_write(tmp_path, '[project]\ndependencies = "foo"\n'))
    with pytest.raises(RequirementError, match="project.dependencies must be a list of strings"):
        list_pyproject_dependencies(_write(tmp_path, '[project]\ndependencies = ["foo", 3]\n'))


def test_invalid_runtime_entry_names_its_location(tmp_path: Path) -> None:
    text = '[project]\ndependencies = ["ok", "bad name!!"]\n'
    with pytest.raises(RequirementError, match=r"^project\.dependencies: "):
        list_pyproject_dependencies(_write(tmp_path, text))


def test_invalid_optional_entry_names_its_group(tmp_path: Path) -> None:
    text = '[project]\nname = "demo"\n[project.optional-dependencies]\ntest = ["foo >= 1 2"]\n'
    with pytest.raises(RequirementError, match=r"^project\.optional-dependencies\.test: "):
        list_pyproject_dependencies(_write(tmp_path, text))


def test_optional_dependencies_must_be_a_table(tmp_path: Path) -> None:
    text = '[project]\noptional-dependencies = ["foo"]\n'
    with pytest.raises(RequirementError, match="optional-dependencies must be a table"):
        list_pyproject_dependencies(_write(tmp_path, text))


def test_optional_group_must_be_a_list_of_strings(tmp_path: Path) -> None:
    text = '[project]\nname = "demo"\n[project.optional-dependencies]\ntest = "pytest"\n'
    with pytest.raises(RequirementError, match="must be a list of strings"):
        list_pyproject_dependencies(_write(tmp_path, text))


def test_project_must_be_a_table(tmp_path: Path) -> None:
    with pytest.raises(RequirementError, match=r"\[project\] must be a table"):
        list_pyproject_dependencies(_write(tmp_path, 'project = "demo"\n'))


def test_malformed_toml_raises_decode_error(tmp_path: Path) -> None:
    with pytest.raises(tomllib.TOMLDecodeError):
        list_pyproject_dependencies(_write(tmp_path, "[project\nname = "))


def test_missing_pyproject_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list_pyproject_dependencies(tmp_path)
