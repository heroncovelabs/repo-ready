import pytest

from repo_ready.pyproject_dependency_lister_n23p1 import (
    Requirement,
    RequirementError,
    list_pyproject_dependencies,
    normalize_name,
    parse_requirement,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("requests", "requests"),
        ("Django", "django"),
        ("zope.interface", "zope-interface"),
        ("Foo__Bar--baz..qux", "foo-bar-baz-qux"),
        ("  typing_extensions  ", "typing-extensions"),
        ("a", "a"),
        ("A1", "a1"),
    ],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "  ", "-foo", "foo-", ".foo", "foo bar", "foo!"])
def test_normalize_name_rejects_invalid(raw: str) -> None:
    with pytest.raises(RequirementError):
        normalize_name(raw)


def test_normalize_name_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_name(None)  # type: ignore[arg-type]


def test_parse_bare_name() -> None:
    assert parse_requirement("Requests") == Requirement(name="requests")


def test_parse_full_requirement() -> None:
    req = parse_requirement('Foo_Bar[Security, socks] >= 2.8.1, < 3 ; python_version < "3.12"')
    assert req == Requirement(
        name="foo-bar",
        extras=("security", "socks"),
        specifiers=(">=2.8.1", "<3"),
        marker='python_version < "3.12"',
    )


def test_extras_are_normalized_deduplicated_and_sorted() -> None:
    req = parse_requirement("pkg[Zeta, alpha_one, Alpha.One]")
    assert req.extras == ("alpha-one", "zeta")


def test_empty_extras_brackets_allowed() -> None:
    assert parse_requirement("pkg[]").extras == ()


def test_specifiers_keep_written_order_and_drop_whitespace() -> None:
    req = parse_requirement("pkg <2 , >= 1.0 , != 1.5.*")
    assert req.specifiers == ("<2", ">=1.0", "!=1.5.*")


@pytest.mark.parametrize("op", ["~=", "==", "!=", "<=", ">=", "<", ">", "==="])
def test_all_operators(op: str) -> None:
    assert parse_requirement(f"pkg{op}1.0").specifiers == (f"{op}1.0",)


def test_parenthesized_specifiers() -> None:
    req = parse_requirement("pkg (>=1.0,<2.0)")
    assert req.specifiers == (">=1.0", "<2.0")


def test_wildcard_and_local_versions() -> None:
    req = parse_requirement("pkg==1.4.*,!=2.0+local.1,>=1!2.0rc1")
    assert req.specifiers == ("==1.4.*", "!=2.0+local.1", ">=1!2.0rc1")


def test_arbitrary_equality_keeps_raw_version() -> None:
    assert parse_requirement("pkg===foobar").specifiers == ("===foobar",)


def test_marker_without_specifiers() -> None:
    req = parse_requirement("pywin32; sys_platform == 'win32'")
    assert req.specifiers == ()
    assert req.marker == "sys_platform == 'win32'"


def test_marker_with_parentheses_and_semicolon_in_string() -> None:
    req = parse_requirement("pkg>=1; (os_name == 'nt' or extra == 'a;b') and python_version >= '3.9'")
    assert req.specifiers == (">=1",)
    assert req.marker == "(os_name == 'nt' or extra == 'a;b') and python_version >= '3.9'"


def test_direct_reference() -> None:
    req = parse_requirement("Pip @ https://example.com/pip-24.0.whl")
    assert req == Requirement(name="pip", url="https://example.com/pip-24.0.whl")


def test_direct_reference_with_extras_and_marker() -> None:
    req = parse_requirement("pkg[cli]@ file:///tmp/pkg.tar.gz ; python_version >= '3.10'")
    assert req.extras == ("cli",)
    assert req.url == "file:///tmp/pkg.tar.gz"
    assert req.marker == "python_version >= '3.10'"


def test_as_dict_has_fixed_shape() -> None:
    req = parse_requirement("pkg[b,a]>=1; os_name == 'posix'")
    assert req.as_dict() == {
        "name": "pkg",
        "extras": ["a", "b"],
        "specifiers": [">=1"],
        "url": None,
        "marker": "os_name == 'posix'",
    }
    assert list(req.as_dict()) == ["name", "extras", "specifiers", "url", "marker"]


def test_parsing_is_deterministic() -> None:
    text = "pkg[z,y,x]>=1,<2; python_version > '3'"
    assert parse_requirement(text) == parse_requirement(text)
    assert parse_requirement(text).as_dict() == parse_requirement(text).as_dict()


def test_requirement_is_immutable() -> None:
    req = parse_requirement("pkg")
    with pytest.raises(AttributeError):
        req.name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "-pkg",
        "pkg[",
        "pkg[a,,b]",
        "pkg[a b]",
        "pkg 1.0",
        "pkg>=",
        "pkg=>1.0",
        "pkg>=1.0 <2",
        "pkg>=1.*",
        "pkg==1.*.2",
        "pkg==*",
        "pkg>=.1",
        "pkg>=1,",
        "pkg (>=1.0",
        "pkg;",
        "pkg; ",
        "pkg; python_version < '3",
        "pkg; (python_version < '3'",
        "pkg; python_version < '3')",
        "pkg @",
        "pkg @ https://example.com/a.whl; python_version > '3'",
        "pkg @ https://example.com/a.whl extra",
    ],
)
def test_parse_rejects_invalid(raw: str) -> None:
    with pytest.raises(RequirementError):
        parse_requirement(raw)


def test_requirement_error_is_value_error() -> None:
    with pytest.raises(ValueError):
        parse_requirement("pkg>=")


@pytest.mark.parametrize("value", [None, 3, b"pkg", ["pkg"]])
def test_parse_rejects_non_string(value: object) -> None:
    with pytest.raises(TypeError):
        parse_requirement(value)  # type: ignore[arg-type]


PYPROJECT = """
[project]
name = "demo"
dependencies = [
    "Requests>=2.31",
    "tomli; python_version < '3.11'",
]

[project.optional-dependencies]
Test_Suite = ["pytest>=8", "pytest-cov"]
docs = ["Sphinx[Docs]~=7.2"]
"""


def test_list_pyproject_dependencies() -> None:
    assert list_pyproject_dependencies(PYPROJECT) == [
        {
            "group": "",
            "name": "requests",
            "extras": [],
            "specifiers": [">=2.31"],
            "url": None,
            "marker": None,
        },
        {
            "group": "",
            "name": "tomli",
            "extras": [],
            "specifiers": [],
            "url": None,
            "marker": "python_version < '3.11'",
        },
        {
            "group": "docs",
            "name": "sphinx",
            "extras": ["docs"],
            "specifiers": ["~=7.2"],
            "url": None,
            "marker": None,
        },
        {
            "group": "test-suite",
            "name": "pytest",
            "extras": [],
            "specifiers": [">=8"],
            "url": None,
            "marker": None,
        },
        {
            "group": "test-suite",
            "name": "pytest-cov",
            "extras": [],
            "specifiers": [],
            "url": None,
            "marker": None,
        },
    ]


def test_list_pyproject_dependencies_is_deterministic() -> None:
    assert list_pyproject_dependencies(PYPROJECT) == list_pyproject_dependencies(PYPROJECT)


@pytest.mark.parametrize("text", ["", "[tool.other]\nx = 1\n", "[project]\nname = 'x'\n"])
def test_list_pyproject_dependencies_empty(text: str) -> None:
    assert list_pyproject_dependencies(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "[project\n",
        "project = 1\n",
        "[project]\ndependencies = 'requests'\n",
        "[project]\ndependencies = [1]\n",
        "[project]\ndependencies = ['pkg>=']\n",
        "[project]\noptional-dependencies = ['a']\n",
        "[project.optional-dependencies]\ntest = 'pytest'\n",
        "[project.optional-dependencies]\n'bad group' = []\n",
        "[project.optional-dependencies]\nTest = []\ntest = []\n",
        "[project.optional-dependencies]\nTest = []\n'te.st' = []\nte-st = []\n",
    ],
)
def test_list_pyproject_dependencies_rejects_invalid(text: str) -> None:
    with pytest.raises(RequirementError):
        list_pyproject_dependencies(text)


def test_list_pyproject_dependencies_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        list_pyproject_dependencies(b"[project]")  # type: ignore[arg-type]
