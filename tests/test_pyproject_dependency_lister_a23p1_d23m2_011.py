import tomllib

import pytest

from repo_ready.pyproject_dependency_lister_a23p1_d23m2_011 import (
    DependencyParseError,
    Requirement,
    list_dependencies,
    normalize_name,
    parse_requirement,
)


# --- normalize_name ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("requests", "requests"),
        ("Django", "django"),
        ("zope.interface", "zope-interface"),
        ("typing_extensions", "typing-extensions"),
        ("Foo__Bar--baz..Qux", "foo-bar-baz-qux"),
        ("  padded  ", "padded"),
        ("a", "a"),
        ("x1", "x1"),
    ],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "-leading", "trailing_", "has space", "bad!name"])
def test_normalize_name_rejects_invalid(raw):
    with pytest.raises(DependencyParseError):
        normalize_name(raw)


def test_normalize_name_rejects_non_string():
    with pytest.raises(TypeError):
        normalize_name(None)


# --- parse_requirement: happy paths -----------------------------------------


def test_bare_name():
    assert parse_requirement("Requests") == Requirement(name="requests")


def test_full_requirement():
    req = parse_requirement("Requests[Security,socks] >= 2.8.1, < 3 ; python_version < '3.12'")
    assert req == Requirement(
        name="requests",
        extras=("security", "socks"),
        specifiers=(">=2.8.1", "<3"),
        marker='python_version < "3.12"',
    )


def test_specifier_without_whitespace():
    assert parse_requirement("foo>=1.0,!=1.3.*").specifiers == (">=1.0", "!=1.3.*")


def test_parenthesised_specifiers():
    assert parse_requirement("foo (>= 1.0 , < 2)").specifiers == (">=1.0", "<2")


@pytest.mark.parametrize("op", ["~=", "===", "==", "!=", "<=", ">=", "<", ">"])
def test_all_operators(op):
    assert parse_requirement(f"pkg {op} 1.2").specifiers == (f"{op}1.2",)


def test_specifier_order_is_preserved():
    assert parse_requirement("pkg<3,>=1").specifiers == ("<3", ">=1")


def test_complex_versions():
    req = parse_requirement("pkg==1!2.0.post1+local.7,>=2.0rc1")
    assert req.specifiers == ("==1!2.0.post1+local.7", ">=2.0rc1")


def test_extras_are_normalized_deduplicated_and_sorted():
    req = parse_requirement("pkg[Zeta, alpha, ALPHA, beta_gamma]")
    assert req.extras == ("alpha", "beta-gamma", "zeta")


def test_empty_extras_brackets():
    assert parse_requirement("pkg[]").extras == ()
    assert parse_requirement("pkg[ ]").extras == ()


def test_extras_with_specifier_and_no_spaces():
    req = parse_requirement("pkg[a]>=1")
    assert req.extras == ("a",)
    assert req.specifiers == (">=1",)


def test_marker_only():
    req = parse_requirement("pywin32;sys_platform=='win32'")
    assert req.specifiers == ()
    assert req.marker == 'sys_platform == "win32"'


def test_marker_with_boolean_and_parentheses():
    req = parse_requirement(
        "pkg ; ( python_version>='3.8'  and os_name ==  \"posix\" ) or extra == 'test'"
    )
    assert req.marker == '(python_version >= "3.8" and os_name == "posix") or extra == "test"'


def test_marker_in_and_not_in():
    req = parse_requirement("pkg; 'linux' in sys_platform and platform_machine not   in 'arm64 aarch64'")
    assert req.marker == '"linux" in sys_platform and platform_machine not in "arm64 aarch64"'


def test_marker_string_containing_double_quote_keeps_single_quotes():
    assert parse_requirement("""pkg; platform_version == 'a"b'""").marker == """platform_version == 'a"b'"""


def test_url_requirement():
    req = parse_requirement("Pip @ https://example.com/pip-1.0.whl")
    assert req == Requirement(name="pip", url="https://example.com/pip-1.0.whl")


def test_url_requirement_with_extras_and_marker():
    req = parse_requirement("pkg[cli] @ file:///tmp/pkg.tar.gz ; python_version >= '3.11'")
    assert req.extras == ("cli",)
    assert req.url == "file:///tmp/pkg.tar.gz"
    assert req.specifiers == ()
    assert req.marker == 'python_version >= "3.11"'


def test_surrounding_whitespace_is_ignored():
    assert parse_requirement("   foo >= 1   ") == parse_requirement("foo>=1")


def test_parsing_is_deterministic():
    text = "A.B[y,x] >= 1, < 2 ; os_name == 'nt'"
    assert parse_requirement(text) == parse_requirement(text)
    assert parse_requirement(text).to_dict() == {
        "name": "a-b",
        "extras": ["x", "y"],
        "specifiers": [">=1", "<2"],
        "url": None,
        "marker": 'os_name == "nt"',
    }


# --- parse_requirement: error paths -----------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        ">=1.0",
        "-pkg",
        "pkg[extra",
        "pkg[a,,b]",
        "pkg[bad!]",
        "pkg >= ",
        "pkg 1.0",
        "pkg >= 1.0,",
        "pkg => 1.0",
        "pkg (>= 1.0",
        "pkg >= 1.*",
        "pkg == 1.*.2",
        "pkg bar",
        "pkg @",
        "pkg @ ; os_name == 'nt'",
        "pkg @ https://x.example/a.whl extra",
        "pkg ;",
        "pkg ; ",
        "pkg ; os_name",
        "pkg ; os_name ==",
        "pkg ; os_name == 'nt' and",
        "pkg ; (os_name == 'nt'",
        "pkg ; os_name == 'nt')",
        "pkg ; unknown_var == 'x'",
        "pkg ; os_name == 'unterminated",
        "pkg ; os_name == == 'nt'",
        "pkg ; os_name 'nt'",
        "pkg ; os_name == 'nt' os_name == 'posix'",
        "pkg ; and == 'x'",
        "pkg ; os_name == 'nt' $",
    ],
)
def test_invalid_requirements_raise(text):
    with pytest.raises(DependencyParseError):
        parse_requirement(text)


@pytest.mark.parametrize("value", [None, 42, b"pkg", ["pkg"]])
def test_non_string_requirement_raises_type_error(value):
    with pytest.raises(TypeError):
        parse_requirement(value)


def test_parse_error_is_value_error():
    assert issubclass(DependencyParseError, ValueError)


# --- list_dependencies ------------------------------------------------------


PYPROJECT = """
[project]
name = "demo"
dependencies = [
    "requests>=2",
    "Attrs",
    "attrs<20 ; python_version < '3.8'",
]

[project.optional-dependencies]
Test_Suite = ["pytest>=7", "coverage[toml]"]
docs = ["sphinx"]
"""


def test_list_dependencies_from_pyproject():
    result = list_dependencies(tomllib.loads(PYPROJECT))
    assert [(item["group"], item["name"], item["specifiers"]) for item in result] == [
        (None, "attrs", []),
        (None, "attrs", ["<20"]),
        (None, "requests", [">=2"]),
        ("docs", "sphinx", []),
        ("test-suite", "coverage", []),
        ("test-suite", "pytest", [">=7"]),
    ]
    assert result[1]["marker"] == 'python_version < "3.8"'
    assert result[4]["extras"] == ["toml"]


def test_list_dependencies_is_independent_of_input_order():
    data = tomllib.loads(PYPROJECT)
    shuffled = {
        "project": {
            "optional-dependencies": {
                "docs": ["sphinx"],
                "Test_Suite": ["coverage[toml]", "pytest>=7"],
            },
            "dependencies": list(reversed(data["project"]["dependencies"])),
        }
    }
    assert list_dependencies(shuffled) == list_dependencies(data)


def test_list_dependencies_breaks_ties_on_extras_and_url():
    entries = ["pkg[b]", "pkg @ https://example.com/pkg.whl", "pkg[a]"]
    forward = list_dependencies({"project": {"dependencies": entries}})
    backward = list_dependencies({"project": {"dependencies": entries[::-1]}})
    assert forward == backward
    assert [(item["extras"], item["url"]) for item in forward] == [
        ([], "https://example.com/pkg.whl"),
        (["a"], None),
        (["b"], None),
    ]


@pytest.mark.parametrize("data", [{}, {"project": {}}, {"project": {"name": "x"}}])
def test_list_dependencies_empty(data):
    assert list_dependencies(data) == []


@pytest.mark.parametrize(
    "data",
    [
        {"project": "not a table"},
        {"project": {"dependencies": "requests"}},
        {"project": {"dependencies": [1]}},
        {"project": {"dependencies": ["requests >="]}},
        {"project": {"optional-dependencies": ["x"]}},
        {"project": {"optional-dependencies": {"docs": "sphinx"}}},
        {"project": {"optional-dependencies": {"bad group!": ["x"]}}},
        {"project": {"optional-dependencies": {"docs": [None]}}},
    ],
)
def test_list_dependencies_invalid_tables(data):
    with pytest.raises(DependencyParseError):
        list_dependencies(data)


def test_list_dependencies_rejects_non_mapping():
    with pytest.raises(TypeError):
        list_dependencies(["project"])
