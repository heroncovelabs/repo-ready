"""Tests for :mod:`repo_ready.env_contract_checker_m23_c00`."""

from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_m23_c00 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

PORT=8080 # type: int
DEBUG=false # type: bool
export BASE_URL="https://example.com/#top" # type: url
SIGNING=changeme # type: secret
NAME='my app'
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "BASE_URL": "http://localhost:8000",
    "SIGNING": "s3cr3t",
    "NAME": "anything",
}


def test_parses_comments_quotes_and_annotations() -> None:
    specs = parse_env_example(EXAMPLE)
    assert [(s.name, s.value, s.type, s.line) for s in specs.values()] == [
        ("PORT", "8080", "int", 3),
        ("DEBUG", "false", "bool", 4),
        ("BASE_URL", "https://example.com/#top", "url", 5),
        ("SIGNING", "changeme", "secret", 6),
        ("NAME", "my app", None, 7),
    ]


@pytest.mark.parametrize(
    ("line", "value", "var_type"),
    [
        ("A=", "", None),
        ("A= # type: int", "", "int"),
        ("A=# type: int", "", "int"),
        ("A=#fff", "#fff", None),
        ("A=a#b", "a#b", None),
        ("A=1 # the port # type: int", "1", "int"),
        ('A="x # type: int"', "x # type: int", None),
        ('A="say \\"hi\\""', 'say "hi"', None),
        ("A='a\\b'", "a\\b", None),
    ],
)
def test_value_forms(line: str, value: str, var_type: str | None) -> None:
    spec = parse_env_example(line)["A"]
    assert (spec.value, spec.type) == (value, var_type)


def test_bom_and_last_definition_wins() -> None:
    specs = parse_env_example("\ufeffA=1\nA=2\n")
    assert specs["A"].value == "2"


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='hunter2", 'A="x" hunter2', "A=1 # type: hunter2", "A=1 # type:"],
)
def test_parse_errors_name_line_without_content(line: str) -> None:
    with pytest.raises(EnvExampleError) as info:
        parse_env_example("# ok\n" + line)
    assert "line 2" in str(info.value)
    assert "hunter2" not in str(info.value)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.findings == ()
    assert report.render() == "ok"


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=1\nA=1\n", {"Z": "zz", "C": "cc"})
    assert report.missing == ("A", "B")
    assert report.extra == ("C", "Z")
    assert report.render() == (
        "missing: A is required but not set\n"
        "missing: B is required but not set\n"
        "extra: C is set but not documented in .env.example\n"
        "extra: Z is set but not documented in .env.example"
    )


@pytest.mark.parametrize(
    ("var_type", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://[bad"),
        ("url", "http://host:port"),
        ("url", "http://a b"),
    ],
)
def test_type_errors(var_type: str, value: str) -> None:
    report = check_env_contract(f"A= # type: {var_type}", {"A": value})
    assert report.mismatched == ("A",)
    assert report.findings[0].value == value
    assert report.render() == f"type_mismatch: A expects {var_type}, got {value!r}"


@pytest.mark.parametrize(("var_type", "value"), [("int", "-3"), ("bool", "off"), ("secret", "")])
def test_accepted_values(var_type: str, value: str) -> None:
    assert check_env_contract(f"A= # type: {var_type}", {"A": value}).ok


@pytest.mark.parametrize("name", ["API_KEY", "db_password", "GITHUB_TOKEN", "CLIENT_SECRET", "DB_PASS"])
def test_sensitive_names(name: str) -> None:
    assert is_sensitive_name(name)


def test_ordinary_names_are_not_sensitive() -> None:
    assert not is_sensitive_name("PORT")
    assert not is_sensitive_name("MONKEY")


def test_sensitive_named_mismatch_is_masked() -> None:
    report = check_env_contract("API_TOKEN=1 # type: int", {"API_TOKEN": "hunter2"})
    assert report.findings[0].value == MASK
    assert report.render() == f"type_mismatch: API_TOKEN expects int, got {MASK!r}"
    assert "hunter2" not in repr(report)


def test_secret_copied_into_another_variable_is_masked() -> None:
    example = "SIGNING= # type: secret\nPORT=1 # type: int"
    report = check_env_contract(example, {"SIGNING": "hunter2", "PORT": "x-hunter2"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in repr(report) + report.render()


def test_extra_values_and_example_secrets_never_appear() -> None:
    report = check_env_contract("A=1", {"A": "1", "OTHER": "hunter2"})
    assert "hunter2" not in repr(report) + report.render()
    assert "hunter2" not in repr(parse_env_example("SIGNING=hunter2 # type: secret"))


@pytest.mark.parametrize(
    ("text", "candidate"),
    [(None, {}), ("A=1", ["A"]), ("A=1", {1: "x"}), ("A=1", {"A": 1})],
)
def test_wrong_input_types(text: object, candidate: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract(text, candidate)  # type: ignore[arg-type]
