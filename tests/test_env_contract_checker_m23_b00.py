from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    MASK,
    EnvSpec,
    TypeMismatch,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# service settings

PORT=8080  # type: int
export DEBUG=false # type: bool
SERVICE_URL="https://example.com/#top"  # type: url
SIGNING=changeme # type: secret
NAME='my app'
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SERVICE_URL": "http://localhost:3000",
    "SIGNING": "s3cr3t-value",
    "NAME": "",
}


def test_parse_comments_quotes_and_annotations() -> None:
    assert parse_env_example(EXAMPLE) == (
        EnvSpec("DEBUG", "bool", "false"),
        EnvSpec("NAME", None, "my app"),
        EnvSpec("PORT", "int", "8080"),
        EnvSpec("SERVICE_URL", "url", "https://example.com/#top"),
        EnvSpec("SIGNING", "secret", MASK),
    )


@pytest.mark.parametrize(
    ("line", "value"),
    [
        ("A=x#y", "x#y"),
        ("A= # type: int", ""),
        ("A=", ""),
        ('A="say \\"hi\\" # no"', 'say "hi" # no'),
        ("A='a\\b'", "a\\b"),
    ],
)
def test_parse_value_forms(line: str, value: str) -> None:
    assert parse_env_example(line)[0].value == value


@pytest.mark.parametrize(
    "line",
    [
        "no-equals-hunter2",
        'A="hunter2',
        'A="x" hunter2',
        "A=1 # type: hunter2",
        "A=1 # type: int # type: bool",
    ],
)
def test_parse_errors_do_not_echo_input(line: str) -> None:
    with pytest.raises(ValueError, match="line 1") as info:
        parse_env_example(line)
    assert "hunter2" not in str(info.value)


def test_repeated_key_stays_secret() -> None:
    specs = parse_env_example("A=one # type: secret\nA=two")
    assert specs == (EnvSpec("A", "secret", MASK),)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.format() == "environment contract satisfied"


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "zz", "Y": "yy"})
    assert report.missing == ("A", "B")
    assert report.extra == ("Y", "Z")
    assert not report.ok
    assert report.format() == (
        "missing required key: A\nmissing required key: B\n"
        "extra undocumented key: Y\nextra undocumented key: Z"
    )


def test_type_errors() -> None:
    candidate = {**VALID, "PORT": "80.5", "DEBUG": "maybe", "SERVICE_URL": "localhost"}
    report = check_env_contract(EXAMPLE, candidate)
    assert report.mismatches == (
        TypeMismatch("DEBUG", "bool", "maybe"),
        TypeMismatch("PORT", "int", "80.5"),
        TypeMismatch("SERVICE_URL", "url", "localhost"),
    )
    assert "type mismatch: PORT expected int, got '80.5'" in report.format()


@pytest.mark.parametrize("value", ["", "http://", "http://h:bad", "http://[::1", "http://a b"])
def test_invalid_urls(value: str) -> None:
    report = check_env_contract("U= # type: url", {"U": value})
    assert [item.name for item in report.mismatches] == ["U"]


def test_file_url_is_valid() -> None:
    assert check_env_contract("U= # type: url", {"U": "file:///tmp/x"}).ok


@pytest.mark.parametrize("name", ["API_KEY", "db_password", "AUTH_TOKEN", "CLIENT_SECRET"])
def test_sensitive_names(name: str) -> None:
    assert is_sensitive_name(name)


def test_ordinary_names_are_not_sensitive() -> None:
    assert not any(map(is_sensitive_name, ["PORT", "DEBUG", "MONKEY", "SERVICE_URL"]))


def test_secrets_never_appear_in_output() -> None:
    example = "API_TOKEN=example-raw # type: int\nCOPY=example-raw\nPORT= # type: int\n"
    candidate = {"API_TOKEN": "live-raw", "COPY": "x", "PORT": "port-live-raw"}
    specs = parse_env_example(example)
    report = check_env_contract(example, candidate)
    assert report.mismatches == (
        TypeMismatch("API_TOKEN", "int", MASK),
        TypeMismatch("PORT", "int", MASK),
    )
    output = repr(specs) + repr(report) + report.format() + json.dumps(report.to_dict())
    assert "example-raw" not in output
    assert "live-raw" not in output


def test_url_credentials_are_masked() -> None:
    report = check_env_contract("U= # type: url", {"U": "//user:hunter2@host"})
    assert report.mismatches == (TypeMismatch("U", "url", MASK),)


@pytest.mark.parametrize(
    ("example", "candidate"),
    [(None, {}), ("A=", []), ("A=", {1: "x"}), ("A=", {"A": 1})],
)
def test_wrong_input_types(example: object, candidate: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract(example, candidate)  # type: ignore[arg-type]
