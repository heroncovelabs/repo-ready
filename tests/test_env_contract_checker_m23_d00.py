"""Tests for the .env.example contract checker."""

from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_m23_d00 import (
    MASK,
    EnvExampleError,
    checkEnvContract,
    isSensitiveName,
    parseEnvExample,
)

EXAMPLE = """\
# Service settings

PORT=8080  # type: int
export DEBUG=false # type: bool
SERVICE_URL="https://example.com/#top" # type: url
SIGNING='change # me' # type: secret
NAME=demo
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "TRUE",
    "SERVICE_URL": "http://localhost:8000",
    "SIGNING": "s3cr3t-value",
    "NAME": "",
}


def everything(report) -> str:
    return "\n".join([repr(report), report.format(), json.dumps(report.to_dict())])


def test_parse_comments_quotes_and_annotations() -> None:
    parsed = parseEnvExample(EXAMPLE)
    assert list(parsed) == ["PORT", "DEBUG", "SERVICE_URL", "SIGNING", "NAME"]
    assert [item.type for item in parsed.values()] == ["int", "bool", "url", "secret", None]
    assert [item.value for item in parsed.values()] == [
        "8080",
        "false",
        "https://example.com/#top",
        "change # me",
        "demo",
    ]
    assert parsed["PORT"].line == 3


def test_parse_edge_cases() -> None:
    parsed = parseEnvExample('\ufeffA= # type: int\nB=#fff\nC="say \\"hi\\""\nD=1\nD=2 # type: secret\n')
    assert (parsed["A"].value, parsed["A"].type) == ("", "int")
    assert parsed["B"].value == "#fff"
    assert parsed["C"].value == 'say "hi"'
    assert (parsed["D"].value, parsed["D"].type, parsed["D"].line) == ("1", None, 4)
    assert parsed["D"].sensitive


def test_later_secret_keeps_first_type_and_masks() -> None:
    example = "D=1 # type: int\nD=hunter3 # type: secret\nCOUNT= # type: int\n"
    report = checkEnvContract(example, {"D": "hunter2", "COUNT": "x-hunter3"})
    assert [(item.variable, item.expected, item.value) for item in report.findings] == [
        ("COUNT", "int", MASK),
        ("D", "int", MASK),
    ]
    assert "hunter" not in everything(report)
    assert "hunter" not in repr(parseEnvExample(example))


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='x' hunter2", "A=1 # type: hunter2", "A=1 # type:"],
)
def test_parse_errors_do_not_echo_input(line: str) -> None:
    with pytest.raises(EnvExampleError) as caught:
        parseEnvExample("# ok\n" + line)
    assert caught.value.line == 2
    assert "hunter2" not in str(caught.value)


def test_valid_config() -> None:
    report = checkEnvContract(EXAMPLE, VALID)
    assert report.ok
    assert report.format() == "ok"
    assert report.to_dict() == {"ok": True, "findings": []}


def test_missing_and_extra_keys_are_ordered() -> None:
    report = checkEnvContract("B=\nA=\n", {"Z": "1", "Y": "2"})
    assert [(item.kind, item.variable) for item in report.findings] == [
        ("missing_key", "A"),
        ("missing_key", "B"),
        ("extra_key", "Y"),
        ("extra_key", "Z"),
    ]
    assert report.format().splitlines()[0] == "missing_key: required variable A is missing"


@pytest.mark.parametrize(
    ("var_type", "value"),
    [
        ("int", "1.5"),
        ("int", ""),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:abc"),
        ("url", "http://[bad"),
    ],
)
def test_type_errors(var_type: str, value: str) -> None:
    report = checkEnvContract(f"V= # type: {var_type}", {"V": value})
    (finding,) = report.findings
    assert (finding.kind, finding.expected, finding.value) == ("type_mismatch", var_type, value)
    assert finding.message == f"variable V is not a valid {var_type}: {value!r}"


@pytest.mark.parametrize("name", ["API_KEY", "db_password", "AUTH_TOKEN", "CLIENT_SECRET"])
def test_sensitive_names_are_masked(name: str) -> None:
    assert isSensitiveName(name)
    report = checkEnvContract(f"{name}=0 # type: int", {name: "hunter2"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in everything(report)


def test_secret_values_are_masked_when_copied_elsewhere() -> None:
    example = "OPAQUE= # type: secret\nCOUNT=1 # type: int\n"
    report = checkEnvContract(example, {"OPAQUE": "hunter2", "COUNT": "x-hunter2"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in everything(report)


def test_url_credentials_and_extra_values_are_not_shown() -> None:
    report = checkEnvContract("LINK= # type: url", {"LINK": "user:hunter2@host", "OTHER": "hunter3"})
    output = everything(report)
    assert "hunter2" not in output
    assert "hunter3" not in output


def test_declaration_repr_hides_value() -> None:
    assert "hunter2" not in repr(parseEnvExample("A=hunter2 # type: secret"))


@pytest.mark.parametrize(
    ("text", "candidate"),
    [(None, {}), ("A=", ["A"]), ("A=", {1: "x"}), ("A=", {"A": 1})],
)
def test_invalid_argument_types(text, candidate) -> None:
    with pytest.raises(TypeError):
        checkEnvContract(text, candidate)
