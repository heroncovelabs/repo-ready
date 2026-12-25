"""Tests for the masked ``.env.example`` contract checker."""

from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_d24e1_299 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleParseError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

PORT=8080  # type: int
export DEBUG=false # type: bool
HOMEPAGE="https://example.com/#top" # type: url
SIGNING='abc # not a comment'  # type: secret
NAME=my app # display name
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "HOMEPAGE": "http://localhost:3000",
    "SIGNING": "anything",
    "NAME": "",
}


def _everything(report) -> str:
    return "\n".join([report.format(), repr(report), json.dumps(report.to_dict())])


def test_parses_comments_quotes_and_annotations() -> None:
    specs = parse_env_example(EXAMPLE)
    assert [(s.name, s.type, s.value, s.line) for s in specs.values()] == [
        ("PORT", "int", "8080", 3),
        ("DEBUG", "bool", "false", 4),
        ("HOMEPAGE", "url", "https://example.com/#top", 5),
        ("SIGNING", "secret", "abc # not a comment", 6),
        ("NAME", None, "my app", 7),
    ]


def test_parse_edge_cases() -> None:
    specs = parse_env_example(
        '\ufeffA= # type: int\nB=x#y\nC="say \\"hi\\""\nD=1 # type: float\nE=1 # TYPE:INT\n'
    )
    assert specs["A"].value == ""
    assert specs["A"].type == "int"
    assert specs["B"].value == "x#y"
    assert specs["C"].value == 'say "hi"'
    assert specs["D"].type is None
    assert specs["E"].type == "int"


def test_duplicate_keeps_first_value_and_any_secret_annotation() -> None:
    spec = parse_env_example("A=first\nA=second # type: secret\n")["A"]
    assert (spec.value, spec.type, spec.line) == ("first", "secret", 1)
    assert "first" not in repr(spec)
    assert "second" not in repr(spec)


@pytest.mark.parametrize("line", ["just-hunter2", 'A="hunter2', "A='hunter2' tail"])
def test_parse_errors_do_not_quote_input(line: str) -> None:
    with pytest.raises(EnvExampleParseError) as excinfo:
        parse_env_example(f"OK=1\n{line}\n")
    assert excinfo.value.line == 2
    assert "hunter2" not in str(excinfo.value)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.findings == ()
    assert report.format() == "ok: environment matches the contract"
    assert report.to_dict() == {"ok": True, "findings": []}


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "1", "Y": "2"})
    assert [(f.kind, f.variable, f.value) for f in report.findings] == [
        (MISSING_KEY, "A", None),
        (MISSING_KEY, "B", None),
        (EXTRA_KEY, "Y", None),
        (EXTRA_KEY, "Z", None),
    ]
    assert not report.ok


@pytest.mark.parametrize(
    ("var_type", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:port"),
        ("url", "http://[bad"),
        ("url", "http://a b"),
    ],
)
def test_type_mismatch(var_type: str, value: str) -> None:
    report = check_env_contract(f"A= # type: {var_type}\n", {"A": value})
    (finding,) = report.findings
    assert (finding.kind, finding.variable, finding.value) == (TYPE_MISMATCH, "A", value)
    assert report.format() == f"type_mismatch: variable 'A' is not a valid {var_type}: got {value!r}"


def test_sensitive_named_value_is_masked() -> None:
    report = check_env_contract("API_TOKEN=1 # type: int\n", {"API_TOKEN": "tok-hunter2"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in _everything(report)


@pytest.mark.parametrize("secret_line", ["X=hunter2 # type: secret", "DB_PASSWORD=hunter2"])
def test_example_secret_copied_elsewhere_is_masked(secret_line: str) -> None:
    name = secret_line.split("=")[0]
    report = check_env_contract(
        f"{secret_line}\nPORT=1 # type: int\n", {name: "other", "PORT": "hunter2"}
    )
    assert report.findings[0].value == MASK
    assert "hunter2" not in _everything(report)


def test_candidate_secrets_are_masked_including_extra_keys() -> None:
    report = check_env_contract(
        "S= # type: secret\nU= # type: url\nN= # type: int\n",
        {"S": "s3cr3t", "U": "bad-s3cr3t", "N": "pre-t0k3n", "EXTRA_TOKEN": "t0k3n"},
    )
    assert [f.value for f in report.findings] == [None, MASK, MASK]
    output = _everything(report)
    assert "s3cr3t" not in output
    assert "t0k3n" not in output


def test_url_credentials_are_masked() -> None:
    report = check_env_contract("U= # type: url\n", {"U": "user:hunter2@host"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in _everything(report)


@pytest.mark.parametrize(
    "name", ["API_KEY", "apikey", "DB_PASS", "SECRET_X", "AUTH_HEADER", "SENTRY_DSN"]
)
def test_sensitive_names(name: str) -> None:
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "AUTHOR", "MONKEY", "COMPASS"])
def test_ordinary_names(name: str) -> None:
    assert not is_sensitive_name(name)


@pytest.mark.parametrize(
    ("text", "environment"),
    [(None, {}), ("", []), ("", {1: "x"}), ("", {"A": 12345})],
)
def test_wrong_input_types(text: object, environment: object) -> None:
    with pytest.raises(TypeError) as excinfo:
        check_env_contract(text, environment)  # type: ignore[arg-type]
    assert "12345" not in str(excinfo.value)
