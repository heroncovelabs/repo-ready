"""Tests for the ``.env.example`` runtime contract checker."""

from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# service settings
PORT=8080  # type: int
DEBUG=false # type: bool
export SERVICE_URL="https://example.com/#top" # type: url
API_TOKEN=changeme # type: secret
NAME='my # app'
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SERVICE_URL": "http://localhost:80/x",
    "API_TOKEN": "s3cr3t-value",
    "NAME": "",
}


def test_parse_comments_quotes_and_annotations() -> None:
    entries = parse_env_example("\ufeff" + EXAMPLE)
    assert list(entries) == ["PORT", "DEBUG", "SERVICE_URL", "API_TOKEN", "NAME"]
    assert [e.type for e in entries.values()] == ["int", "bool", "url", "secret", None]
    assert entries["SERVICE_URL"].value == "https://example.com/#top"
    assert entries["NAME"].value == "my # app"
    assert entries["API_TOKEN"].secret
    assert "changeme" not in repr(entries)


def test_parse_value_edge_cases() -> None:
    entries = parse_env_example(
        'A= # type: int\nB=x#y\nC="a\\"b\\n"\nD=1 # type: float\n'
    )
    assert (entries["A"].value, entries["A"].type) == ("", "int")
    assert entries["B"].value == "x#y"
    assert entries["C"].value == 'a"b\n'
    assert entries["D"].type is None


def test_repeated_key_stays_secret() -> None:
    entry = parse_env_example("A=1 # type: secret\nA=2 # type: int\n")["A"]
    assert (entry.value, entry.type, entry.secret) == ("2", "int", True)


@pytest.mark.parametrize("line", ['A="hunter2', "A='hunter2' tail", "hunter2"])
def test_parse_errors_do_not_quote_the_line(line: str) -> None:
    with pytest.raises(EnvExampleError, match="line 1") as info:
        parse_env_example(line)
    assert "hunter2" not in str(info.value)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.findings == ()
    assert report.format() == "ok: environment matches the contract"
    assert report.to_dict() == {"ok": True, "findings": []}


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "zval", "C": "cval"})
    assert [(f.kind, f.name) for f in report.findings] == [
        (MISSING_KEY, "A"),
        (MISSING_KEY, "B"),
        (EXTRA_KEY, "C"),
        (EXTRA_KEY, "Z"),
    ]
    assert "zval" not in report.format()
    assert report.format().splitlines()[0] == "missing_key: required key 'A' is missing"


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:abc"),
        ("url", "http://ho st"),
        ("url", "http://[bad"),
    ],
)
def test_type_errors(kind: str, value: str) -> None:
    report = check_env_contract(f"VALUE= # type: {kind}\n", {"VALUE": value})
    (finding,) = report.findings
    assert (finding.kind, finding.expected, finding.value) == (TYPE_MISMATCH, kind, value)
    assert finding.message == f"key 'VALUE' expects type {kind}, got {value!r}"


@pytest.mark.parametrize(
    ("example", "name", "value"),
    [
        ("PIN= # type: int # type: secret\n", "PIN", "raw-pin"),
        ("DB_PASSWORD= # type: int\n", "DB_PASSWORD", "raw-password"),
        ("LINK= # type: int\n", "LINK", "postgres://user:raw-pw@db/x"),
        ("LINK= # type: int\n", "LINK", "https://h/x?token=raw-token"),
    ],
)
def test_sensitive_values_are_masked(example: str, name: str, value: str) -> None:
    report = check_env_contract(example, {name: value})
    assert report.findings[0].value == MASK
    output = report.format() + json.dumps(report.to_dict()) + repr(report)
    assert value not in output


def test_secret_embedded_in_another_value_is_masked() -> None:
    report = check_env_contract(
        "API_TOKEN= # type: secret\nPORT= # type: int\n",
        {"API_TOKEN": "abc123xyz", "PORT": "port-abc123xyz"},
    )
    assert report.findings[0].value == MASK
    assert "abc123xyz" not in report.format() + repr(report)


def test_sensitive_names() -> None:
    assert is_sensitive_name("github_token")
    assert is_sensitive_name("AWS_SECRET_ACCESS_KEY")
    assert not is_sensitive_name("PORT")


@pytest.mark.parametrize("candidate", [["A"], {1: "x"}, {"A": 1}, {"A": None}])
def test_invalid_candidate_types(candidate: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract("A=\n", candidate)  # type: ignore[arg-type]


def test_invalid_example_type() -> None:
    with pytest.raises(TypeError):
        parse_env_example(b"A=1")  # type: ignore[arg-type]
