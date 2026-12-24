"""Tests for the .env.example contract checker."""

from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

PORT=8080  # type: int
export DEBUG="false" # type: bool
SITE_URL='https://example.com/#top'  # type: url
SESSION=changeme # type: secret
NAME=demo app
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SITE_URL": "http://localhost:3000",
    "SESSION": "anything",
    "NAME": "",
}


def _render(report) -> str:
    return "\n".join([report.format(), json.dumps(report.to_dict()), repr(report)])


def test_parse_values_comments_and_types() -> None:
    entries = parse_env_example(EXAMPLE)
    assert list(entries) == ["PORT", "DEBUG", "SITE_URL", "SESSION", "NAME"]
    assert [entry.value for entry in entries.values()] == [
        "8080",
        "false",
        "https://example.com/#top",
        "changeme",
        "demo app",
    ]
    assert [entry.type for entry in entries.values()] == ["int", "bool", "url", "secret", None]
    assert entries["SESSION"].secret
    assert not entries["PORT"].secret
    assert entries["PORT"].line == 3


def test_parse_edge_cases() -> None:
    text = '\ufeffA="say \\"hi\\" # no"\nB=#literal\nC= # type: int\nD=x#y\n'
    entries = parse_env_example(text)
    assert [entry.value for entry in entries.values()] == ['say "hi" # no', "#literal", "", "x#y"]
    assert entries["C"].type == "int"


def test_duplicate_key_last_wins_and_stays_secret() -> None:
    entry = parse_env_example("A=1 # type: secret\nA=2 # type: int\n")["A"]
    assert (entry.value, entry.type, entry.secret) == ("2", "int", True)


@pytest.mark.parametrize(
    "line",
    [
        "no-equals hunter2",
        'A="hunter2',
        "A='x' hunter2",
        "A=1 # type: hunter2",
        "A=1 # type: int # type: bool",
    ],
)
def test_malformed_template_does_not_echo_line(line: str) -> None:
    with pytest.raises(EnvExampleError) as caught:
        parse_env_example("\n" + line)
    assert "line 2" in str(caught.value)
    assert "hunter2" not in str(caught.value)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.diagnostics == ()
    assert report.format() == "environment contract OK"


def test_missing_and_extra_are_ordered() -> None:
    candidate = {key: value for key, value in VALID.items() if key not in ("PORT", "DEBUG")}
    candidate.update({"ZED": "zed-value", "ALPHA": "alpha-value"})
    report = check_env_contract(EXAMPLE, candidate)
    assert [(item.kind, item.key) for item in report.diagnostics] == [
        (MISSING, "DEBUG"),
        (MISSING, "PORT"),
        (EXTRA, "ALPHA"),
        (EXTRA, "ZED"),
    ]
    assert not report.ok
    assert "zed-value" not in _render(report)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("PORT", "8.5"),
        ("PORT", ""),
        ("DEBUG", "maybe"),
        ("SITE_URL", "example.com"),
        ("SITE_URL", "http://:80"),
        ("SITE_URL", "http://host:abc"),
        ("SITE_URL", "http://[bad"),
        ("SITE_URL", "http://a b"),
    ],
)
def test_type_errors(key: str, value: str) -> None:
    report = check_env_contract(EXAMPLE, {**VALID, key: value})
    (item,) = report.diagnostics
    assert (item.kind, item.key, item.value) == (TYPE_MISMATCH, key, value)


def test_format_of_type_mismatch() -> None:
    report = check_env_contract("PORT=1 # type: int", {"PORT": "abc"})
    assert report.format() == "type_mismatch: value of 'PORT' is not a valid int: 'abc'"


def test_sensitive_name_is_masked() -> None:
    report = check_env_contract("API_TOKEN=1 # type: int", {"API_TOKEN": "hunter2"})
    assert report.diagnostics[0].value == MASK
    assert "hunter2" not in _render(report)


def test_secret_annotation_is_masked_after_redefinition() -> None:
    example = "PIN=1 # type: secret\nPIN=2 # type: int\n"
    report = check_env_contract(example, {"PIN": "hunter2"})
    assert report.diagnostics[0].value == MASK
    assert "hunter2" not in _render(report)


def test_secret_copied_into_another_key_is_masked() -> None:
    example = "SESSION=x # type: secret\nPORT=1 # type: int\n"
    report = check_env_contract(example, {"SESSION": "hunter2", "PORT": "a-hunter2-b"})
    assert report.diagnostics[0].value == MASK
    assert "hunter2" not in _render(report)


def test_entry_repr_hides_value() -> None:
    assert "hunter2" not in repr(parse_env_example("A=hunter2 # type: secret"))


def test_sensitive_names() -> None:
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("AWS_ACCESS_KEY_ID")
    assert not is_sensitive_name("PORT")


@pytest.mark.parametrize("candidate", [None, [("A", "1")], {1: "a"}, {"A": 1}])
def test_bad_candidate(candidate: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract("A=1", candidate)


def test_bad_text() -> None:
    with pytest.raises(TypeError):
        parse_env_example(b"A=1")
