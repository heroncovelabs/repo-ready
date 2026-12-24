from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvExampleError,
    check_env_contract,
    parse_env_example,
)

EXAMPLE = """\
# service settings

PORT=8080 # type: int
export DEBUG=false  # type: bool
BASE_URL="https://example.com/#top" # type: url
SESSION=changeme # type: secret
NAME='my # app'
"""

VALID = {
    "PORT": "80",
    "DEBUG": "TRUE",
    "BASE_URL": "http://localhost:3000",
    "SESSION": "s3ss",
    "NAME": "x",
}


def test_parses_comments_quotes_and_annotations() -> None:
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == ["PORT", "DEBUG", "BASE_URL", "SESSION", "NAME"]
    assert [spec.type for spec in specs.values()] == ["int", "bool", "url", "secret", None]
    assert specs["BASE_URL"].default == "https://example.com/#top"
    assert specs["NAME"].default == "my # app"
    assert specs["SESSION"].sensitive
    assert "changeme" not in repr(specs)


def test_parses_escapes_hashes_empty_values_bom_and_crlf() -> None:
    specs = parse_env_example('\ufeffA="say \\"hi\\""\r\nB=a#b\r\nC= # type: int\r\n')
    assert [spec.default for spec in specs.values()] == ['say "hi"', "a#b", ""]
    assert specs["C"].type == "int"


def test_duplicate_key_stays_secret() -> None:
    specs = parse_env_example("A=1 # type: secret\nA=2 # type: int")
    assert (specs["A"].type, specs["A"].default, specs["A"].sensitive) == ("int", "2", True)


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='x' hunter2", "A=1 # type: hunter2", "1A=hunter2"],
)
def test_parse_errors_name_line_without_content(line: str) -> None:
    with pytest.raises(EnvExampleError, match="line 2") as info:
        parse_env_example("OK=1\n" + line)
    assert "hunter2" not in str(info.value)


def test_valid_config() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.format() == "environment contract satisfied"


def test_missing_and_extra_keys_are_ordered() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "1", "Y": "2"})
    assert [(d.kind, d.key) for d in report.diagnostics] == [
        (MISSING_KEY, "A"),
        (MISSING_KEY, "B"),
        (EXTRA_KEY, "Y"),
        (EXTRA_KEY, "Z"),
    ]
    assert report.format().splitlines()[0] == "missing_key: missing required key 'A'"


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", "1.5"),
        ("int", ""),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://host:99999"),
        ("url", "http://[bad"),
        ("url", "http://a b"),
    ],
)
def test_type_errors(kind: str, value: str) -> None:
    report = check_env_contract(f"V= # type: {kind}", {"V": value})
    (item,) = report.diagnostics
    assert (item.kind, item.expected, item.value) == (TYPE_MISMATCH, kind, value)
    assert item.message == f"type mismatch for 'V': expected {kind}, got {value!r}"


@pytest.mark.parametrize(
    ("example", "candidate"),
    [
        ("API_TOKEN=0 # type: int", {"API_TOKEN": "hunter2"}),
        ("V=0 # type: secret\nV=0 # type: int", {"V": "hunter2"}),
        ("", {"db_password": "hunter2"}),
        ("N= # type: int\nS= # type: secret", {"N": "x-hunter2", "S": "hunter2"}),
        ("S=hunter2 # type: secret\nN= # type: int", {"N": "hunter2", "S": "ok"}),
        ("N= # type: int", {"N": "postgres://u:hunter2@db/x"}),
        ("", {"DB_PASS": "hunter2"}),
        ("", {"SMTP_PASS": "hunter2"}),
        ("DB_PASS= # type: int", {"DB_PASS": "hunter2"}),
        ("DATABASE_URL= # type: url", {"DATABASE_URL": "postgres://u:hunter2#x@db/x"}),
        ("DATABASE_URL= # type: url", {"DATABASE_URL": "postgres://u:x?hunter2@db/x"}),
        ("DATABASE_URL= # type: int", {"DATABASE_URL": "postgres://u:x/hunter2@db/x"}),
    ],
)
def test_secrets_are_masked(example: str, candidate: dict[str, str]) -> None:
    report = check_env_contract(example, candidate)
    assert MASK in report.format()
    assert "hunter2" not in report.format()
    assert "hunter2" not in repr(report)


@pytest.mark.parametrize(
    ("example", "candidate"),
    [(None, {}), ("", []), ("", {1: "a"}), ("", {"A": 1})],
)
def test_invalid_input_types(example: object, candidate: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract(example, candidate)  # type: ignore[arg-type]
