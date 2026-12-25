from __future__ import annotations

import json

import pytest

from repo_ready.env_contract_checker_d25o1_137 import (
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
# Application settings

PORT=8080  # type: int
export DEBUG="false" # type: bool
SITE_URL='https://example.com/#top'  # type: url
SESSION=changeme # type: secret
NAME="my app"
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SITE_URL": "http://localhost:3000",
    "SESSION": "",
    "NAME": "",
}


def _output(report) -> str:
    return "\n".join([report.render(), repr(report), json.dumps(report.to_dict())])


def test_parse_comments_quotes_and_annotations() -> None:
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == ["PORT", "DEBUG", "SITE_URL", "SESSION", "NAME"]
    assert [spec.type for spec in specs.values()] == ["int", "bool", "url", "secret", None]
    assert specs["PORT"].value == "8080"
    assert specs["PORT"].line == 3
    assert specs["DEBUG"].value == "false"
    assert specs["SITE_URL"].value == "https://example.com/#top"
    assert specs["NAME"].value == "my app"


def test_parse_edge_values() -> None:
    text = '\ufeffA=#abc\nB= # type: int\nC="say \\"hi\\" # no"\nD=a#b\n'
    specs = parse_env_example(text)
    assert [spec.value for spec in specs.values()] == ["#abc", "", 'say "hi" # no', "a#b"]
    assert specs["B"].type == "int"


def test_duplicate_keeps_first_value_and_secret_annotation_wins() -> None:
    specs = parse_env_example("A=1 # type: int\nA=2 # type: secret\n")
    assert (specs["A"].value, specs["A"].type, specs["A"].line) == ("1", "secret", 1)


@pytest.mark.parametrize(
    "line",
    ["just-words hunter2", 'A="hunter2', "A='hunter2' tail", "A=hunter2 # type: float"],
)
def test_parse_errors_report_line_without_content(line: str) -> None:
    with pytest.raises(EnvExampleParseError) as info:
        parse_env_example(f"# header\n{line}\n")
    assert info.value.line == 2
    assert "hunter2" not in str(info.value)


def test_valid_configuration() -> None:
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.render() == "ok"
    assert report.to_dict() == {"ok": True, "diagnostics": []}


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "z", "Y": "y"})
    assert [(item.kind, item.variable) for item in report.diagnostics] == [
        (MISSING_KEY, "A"),
        (MISSING_KEY, "B"),
        (EXTRA_KEY, "Y"),
        (EXTRA_KEY, "Z"),
    ]
    assert report.render().splitlines()[0] == "missing_key: A is required but not set"
    assert report.diagnostics[2].message == "Y is set to 'y' but not documented"


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        ("int", "1.5"),
        ("int", ""),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://[bad"),
    ],
)
def test_type_mismatches(annotation: str, value: str) -> None:
    report = check_env_contract(f"ITEM= # type: {annotation}\n", {"ITEM": value})
    assert report.render() == f"type_mismatch: ITEM expects {annotation}, got {value!r}"
    assert report.diagnostics[0].kind == TYPE_MISMATCH


@pytest.mark.parametrize(
    "name", ["API_KEY", "apiKey", "DB_PASSWORD", "GITHUB_TOKEN", "CLIENT_SECRET", "SENTRY_DSN"]
)
def test_sensitive_names_are_masked(name: str) -> None:
    assert is_sensitive_name(name)
    report = check_env_contract(f"{name}=1 # type: int\n", {name: "hunter2"})
    assert report.render() == f"type_mismatch: {name} expects int, got {MASK}"
    assert "hunter2" not in _output(report)


def test_ordinary_names_are_not_sensitive() -> None:
    assert not any(is_sensitive_name(name) for name in ["PORT", "MONKEY", "AUTHOR"])


def test_secret_extra_and_copied_values_are_masked() -> None:
    report = check_env_contract(
        "SESSION= # type: secret\nPORT= # type: int\n",
        {"SESSION": "hunter2", "PORT": "x-hunter2", "OTHER_TOKEN": "s3cr3t"},
    )
    output = _output(report)
    assert "hunter2" not in output
    assert "s3cr3t" not in output
    assert output.count(MASK) >= 2


def test_url_credentials_are_masked() -> None:
    report = check_env_contract(
        "SITE= # type: url\n",
        {"SITE": "user:hunter2@host", "DATABASE_URL": "postgres://u:s3cr3t@db/app"},
    )
    assert "hunter2" not in _output(report)
    assert "s3cr3t" not in _output(report)


def test_spec_repr_masks_secrets() -> None:
    specs = parse_env_example("SESSION=hunter2 # type: secret\nAPI_KEY=s3cr3t\n")
    assert "hunter2" not in repr(specs)
    assert "s3cr3t" not in repr(specs)


@pytest.mark.parametrize("candidate", [None, [("A", "1")], {1: "a"}, {"A": 12345}])
def test_invalid_candidate(candidate: object) -> None:
    with pytest.raises(TypeError) as info:
        check_env_contract("A=\n", candidate)  # type: ignore[arg-type]
    assert "12345" not in str(info.value)


def test_non_string_template() -> None:
    with pytest.raises(TypeError):
        parse_env_example(b"A=1")  # type: ignore[arg-type]
