"""Tests for the ``.env.example`` runtime contract checker."""

from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_d25o3_193 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# Service settings
PORT=8080  # type: int
DEBUG=false # type: bool
export SITE_URL="https://example.com/#home" # type: url
SESSION='abc # not a comment' # type: secret
NAME=demo
"""

VALID = {
    "PORT": "-12",
    "DEBUG": "YES",
    "SITE_URL": "sqlite:///db.sqlite3",
    "SESSION": "anything",
    "NAME": "",
}


def test_parse_comments_quotes_and_annotations() -> None:
    specs = parse_env_example("\ufeff" + TEMPLATE)
    assert list(specs) == ["PORT", "DEBUG", "SITE_URL", "SESSION", "NAME"]
    assert [spec.type for spec in specs.values()] == ["int", "bool", "url", "secret", None]
    assert specs["SITE_URL"].default == "https://example.com/#home"
    assert specs["SESSION"].default == "abc # not a comment"
    assert specs["PORT"].line == 2


def test_parse_value_edge_cases() -> None:
    specs = parse_env_example('A=x#y\nB= # type: int\nC="q\\"\\n"\nD=\'a\\n\'\n')
    assert specs["A"].default == "x#y"
    assert (specs["B"].default, specs["B"].type) == ("", "int")
    assert specs["C"].default == 'q"\n'
    assert specs["D"].default == "a\\n"


def test_repeated_key_stays_secret() -> None:
    spec = parse_env_example("A=1 # type: secret\nA=2 # type: int\n")["A"]
    assert (spec.type, spec.default, spec.sensitive) == ("int", "2", True)


@pytest.mark.parametrize(
    "line",
    ["hunter2", "1A=hunter2", 'A="hunter2', 'A="x" hunter2', "A=1 # type: hunter2"],
)
def test_parse_errors_do_not_echo_content(line: str) -> None:
    with pytest.raises(ValueError, match="line 1") as caught:
        parse_env_example(line)
    assert "hunter2" not in str(caught.value)


def test_valid_configuration() -> None:
    report = check_env_contract(TEMPLATE, VALID)
    assert report.ok
    assert report.findings == ()
    assert report.format() == "env contract OK"


def test_missing_and_extra_keys_are_ordered() -> None:
    env = {key: value for key, value in VALID.items() if key not in {"PORT", "DEBUG"}}
    env.update({"ZED": "1", "ALPHA": "2"})
    report = check_env_contract(TEMPLATE, env)
    assert report.missing == ("DEBUG", "PORT")
    assert report.extra == ("ALPHA", "ZED")
    assert [item.kind for item in report.findings] == [MISSING, MISSING, EXTRA, EXTRA]
    assert not report.ok


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http:///path"),
        ("url", "http://host:abc"),
        ("url", "http://[bad"),
        ("url", "http://a b"),
    ],
)
def test_type_errors(kind: str, value: str) -> None:
    report = check_env_contract(f"V= # type: {kind}", {"V": value})
    (finding,) = report.findings
    assert (finding.kind, finding.expected, finding.value) == (TYPE_MISMATCH, kind, repr(value))
    assert report.format() == f"type_mismatch: variable 'V' expects type {kind}, got {value!r}"


@pytest.mark.parametrize(
    "name", ["API_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "client_secret", "SENTRY_DSN"]
)
def test_sensitive_names_are_masked(name: str) -> None:
    report = check_env_contract(f"{name}=0 # type: int", {name: "hunter2"})
    assert report.findings[0].value == MASK
    assert "hunter2" not in f"{report!r} {report.format()} {report.to_dict()}"


def test_ordinary_names_are_not_sensitive() -> None:
    assert not any(is_sensitive_name(name) for name in ("PORT", "MONKEY", "AUTHOR", "BYPASS"))


@pytest.mark.parametrize(
    "value",
    ["hunter2", "prefix-hunter2", "user:pw@host", "host?token=abc"],
)
def test_leaked_values_in_ordinary_variables_are_masked(value: str) -> None:
    template = "S= # type: secret\nPORT=1 # type: int"
    report = check_env_contract(template, {"S": "hunter2", "PORT": value})
    assert report.findings[0].value == MASK
    assert value not in report.format()


def test_template_and_extra_secrets_never_appear() -> None:
    template = "S=tmplsecret # type: secret\nA=1 # type: int\nB=1 # type: int"
    env = {"A": "tmplsecret", "B": "extrasecret", "OTHER_TOKEN": "extrasecret"}
    report = check_env_contract(template, env)
    output = f"{report!r} {report.format()} {parse_env_example(template)!r}"
    assert "tmplsecret" not in output
    assert "extrasecret" not in output


@pytest.mark.parametrize(
    ("template", "env"),
    [(None, {}), ("", []), ("", {1: "a"}), ("", {"A": 1})],
)
def test_wrong_input_types(template: object, env: object) -> None:
    with pytest.raises(TypeError):
        check_env_contract(template, env)  # type: ignore[arg-type]
