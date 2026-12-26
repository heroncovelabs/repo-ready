from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_d26o7c_142 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    parse_env_example,
)

TEMPLATE = """\
# Service settings

export PORT=8080  # type: int
DEBUG=false # type: bool
BASE_URL="https://example.com/#top"  # type: url
SESSION='abc # not a comment'  # type: secret
NAME=my#app
EMPTY= # type: int
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "BASE_URL": "sqlite:///data.db",
    "SESSION": "anything",
    "NAME": "",
    "EMPTY": "0",
}


def test_parse_comments_quotes_and_annotations() -> None:
    parsed = {v.name: (v.type, v.default) for v in parse_env_example(TEMPLATE).variables}
    assert parsed == {
        "BASE_URL": ("url", "https://example.com/#top"),
        "DEBUG": ("bool", "false"),
        "EMPTY": ("int", ""),
        "NAME": (None, "my#app"),
        "PORT": ("int", "8080"),
        "SESSION": ("secret", "abc # not a comment"),
    }


def test_parse_escapes_bom_crlf_and_duplicates() -> None:
    text = '\ufeffA="x\\"y\\n"\r\nB=1 # type: secret\r\nB=2 # type: int\r\n'
    first, second = parse_env_example(text).variables
    assert first.default == 'x"y\n'
    assert (second.type, second.default) == ("secret", "2")


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='hunter2' tail", "A=1 # type: hunter2", "1A=hunter2"],
)
def test_parse_errors_do_not_echo_content(line: str) -> None:
    with pytest.raises(EnvContractError, match="line 2") as info:
        parse_env_example("OK=1\n" + line)
    assert "hunter2" not in str(info.value)


def test_load_file_and_encoding_error(tmp_path) -> None:
    path = tmp_path / ".env.example"
    path.write_text("A=1 # type: int\n", encoding="utf-8")
    assert load_env_example(path).variables[0].type == "int"
    path.write_bytes(b"A=\xff\n")
    with pytest.raises(EnvContractError, match="UTF-8"):
        load_env_example(path)


def test_valid_config() -> None:
    report = check_env_contract(TEMPLATE, VALID)
    assert report.ok
    assert report.format() == "ok"


def test_missing_and_extra_keys_are_sorted() -> None:
    report = check_env_contract("B=\nA=\n", {"Z": "1", "C": "2"})
    assert report.missing == ("A", "B")
    assert report.extra == ("C", "Z")
    assert report.format() == (
        "missing_key: required key A is missing\n"
        "missing_key: required key B is missing\n"
        "extra_key: key C is not documented (value '2')\n"
        "extra_key: key Z is not documented (value '1')"
    )


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", "1.5"),
        ("int", ""),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:abc"),
        ("url", "https://a b"),
    ],
)
def test_type_mismatch(kind: str, value: str) -> None:
    report = check_env_contract(f"A= # type: {kind}", {"A": value})
    assert report.mismatched == ("A",)
    issue = report.issues[0]
    assert (issue.expected, issue.value) == (kind, value)
    assert issue.message == f"key A expects {kind}, got {value!r}"


def test_secret_values_never_appear() -> None:
    template = "PIN= # type: secret\nAPI_TOKEN= # type: int\nPORT= # type: int\n"
    candidate = {
        "PIN": "pin-9911",
        "API_TOKEN": "tok-raw",
        "PORT": "x-tok-raw",
        "DB_PASSWORD": "pw-raw",
        "DATABASE": "postgres://u:cred@host/db",
    }
    report = check_env_contract(template, candidate)
    everything = report.format() + repr(report)
    for raw in ("pin-9911", "tok-raw", "pw-raw", "cred"):
        assert raw not in everything
    assert [issue.value for issue in report.issues] == [MASK, MASK, MASK, MASK]


def test_secret_annotation_masks_extra_copy_and_contract_repr() -> None:
    contract = parse_env_example("PIN=default-pin # type: secret")
    assert "default-pin" not in repr(contract)
    report = check_env_contract(contract, {"PIN": "4242", "COPY": "id-4242"})
    assert "4242" not in report.format()


@pytest.mark.parametrize("name", ["API_KEY", "GITHUB_TOKEN", "db_password", "SENTRY_DSN"])
def test_sensitive_names(name: str) -> None:
    assert is_sensitive_name(name)


def test_ordinary_names_are_not_sensitive() -> None:
    assert not is_sensitive_name("MONKEY")
    assert not is_sensitive_name("PORT")


def test_invalid_input_types() -> None:
    with pytest.raises(TypeError):
        parse_env_example(b"A=1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_env_contract(None, {})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_env_contract("A=", [])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_env_contract("A=", {1: "x"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="value for A"):
        check_env_contract("A=", {"A": 1})  # type: ignore[dict-item]
