import pytest

from repo_ready.env_contract_checker_d24e1_387 import (
    MASK,
    Diagnostic,
    EnvSpec,
    check_env_contract,
    format_diagnostics,
    load_env_example,
    parse_env_example,
)

EXAMPLE = """\
# Service configuration
export APP_NAME="demo app"   # the display name
PORT=8080 # type: int
DEBUG='false' # type: bool
DATABASE_URL=postgres://localhost/db # type: url
SESSION_KEY= # type: secret
API_TOKEN=changeme
GREETING="hello # not a comment"
LOG_LEVEL=info # type: str, optional
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.example.com/main",
    "SESSION_KEY": "hunter2",
    "API_TOKEN": "hunter3",
    "GREETING": "hi",
}


@pytest.fixture
def specs():
    return parse_env_example(EXAMPLE)


def test_parse_comments_quotes_and_annotations(specs):
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "SESSION_KEY",
        "API_TOKEN",
        "GREETING",
        "LOG_LEVEL",
    ]
    assert specs["APP_NAME"] == EnvSpec("APP_NAME", "str", True, "demo app", 2)
    assert specs["PORT"].type == "int" and specs["PORT"].example == "8080"
    assert specs["DEBUG"].type == "bool" and specs["DEBUG"].example == "false"
    assert specs["DATABASE_URL"].type == "url"
    assert specs["SESSION_KEY"].type == "secret" and specs["SESSION_KEY"].example == ""
    assert specs["GREETING"].example == "hello # not a comment"
    assert specs["LOG_LEVEL"].required is False


def test_parse_double_quote_escapes():
    specs = parse_env_example('MSG="say \\"hi\\"\\nbye"\n')
    assert specs["MSG"].example == 'say "hi"\nbye'


def test_parse_hash_without_space_is_part_of_value():
    assert parse_env_example("COLOR=#fff\nTAG=a#b\n")["TAG"].example == "a#b"
    assert parse_env_example("COLOR=#fff\n")["COLOR"].example == ""


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOT A LINE\n", "line 1"),
        ("1BAD=x\n", "line 1"),
        ("A=1\nA=2\n", "duplicate"),
        ('A="open\n', "unterminated"),
        ('A="x" trailing\n', "unexpected text"),
        ("A=1 # type: float\n", "unknown type"),
    ],
)
def test_parse_errors(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_env_example(text)


def test_parse_error_does_not_echo_line_content():
    with pytest.raises(ValueError) as excinfo:
        parse_env_example('PASSWORD="hunter2\n')
    assert "hunter2" not in str(excinfo.value)


def test_load_env_example(tmp_path):
    path = tmp_path / ".env.example"
    path.write_text(EXAMPLE, encoding="utf-8")
    assert load_env_example(str(path)) == parse_env_example(EXAMPLE)


def test_valid_config_has_no_diagnostics(specs):
    assert check_env_contract(specs, VALID_ENV) == []


def test_optional_key_may_be_present(specs):
    assert check_env_contract(specs, {**VALID_ENV, "LOG_LEVEL": "debug"}) == []


def test_missing_required_keys(specs):
    env = dict(VALID_ENV)
    del env["PORT"]
    del env["SESSION_KEY"]
    assert check_env_contract(specs, env) == [
        Diagnostic("PORT", "missing", "PORT: required key is missing"),
        Diagnostic("SESSION_KEY", "missing", "SESSION_KEY: required key is missing"),
    ]


def test_extra_undocumented_keys(specs):
    env = {**VALID_ENV, "ZED": "z", "ALPHA": "a"}
    assert check_env_contract(specs, env) == [
        Diagnostic("ALPHA", "extra", "ALPHA: undocumented key (value 'a')"),
        Diagnostic("ZED", "extra", "ZED: undocumented key (value 'z')"),
    ]


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "eighty"),
        ("PORT", "8.5"),
        ("DEBUG", "maybe"),
        ("DATABASE_URL", "not a url"),
        ("DATABASE_URL", "localhost:5432"),
    ],
)
def test_type_mismatches(specs, key, value):
    diagnostics = check_env_contract(specs, {**VALID_ENV, key: value})
    assert [(d.key, d.code) for d in diagnostics] == [(key, "type")]
    assert repr(value) in diagnostics[0].message


@pytest.mark.parametrize("value", ["-3", "+42", "0"])
def test_int_values_accepted(specs, value):
    assert check_env_contract(specs, {**VALID_ENV, "PORT": value}) == []


@pytest.mark.parametrize("value", ["TRUE", "off", "1", "No"])
def test_bool_values_accepted(specs, value):
    assert check_env_contract(specs, {**VALID_ENV, "DEBUG": value}) == []


def test_empty_secret_is_type_error_and_masked(specs):
    diagnostics = check_env_contract(specs, {**VALID_ENV, "SESSION_KEY": ""})
    assert diagnostics == [
        Diagnostic("SESSION_KEY", "type", f"SESSION_KEY: expected secret, got {MASK}")
    ]


def test_sensitive_named_values_are_masked_in_type_errors():
    specs = parse_env_example("DB_PASSWORD=x # type: int\nAPI_KEY=x # type: url\n")
    env = {"DB_PASSWORD": "hunter2", "API_KEY": "hunter3"}
    output = format_diagnostics(check_env_contract(specs, env))
    assert "hunter2" not in output and "hunter3" not in output
    assert output == (
        f"[type] API_KEY: expected url, got {MASK}\n"
        f"[type] DB_PASSWORD: expected int, got {MASK}"
    )


def test_extra_sensitive_keys_are_masked(specs):
    secret = "ghp" + "_" + "x1y2" * 9
    env = {**VALID_ENV, "GITHUB_TOKEN": secret, "AWS_SECRET_ACCESS_KEY": "hunter2"}
    diagnostics = check_env_contract(specs, env)
    output = format_diagnostics(diagnostics)
    assert secret not in output and "hunter2" not in output
    assert [d.message for d in diagnostics] == [
        f"AWS_SECRET_ACCESS_KEY: undocumented key (value {MASK})",
        f"GITHUB_TOKEN: undocumented key (value {MASK})",
    ]


def test_no_raw_values_in_any_diagnostic_for_secrets(specs):
    env = {
        "PORT": "x",
        "SESSION_KEY": "",
        "API_TOKEN": "hunter2",
        "CLIENT_SECRET": "hunter3",
        "SMTP_PASSWORD": "hunter4",
    }
    output = format_diagnostics(check_env_contract(specs, env))
    for raw in ("hunter2", "hunter3", "hunter4"):
        assert raw not in output
    assert output.count(MASK) == 3


def test_output_is_deterministic_and_sorted(specs):
    env = {"ZZZ": "1", "PORT": "x", "AAA": "2"}
    first = check_env_contract(specs, env)
    second = check_env_contract(specs, dict(reversed(list(env.items()))))
    assert first == second
    assert [d.key for d in first] == sorted(d.key for d in first)


def test_defaults_to_os_environ(monkeypatch):
    specs = parse_env_example("ONLY_KEY=1 # type: int\n")
    monkeypatch.setattr("os.environ", {"ONLY_KEY": "7"})
    assert check_env_contract(specs) == []
