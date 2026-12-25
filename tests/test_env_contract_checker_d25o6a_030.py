import pytest

from repo_ready.env_contract_checker_d25o6a_030 import (
    MASK,
    Diagnostic,
    EnvVarSpec,
    check_env_contract,
    format_diagnostics,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
export APP_NAME="demo app"
PORT=8000 # type: int
DEBUG=false   # type: bool
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_SIGNING=  # type: secret
GREETING="hello # not a comment"
API_TOKEN=changeme
LOG_LEVEL=info # optional

"""

SECRET = "hunter2"

VALID_ENV = {
    "APP_NAME": "prod",
    "PORT": "8080",
    "DEBUG": "Yes",
    "DATABASE_URL": "https://db.example.com:5432/app",
    "SESSION_SIGNING": SECRET,
    "GREETING": "hi",
    "API_TOKEN": SECRET,
}


@pytest.fixture
def specs():
    return parse_env_example(EXAMPLE)


def kinds(diagnostics):
    return [(d.kind, d.key) for d in diagnostics]


def test_parse_keys_in_file_order(specs):
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "SESSION_SIGNING",
        "GREETING",
        "API_TOKEN",
        "LOG_LEVEL",
    ]


def test_parse_types_and_required(specs):
    assert specs["PORT"] == EnvVarSpec("PORT", "int", True, 3, "8000")
    assert specs["DEBUG"].type == "bool"
    assert specs["DATABASE_URL"].type == "url"
    assert specs["SESSION_SIGNING"].type == "secret"
    assert specs["APP_NAME"].type == "str"
    assert specs["LOG_LEVEL"].required is False
    assert specs["LOG_LEVEL"].example == "info"


def test_parse_quoted_values(specs):
    assert specs["APP_NAME"].example == "demo app"
    assert specs["DATABASE_URL"].example == "postgres://localhost/db"
    assert specs["GREETING"].example == "hello # not a comment"
    assert specs["GREETING"].type == "str"
    assert specs["SESSION_SIGNING"].example == ""


def test_parse_type_and_optional_together():
    specs = parse_env_example("WORKERS=4 # type: int, optional\n")
    assert specs["WORKERS"].type == "int"
    assert specs["WORKERS"].required is False


def test_spec_repr_hides_example_value():
    specs = parse_env_example(f"DB_PASSWORD={SECRET} # type: secret\n")
    assert SECRET not in repr(specs)


@pytest.mark.parametrize(
    "text, message",
    [
        ("NOT A LINE\n", "line 1: expected KEY=value"),
        ("1BAD=x\n", "invalid key"),
        ("A=1\nA=2\n", "line 2: duplicate key"),
        ("A=1 # type: float\n", "unknown type 'float'"),
        ('A="open\n', "unterminated"),
        ('A="x" trailing\n', "unexpected text"),
    ],
)
def test_parse_errors(text, message):
    with pytest.raises(ValueError, match=message):
        parse_env_example(text)


def test_valid_config_has_no_diagnostics(specs):
    assert check_env_contract(specs, VALID_ENV) == []


def test_optional_key_may_be_present(specs):
    assert check_env_contract(specs, {**VALID_ENV, "LOG_LEVEL": "debug"}) == []


def test_missing_required_keys(specs):
    env = dict(VALID_ENV)
    del env["PORT"]
    del env["API_TOKEN"]
    result = check_env_contract(specs, env)
    assert kinds(result) == [("missing", "API_TOKEN"), ("missing", "PORT")]
    assert result[1].message == "required int key is not set"


def test_extra_undocumented_keys(specs):
    result = check_env_contract(specs, {**VALID_ENV, "ZED": "1", "EXTRA": "x"})
    assert kinds(result) == [("extra", "EXTRA"), ("extra", "ZED")]
    assert result[0].message == "undocumented key with value 'x'"


@pytest.mark.parametrize(
    "key, value, reason",
    [
        ("PORT", "eighty", "expected int"),
        ("PORT", "", "expected int"),
        ("DEBUG", "maybe", "expected bool"),
        ("DATABASE_URL", "localhost:5432", "expected url"),
        ("DATABASE_URL", "not a url", "expected url"),
        ("SESSION_SIGNING", "", "expected non-empty secret"),
    ],
)
def test_type_mismatches(specs, key, value, reason):
    result = check_env_contract(specs, {**VALID_ENV, key: value})
    assert kinds(result) == [("type_mismatch", key)]
    assert result[0].message.startswith(reason)


@pytest.mark.parametrize("value", ["0", "-12", "+7", " 42 "])
def test_int_values_accepted(specs, value):
    assert check_env_contract(specs, {**VALID_ENV, "PORT": value}) == []


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "on", "off", "no"])
def test_bool_values_accepted(specs, value):
    assert check_env_contract(specs, {**VALID_ENV, "DEBUG": value}) == []


def test_non_secret_mismatch_shows_value(specs):
    result = check_env_contract(specs, {**VALID_ENV, "PORT": "eighty"})
    assert result[0].message == "expected int, got 'eighty'"


def test_secret_annotated_value_is_masked():
    specs = parse_env_example("CIPHER_SEED=x # type: secret\n")
    result = check_env_contract(specs, {"CIPHER_SEED": ""})
    assert result == [
        Diagnostic("type_mismatch", "CIPHER_SEED", f"expected non-empty secret, got {MASK}")
    ]


def test_sensitive_name_type_mismatch_is_masked():
    specs = parse_env_example("DB_PASSWORD_LENGTH=0 # type: int\n")
    result = check_env_contract(specs, {"DB_PASSWORD_LENGTH": SECRET})
    output = format_diagnostics(result)
    assert SECRET not in output
    assert MASK in output


def test_sensitive_extra_key_is_masked(specs):
    leaked = "sk_" + "live_" + "abcd" * 4
    env = {**VALID_ENV, "STRIPE_SECRET_KEY": leaked, "GITHUB_TOKEN": SECRET}
    result = check_env_contract(specs, env)
    output = format_diagnostics(result) + repr(result)
    assert leaked not in output
    assert SECRET not in output
    assert kinds(result) == [("extra", "GITHUB_TOKEN"), ("extra", "STRIPE_SECRET_KEY")]
    assert all(MASK in d.message for d in result)


def test_no_raw_secret_in_any_output(specs):
    env = {
        "PORT": "eighty",
        "DEBUG": "maybe",
        "API_TOKEN": SECRET,
        "SESSION_SIGNING": SECRET,
        "AWS_SECRET_ACCESS_KEY": SECRET,
        "ADMIN_PASSWD": SECRET,
    }
    result = check_env_contract(specs, env)
    output = format_diagnostics(result) + repr(result)
    assert SECRET not in output
    assert "extra: AWS_SECRET_ACCESS_KEY: undocumented key with value ********" in output
    # PORT is neither secret-typed nor sensitive-named, so its value is shown.
    assert "type_mismatch: PORT: expected int, got 'eighty'" in output


@pytest.mark.parametrize(
    "name, expected",
    [
        ("API_KEY", True),
        ("db_password", True),
        ("GITHUB_TOKEN", True),
        ("CLIENT_SECRET", True),
        ("AUTH_HEADER", True),
        ("PORT", False),
        ("KEYBOARD_LAYOUT", False),
        ("TOKENIZER_MODEL", False),
    ],
)
def test_is_sensitive_name(name, expected):
    assert is_sensitive_name(name) is expected


def test_output_is_deterministic(specs):
    env_a = {"ZZ": "1", **VALID_ENV, "AA": "2"}
    env_b = dict(reversed(list(env_a.items())))
    del env_a["PORT"], env_b["PORT"]
    assert check_env_contract(specs, env_a) == check_env_contract(specs, env_b)
    assert kinds(check_env_contract(specs, env_a)) == [
        ("extra", "AA"),
        ("missing", "PORT"),
        ("extra", "ZZ"),
    ]


def test_format_diagnostics():
    diagnostics = [Diagnostic("missing", "PORT", "required int key is not set")]
    assert format_diagnostics(diagnostics) == "missing: PORT: required int key is not set"
    assert format_diagnostics([]) == ""
