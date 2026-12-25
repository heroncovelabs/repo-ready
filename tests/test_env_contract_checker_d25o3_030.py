import textwrap

import pytest

from repo_ready.env_contract_checker_d25o3_030 import (
    MASK,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"  # plain string
    PORT=8080 # type: int
    DEBUG='false' # type: bool
    DATABASE_URL=postgres://localhost/db # type: url
    SESSION_SIGNER= # type: secret
    API_TOKEN=changeme
    LOG_LEVEL=info # type: str, optional

    """
)

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/app",
    "SESSION_SIGNER": "hunter2",
    "API_TOKEN": "hunter3",
}


def test_parse_types_defaults_and_order():
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "SESSION_SIGNER",
        "API_TOKEN",
        "LOG_LEVEL",
    ]
    assert specs["APP_NAME"] == EnvVarSpec("APP_NAME", "str", True, "demo app", 2)
    assert specs["PORT"].type == "int" and specs["PORT"].default == "8080"
    assert specs["DEBUG"].type == "bool" and specs["DEBUG"].default == "false"
    assert specs["DATABASE_URL"].type == "url"
    assert specs["SESSION_SIGNER"].type == "secret"
    assert specs["SESSION_SIGNER"].default == ""
    assert specs["API_TOKEN"].type == "str"
    assert specs["LOG_LEVEL"].required is False


def test_parse_quotes_escapes_and_hashes():
    specs = parse_env_example(
        'A="x # not a comment"\n'
        "B='a\\nb' # type: str\n"
        'C="say \\"hi\\"\\n"\n'
        "D=abc#def\n"
        "E=\n"
    )
    assert specs["A"].default == "x # not a comment"
    assert specs["B"].default == "a\\nb"
    assert specs["C"].default == 'say "hi"\n'
    assert specs["D"].default == "abc#def"
    assert specs["E"].default == ""


def test_parse_ignores_non_type_comments():
    specs = parse_env_example("X=1 # the number of workers\n")
    assert specs["X"].type == "str"
    assert specs["X"].required is True


@pytest.mark.parametrize(
    "text, message",
    [
        ("not an assignment\n", "line 1: expected KEY=value"),
        ("A=1\nA=2\n", "line 2: duplicate key A"),
        ("A=1 # type: float\n", "line 1: unknown type 'float' for A"),
        ('A="open\n', "line 1: unterminated quoted value"),
        ("A='x' y\n", "line 1: unexpected text after quoted value"),
    ],
)
def test_parse_errors(text, message):
    with pytest.raises(ValueError) as excinfo:
        parse_env_example(text)
    assert str(excinfo.value) == message


def test_parse_error_never_echoes_line_content():
    with pytest.raises(ValueError) as excinfo:
        parse_env_example("PASSWORD hunter2\n")
    assert "hunter2" not in str(excinfo.value)


def test_valid_config_is_ok():
    report = check_env_contract(EXAMPLE, VALID_ENV)
    assert report.ok
    assert report.findings == ()
    assert report.render() == "env contract: OK"


def test_missing_required_and_optional_keys():
    env = dict(VALID_ENV)
    del env["PORT"]
    del env["API_TOKEN"]
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [
        ("missing", "API_TOKEN"),
        ("missing", "PORT"),
    ]
    assert report.findings[1].message == "PORT: required (int) but not set"


def test_extra_keys_reported_and_suppressible():
    env = dict(VALID_ENV, ZZZ="1", EXTRA_FLAG="on")
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [
        ("extra", "EXTRA_FLAG"),
        ("extra", "ZZZ"),
    ]
    assert check_env_contract(EXAMPLE, env, report_extra=False).ok


@pytest.mark.parametrize(
    "key, value, problem",
    [
        ("PORT", "eighty", "expected int"),
        ("PORT", "80.5", "expected int"),
        ("DEBUG", "maybe", "expected bool"),
        ("DATABASE_URL", "localhost:5432", "expected url with scheme and host"),
        ("DATABASE_URL", "not a url", "expected url with scheme and host"),
        ("SESSION_SIGNER", "", "expected non-empty secret"),
    ],
)
def test_type_mismatches(key, value, problem):
    report = check_env_contract(EXAMPLE, dict(VALID_ENV, **{key: value}))
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert (finding.kind, finding.key) == ("type_mismatch", key)
    assert problem in finding.message


@pytest.mark.parametrize("value", ["0", "-3", "+12", " 7 "])
def test_int_accepts_signed_integers(value):
    assert check_env_contract(EXAMPLE, dict(VALID_ENV, PORT=value)).ok


@pytest.mark.parametrize("value", ["TRUE", "no", "1", "Off"])
def test_bool_accepts_common_literals(value):
    assert check_env_contract(EXAMPLE, dict(VALID_ENV, DEBUG=value)).ok


def test_plain_type_mismatch_shows_value():
    report = check_env_contract(EXAMPLE, dict(VALID_ENV, PORT="eighty"))
    assert report.findings[0].message == "PORT: expected int, got 'eighty'"


def test_findings_sorted_by_kind_then_key():
    env = dict(VALID_ENV, PORT="x", DEBUG="x", NEW="1")
    del env["APP_NAME"]
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [
        ("missing", "APP_NAME"),
        ("extra", "NEW"),
        ("type_mismatch", "DEBUG"),
        ("type_mismatch", "PORT"),
    ]
    assert report.render().splitlines()[0] == "env contract: 4 problem(s)"


def test_accepts_parsed_specs_and_rejects_non_string_values():
    specs = parse_env_example(EXAMPLE)
    assert check_env_contract(specs, VALID_ENV).ok
    with pytest.raises(TypeError):
        check_env_contract(specs, dict(VALID_ENV, PORT=8080))


def test_secret_annotated_value_is_masked():
    report = check_env_contract("SEED= # type: secret\n", {"SEED": ""})
    assert report.findings[0].message == "SEED: expected non-empty secret, got '****'"
    assert check_env_contract("SEED= # type: secret\n", {"SEED": "hunter2"}).ok
    assert mask_value(EnvVarSpec("SEED", "secret"), "hunter2") == MASK
    assert mask_value("SEED", "hunter2") == "hunter2"


@pytest.mark.parametrize(
    "key, annotation",
    [
        ("DB_PASSWORD", "int"),
        ("GITHUB_TOKEN", "url"),
        ("STRIPE_SECRET_KEY", "bool"),
        ("AWS_ACCESS_KEY_ID", "int"),
        ("SMTP_PASS", "int"),
    ],
)
def test_sensitive_values_never_appear_in_diagnostics(key, annotation):
    raw = "AKIA" + "ABCD" * 4
    report = check_env_contract(f"{key}= # type: {annotation}\n", {key: raw})
    assert [f.kind for f in report.findings] == ["type_mismatch"]
    assert raw not in report.findings[0].message
    assert raw not in report.render()
    assert raw not in repr(report)
    assert MASK in report.findings[0].message


def test_url_password_masked_for_non_sensitive_names():
    raw_password = "hunter" + "2"
    value = f"postgres://admin:{raw_password}@db:5432/app"
    report = check_env_contract("DATABASE_URL=x # type: int\n", {"DATABASE_URL": value})
    message = report.findings[0].message
    assert raw_password not in message
    assert "postgres://admin:****@db:5432/app" in message


def test_spec_repr_hides_default():
    specs = parse_env_example("DB_PASSWORD=hunter2\n")
    assert "hunter2" not in repr(specs)


def test_is_sensitive_name():
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("API_KEY")
    assert is_sensitive_name("OAUTH_CLIENT_SECRET")
    assert not is_sensitive_name("KEYBOARD_LAYOUT")
    assert not is_sensitive_name("PORT")


def test_check_is_deterministic():
    env = dict(VALID_ENV, PORT="x", B="1", A="2")
    first = check_env_contract(EXAMPLE, env)
    second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
    assert first == second
