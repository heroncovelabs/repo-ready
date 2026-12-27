import textwrap

import pytest

from repo_ready.env_contract_checker_d27o9a_042 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvContractReport,
    EnvVarSpec,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"  # type: str

    PORT=8080 # type: int
    DEBUG=false # type: bool
    DATABASE_URL='postgres://localhost/app' # type: url
    SESSION_SIGNER=changeme # type: secret
    DB_PASSWORD=
    LOG_LEVEL=info # optional
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "https://db.internal:5432/app",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
}


def test_parse_comments_quotes_and_annotations():
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "SESSION_SIGNER",
        "DB_PASSWORD",
        "LOG_LEVEL",
    ]
    assert specs["APP_NAME"] == EnvVarSpec("APP_NAME", "str", True, 2, "demo app")
    assert specs["PORT"].type == "int" and specs["PORT"].default == "8080"
    assert specs["DEBUG"].type == "bool"
    assert specs["DATABASE_URL"].type == "url"
    assert specs["DATABASE_URL"].default == "postgres://localhost/app"
    assert specs["SESSION_SIGNER"].type == "secret"
    assert specs["DB_PASSWORD"] == EnvVarSpec("DB_PASSWORD", "str", True, 8, "")
    assert specs["LOG_LEVEL"].required is False


def test_parse_quoted_values_keep_hashes_and_escapes():
    specs = parse_env_example(
        'A="x # not a comment"\n'
        "B='literal \\n # kept'  # type: str\n"
        'C="line\\nbreak \\"q\\""\n'
        "D=value#nospace\n"
    )
    assert specs["A"].default == "x # not a comment"
    assert specs["B"].default == "literal \\n # kept"
    assert specs["C"].default == 'line\nbreak "q"'
    assert specs["D"].default == "value#nospace"


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOEQUALS\n", "line 1: expected KEY=value"),
        ("1BAD=x\n", "line 1: expected KEY=value"),
        ("A=1\nA=2\n", "line 2: duplicate key 'A'"),
        ("A=1 # type: float\n", "unknown type 'float'"),
        ('A="open\n', "unterminated double-quoted"),
        ("A='open\n", "unterminated single-quoted"),
        ('A="x" trailing\n', "unexpected text"),
    ],
)
def test_parse_errors(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_env_example(text)


def test_parse_errors_do_not_echo_values():
    with pytest.raises(ValueError) as info:
        parse_env_example('API_TOKEN="hunter2 # type: secret\n')
    assert "hunter2" not in str(info.value)


def test_spec_repr_hides_default():
    spec = parse_env_example("SESSION_SIGNER=hunter2 # type: secret\n")["SESSION_SIGNER"]
    assert "hunter2" not in repr(spec)


def test_valid_config_is_ok():
    report = check_env_contract(EXAMPLE, VALID)
    assert report == EnvContractReport(())
    assert report.ok
    assert report.format() == "env contract satisfied"


def test_optional_key_may_be_set_or_absent():
    assert check_env_contract(EXAMPLE, {**VALID, "LOG_LEVEL": "debug"}).ok


def test_missing_required_keys():
    candidate = {k: v for k, v in VALID.items() if k not in {"PORT", "DB_PASSWORD"}}
    report = check_env_contract(EXAMPLE, candidate)
    assert report.keys(MISSING) == ("DB_PASSWORD", "PORT")
    assert not report.ok
    assert "PORT is required but not set" in report.format()


def test_extra_undocumented_keys():
    report = check_env_contract(EXAMPLE, {**VALID, "ZETA": "1", "ALPHA": "2"})
    assert report.keys(EXTRA) == ("ALPHA", "ZETA")
    assert report.diagnostics[0].message == "ALPHA is set but not documented in .env.example"


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "eighty"),
        ("PORT", "80.5"),
        ("DEBUG", "maybe"),
        ("DATABASE_URL", "localhost:5432"),
        ("SESSION_SIGNER", ""),
    ],
)
def test_type_mismatches(key, value):
    report = check_env_contract(EXAMPLE, {**VALID, key: value})
    assert report.keys(TYPE_MISMATCH) == (key,)


@pytest.mark.parametrize("value", ["-3", "+7", " 42 "])
def test_int_accepts_signed_and_padded(value):
    assert check_env_contract(EXAMPLE, {**VALID, "PORT": value}).ok


@pytest.mark.parametrize("value", ["TRUE", "0", "Off", "no"])
def test_bool_accepts_common_spellings(value):
    assert check_env_contract(EXAMPLE, {**VALID, "DEBUG": value}).ok


def test_type_mismatch_shows_non_sensitive_value():
    report = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"})
    assert report.diagnostics[0].message == (
        "PORT has type int: expected an integer, got 'eighty'"
    )


def test_diagnostics_sorted_by_kind_then_key():
    candidate = {"EXTRA_B": "1", "EXTRA_A": "1", **VALID, "PORT": "x", "DEBUG": "x"}
    del candidate["APP_NAME"]
    report = check_env_contract(EXAMPLE, candidate)
    assert [(d.kind, d.key) for d in report.diagnostics] == [
        (MISSING, "APP_NAME"),
        (EXTRA, "EXTRA_A"),
        (EXTRA, "EXTRA_B"),
        (TYPE_MISMATCH, "DEBUG"),
        (TYPE_MISMATCH, "PORT"),
    ]


def test_result_independent_of_candidate_order():
    candidate = {**VALID, "PORT": "x", "NEW": "1"}
    reversed_candidate = dict(reversed(list(candidate.items())))
    assert check_env_contract(EXAMPLE, candidate) == check_env_contract(
        EXAMPLE, reversed_candidate
    )


def test_secret_annotated_value_is_masked():
    raw = "AKIA" + "ABCD" * 4
    spec = parse_env_example("SIGNER=x # type: secret\n")["SIGNER"]
    assert spec.sensitive
    assert mask_value("SIGNER", raw, spec) == MASK
    report = check_env_contract({"SIGNER": spec}, {"SIGNER": ""})
    assert report.diagnostics[0].message == (
        f"SIGNER has type secret: expected a non-empty secret, got {MASK!r}"
    )


def test_sensitive_named_values_masked_in_all_diagnostics():
    raw = "hunter2"
    specs = parse_env_example(
        "DB_PASSWORD=x # type: int\nAPI_KEY=x # type: url\nAUTH_TOKEN=x # type: bool\n"
    )
    candidate = {"DB_PASSWORD": raw, "API_KEY": raw, "AUTH_TOKEN": raw, "CLIENT_SECRET": raw}
    report = check_env_contract(specs, candidate)
    assert report.keys(TYPE_MISMATCH) == ("API_KEY", "AUTH_TOKEN", "DB_PASSWORD")
    assert report.keys(EXTRA) == ("CLIENT_SECRET",)
    output = report.format() + repr(report) + "".join(str(d) for d in report.diagnostics)
    assert raw not in output
    assert report.format().count(f"got {MASK!r}") == 3


def test_url_credentials_masked_for_non_sensitive_keys():
    report = check_env_contract(
        parse_env_example("DATABASE_URL= # type: url\n"),
        {"DATABASE_URL": "postgres:/admin:hunter2@db"},
    )
    assert "hunter2" not in report.format()
    assert mask_value("DATABASE_URL", "https://u:hunter2@h/x") == f"https://{MASK}@h/x"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("DB_PASSWORD", True),
        ("api_key", True),
        ("GITHUB_TOKEN", True),
        ("CLIENT_SECRET", True),
        ("SENTRY_DSN", True),
        ("PORT", False),
        ("KEYBOARD_LAYOUT", False),
        ("DATABASE_URL", False),
    ],
)
def test_is_sensitive_name(name, expected):
    assert is_sensitive_name(name) is expected


def test_non_string_candidate_values_rejected():
    with pytest.raises(TypeError):
        check_env_contract(EXAMPLE, {**VALID, "PORT": 8080})
