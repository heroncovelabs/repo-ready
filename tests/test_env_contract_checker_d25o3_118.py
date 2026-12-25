import pytest

from repo_ready.env_contract_checker_d25o3_118 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Service settings
export APP_NAME="demo # not a comment"
PORT=8000  # type: int
DEBUG=false # type: bool, optional
DATABASE_URL='postgres://localhost/db' # type: url
SESSION_SIGNING=changeme # type: secret
DB_PASSWORD=
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "SESSION_SIGNING": "hunter2",
    "DB_PASSWORD": "hunter3",
}


def _kinds(report):
    return [(d.kind, d.key) for d in report.diagnostics]


def test_parse_comments_quotes_and_annotations():
    entries = parse_env_example(EXAMPLE)
    assert entries == (
        EnvEntry("APP_NAME", "demo # not a comment", "str", True, 2),
        EnvEntry("PORT", "8000", "int", True, 3),
        EnvEntry("DEBUG", "false", "bool", False, 4),
        EnvEntry("DATABASE_URL", "postgres://localhost/db", "url", True, 5),
        EnvEntry("SESSION_SIGNING", "changeme", "secret", True, 6),
        EnvEntry("DB_PASSWORD", "", "str", True, 7),
    )


def test_parse_double_quote_escapes_and_hash_without_space():
    (quoted, unquoted) = parse_env_example('A="x\\"y\\\\z\\n"\nB=abc#def\n')
    assert quoted.default == 'x"y\\z\n'
    assert unquoted.default == "abc#def"


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOT AN ENTRY", "line 1: expected KEY=value"),
        ("A='open", "unterminated single-quoted"),
        ('A="open', "unterminated double-quoted"),
        ("A='x' trailing", "unexpected text"),
        ("A=1 # type: float", "unknown type 'float'"),
        ("A=1\nA=2", "line 2: duplicate key 'A'"),
    ],
)
def test_parse_errors(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_env_example(text)


def test_valid_config_passes():
    report = check_env_contract(EXAMPLE, VALID_ENV)
    assert report.ok
    assert report.diagnostics == ()
    assert report.format() == "env contract satisfied"


def test_accepts_parsed_entries():
    assert check_env_contract(parse_env_example(EXAMPLE), VALID_ENV).ok


def test_missing_required_and_optional_keys():
    env = dict(VALID_ENV)
    del env["PORT"]
    del env["DEBUG"]
    report = check_env_contract(EXAMPLE, env)
    assert _kinds(report) == [(MISSING, "PORT")]
    assert report.diagnostics[0].message == "required key PORT is not set"


def test_extra_undocumented_keys():
    env = dict(VALID_ENV, ZZZ_FLAG="on", LOG_LEVEL="info")
    report = check_env_contract(EXAMPLE, env)
    assert _kinds(report) == [(EXTRA, "LOG_LEVEL"), (EXTRA, "ZZZ_FLAG")]
    assert "'info'" in report.diagnostics[0].message


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "80a"),
        ("PORT", ""),
        ("DEBUG", "maybe"),
        ("DATABASE_URL", "localhost/db"),
        ("SESSION_SIGNING", ""),
    ],
)
def test_type_mismatches(key, value):
    report = check_env_contract(EXAMPLE, dict(VALID_ENV, **{key: value}))
    assert _kinds(report) == [(TYPE_MISMATCH, key)]


def test_type_mismatch_shows_non_sensitive_value():
    report = check_env_contract(EXAMPLE, dict(VALID_ENV, PORT="eighty"))
    assert report.diagnostics[0].message == "PORT expected int, got 'eighty'"


def test_diagnostics_are_sorted_deterministically():
    env = {"ZED": "1", "PORT": "x", "ALPHA": "2", "DATABASE_URL": "nope"}
    first = check_env_contract(EXAMPLE, env)
    second = check_env_contract(EXAMPLE, dict(reversed(list(env.items()))))
    assert first == second
    assert _kinds(first) == [
        (MISSING, "APP_NAME"),
        (MISSING, "DB_PASSWORD"),
        (MISSING, "SESSION_SIGNING"),
        (EXTRA, "ALPHA"),
        (EXTRA, "ZED"),
        (TYPE_MISMATCH, "DATABASE_URL"),
        (TYPE_MISMATCH, "PORT"),
    ]


@pytest.mark.parametrize(
    "key", ["DB_PASSWORD", "API_TOKEN", "aws_secret_access_key", "AUTH", "PRIVATE_KEY"]
)
def test_sensitive_names(key):
    assert is_sensitive_name(key)


@pytest.mark.parametrize("key", ["PORT", "MONKEY", "AUTHOR", "TOKENIZER_MODE"])
def test_non_sensitive_names(key):
    assert not is_sensitive_name(key)


def test_secrets_are_masked_in_all_output():
    secret_value = "sk-" + "live" + "9" * 12
    example = (
        "SESSION_SIGNING=x # type: secret\n"
        "DB_PASSWORD=1 # type: int\n"
        "WEBHOOK_URL= # type: secret\n"
    )
    env = {
        "SESSION_SIGNING": "",
        "DB_PASSWORD": secret_value,
        "WEBHOOK_URL": secret_value,
        "GITHUB_TOKEN": secret_value,
    }
    report = check_env_contract(example, env)
    assert _kinds(report) == [
        (EXTRA, "GITHUB_TOKEN"),
        (TYPE_MISMATCH, "DB_PASSWORD"),
        (TYPE_MISMATCH, "SESSION_SIGNING"),
    ]
    output = report.format() + repr(report)
    assert secret_value not in output
    assert all(MASK in d.message for d in report.diagnostics)
    assert report.diagnostics[1].message == f"DB_PASSWORD expected int, got {MASK}"
