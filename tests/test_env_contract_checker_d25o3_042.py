import dataclasses
import textwrap

import pytest

from repo_ready.env_contract_checker_d25o3_042 import (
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
    APP_NAME=demo
    export PORT=8080  # type: int
    DEBUG="false" # type: bool
    API_URL='https://api.example.com/v1' # type: url
    SESSION_SIGNER= # type: secret
    DB_PASSWORD=
    GREETING="hello # not a comment"
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "http://localhost:8000",
    "SESSION_SIGNER": "hunter2",
    "DB_PASSWORD": "correct-horse",
    "GREETING": "hi",
}


# --- parsing -----------------------------------------------------------------


def test_parse_types_defaults_and_required():
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "API_URL",
        "SESSION_SIGNER",
        "DB_PASSWORD",
        "GREETING",
    ]
    assert specs["APP_NAME"] == EnvVarSpec("APP_NAME", "demo", "str", False)
    assert specs["PORT"] == EnvVarSpec("PORT", "8080", "int", False)
    assert specs["DEBUG"] == EnvVarSpec("DEBUG", "false", "bool", False)
    assert specs["API_URL"] == EnvVarSpec("API_URL", "https://api.example.com/v1", "url", False)
    assert specs["SESSION_SIGNER"] == EnvVarSpec("SESSION_SIGNER", "", "secret", True)
    assert specs["DB_PASSWORD"] == EnvVarSpec("DB_PASSWORD", "", "str", True)


def test_parse_quoted_values_keep_hash_and_escapes():
    specs = parse_env_example('A="x # y"\nB=\'a\\nb\'\nC="line\\nbreak \\"q\\""  # type: secret\n')
    assert specs["A"].default == "x # y"
    assert specs["B"].default == "a\\nb"
    assert specs["C"].default == 'line\nbreak "q"'
    assert specs["C"].type == "secret"


def test_parse_bare_value_comment_rules():
    specs = parse_env_example("TAG=v1#2\nCOLOR='#fff'\nEMPTY=# note\nSIZE=10 # type: int\n")
    assert specs["TAG"].default == "v1#2"
    assert specs["COLOR"].default == "#fff"
    assert specs["EMPTY"].default == ""
    assert specs["SIZE"].default == "10"
    assert specs["SIZE"].type == "int"


def test_parse_ignores_comments_and_blank_lines():
    assert parse_env_example("\n# FOO=1\n   # type: int\n\n") == {}


def test_plain_comment_does_not_set_type():
    assert parse_env_example("NAME=x # the display name\n")["NAME"].type == "str"


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOT AN ENTRY\n", "line 1: expected KEY=VALUE"),
        ("1BAD=x\n", "line 1: invalid key name"),
        ("A=1\nA=2\n", "line 2: duplicate key 'A'"),
        ('A="open\n', "line 1: unterminated double-quoted value"),
        ("A='open\n", "line 1: unterminated single-quoted value"),
        ('A="x" trailing\n', "line 1: unexpected text after quoted value"),
        ("A=1 # type: float\n", "line 1: unknown type 'float'"),
    ],
)
def test_parse_errors(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_env_example(text)


def test_parse_error_never_echoes_line_content():
    with pytest.raises(ValueError) as excinfo:
        parse_env_example("hunter2 is my password\n")
    assert "hunter2" not in str(excinfo.value)


# --- validation ----------------------------------------------------------------


def test_valid_config_is_ok():
    report = check_env_contract(EXAMPLE, VALID)
    assert report == EnvContractReport(())
    assert report.ok
    assert report.format() == "ok"


def test_optional_keys_may_be_omitted():
    candidate = {"SESSION_SIGNER": "hunter2", "DB_PASSWORD": "pw"}
    assert check_env_contract(EXAMPLE, candidate).ok


def test_missing_required_keys():
    candidate = dict(VALID)
    del candidate["SESSION_SIGNER"]
    del candidate["DB_PASSWORD"]
    del candidate["PORT"]  # optional: has a default
    report = check_env_contract(EXAMPLE, candidate)
    assert [(issue.kind, issue.key) for issue in report.issues] == [
        (MISSING, "DB_PASSWORD"),
        (MISSING, "SESSION_SIGNER"),
    ]
    assert report.issues[0].message == "DB_PASSWORD is required but not set"


def test_extra_undocumented_keys():
    candidate = dict(VALID, ZETA="1", ALPHA="2")
    report = check_env_contract(EXAMPLE, candidate)
    assert [(issue.kind, issue.key) for issue in report.by_kind(EXTRA)] == [
        (EXTRA, "ALPHA"),
        (EXTRA, "ZETA"),
    ]
    assert report.issues[0].message == "ALPHA is set but not documented in .env.example"


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "eighty"),
        ("PORT", "80.5"),
        ("PORT", ""),
        ("DEBUG", "maybe"),
        ("API_URL", "not a url"),
        ("API_URL", "localhost:8000"),
        ("API_URL", "http://[broken"),
        ("SESSION_SIGNER", ""),
    ],
)
def test_type_mismatches(key, value):
    report = check_env_contract(EXAMPLE, dict(VALID, **{key: value}))
    assert [(issue.kind, issue.key) for issue in report.issues] == [(TYPE_MISMATCH, key)]


@pytest.mark.parametrize("value", ["0", "-12", "+7", " 42 "])
def test_int_accepts_signed_integers(value):
    assert check_env_contract(EXAMPLE, dict(VALID, PORT=value)).ok


@pytest.mark.parametrize("value", ["TRUE", "False", "1", "0", "on", "OFF", "no"])
def test_bool_accepts_common_spellings(value):
    assert check_env_contract(EXAMPLE, dict(VALID, DEBUG=value)).ok


def test_type_mismatch_message_shows_non_sensitive_value():
    report = check_env_contract(EXAMPLE, dict(VALID, PORT="eighty"))
    assert report.issues[0].message == "PORT has invalid int value 'eighty': expected an integer"


def test_issues_are_sorted_by_kind_then_key_and_deterministic():
    candidate = {"EXTRA_B": "1", "PORT": "x", "EXTRA_A": "2", "DEBUG": "?"}
    first = check_env_contract(EXAMPLE, candidate)
    second = check_env_contract(EXAMPLE, dict(reversed(list(candidate.items()))))
    assert first == second
    assert [(issue.kind, issue.key) for issue in first.issues] == [
        (MISSING, "DB_PASSWORD"),
        (MISSING, "SESSION_SIGNER"),
        (EXTRA, "EXTRA_A"),
        (EXTRA, "EXTRA_B"),
        (TYPE_MISMATCH, "DEBUG"),
        (TYPE_MISMATCH, "PORT"),
    ]
    assert first.format().splitlines()[0] == "missing: DB_PASSWORD is required but not set"


def test_accepts_parsed_specs():
    specs = parse_env_example(EXAMPLE)
    assert check_env_contract(specs, VALID) == check_env_contract(EXAMPLE, VALID)


def test_report_is_frozen():
    report = check_env_contract(EXAMPLE, VALID)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.issues = ()  # type: ignore[misc]


# --- masking -------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["DB_PASSWORD", "API_TOKEN", "AWS_SECRET_ACCESS_KEY", "STRIPE_API_KEY", "SENTRY_DSN", "auth_header"],
)
def test_sensitive_names(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "PASSAGE", "MONKEY", "AUTHOR", "TOKENIZER_MODE"])
def test_non_sensitive_names(name):
    assert not is_sensitive_name(name)


def test_mask_value():
    secret_spec = EnvVarSpec("SIGNER", "", "secret", True)
    assert mask_value("SIGNER", "hunter2", secret_spec) == MASK
    assert mask_value("DB_PASSWORD", "hunter2") == MASK
    assert mask_value("PORT", "8080") == "8080"


def test_sensitive_named_value_is_masked_everywhere():
    raw = "s3cr3t-" + "value" * 3
    example = "DB_PASSWORD=x # type: int\nAPI_TOKEN= # type: url\nPORT=1 # type: int\n"
    candidate = {"DB_PASSWORD": raw, "API_TOKEN": raw, "PORT": raw, "UNKNOWN_SECRET": raw}
    report = check_env_contract(example, candidate)
    output = report.format() + repr(report) + "".join(str(issue) for issue in report.issues)
    port_issue = next(issue for issue in report.issues if issue.key == "PORT")
    assert raw in port_issue.message  # non-sensitive values stay readable
    sensitive_text = output.replace(port_issue.message, "").replace(repr(port_issue), "")
    assert raw not in sensitive_text
    assert sensitive_text.count(MASK) >= 2
    assert {issue.key for issue in report.by_kind(TYPE_MISMATCH)} == {"DB_PASSWORD", "API_TOKEN", "PORT"}
    assert [issue.key for issue in report.by_kind(EXTRA)] == ["UNKNOWN_SECRET"]


def test_secret_annotated_mismatch_shows_mask():
    report = check_env_contract("SIGNER= # type: secret\n", {"SIGNER": ""})
    assert report.issues[0].message == (
        f"SIGNER has invalid secret value {MASK!r}: expected a non-empty secret"
    )


def test_secret_annotated_value_is_masked_regardless_of_name():
    spec = parse_env_example("SIGNER= # type: secret\n")["SIGNER"]
    assert not is_sensitive_name("SIGNER")
    assert spec.sensitive
    assert mask_value("SIGNER", "hunter2", spec) == MASK


def test_spec_repr_masks_sensitive_defaults():
    specs = parse_env_example('SIGNER="hunter2" # type: secret\nDB_PASSWORD=hunter2\nNAME=demo\n')
    assert "hunter2" not in repr(specs)
    assert repr(specs["NAME"]) == "EnvVarSpec(name='NAME', default='demo', type='str', required=False)"
    assert MASK in repr(specs["SIGNER"])
