import textwrap

import pytest

from repo_ready.env_contract_checker_d27o9b_154 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    EnvEntry,
    check_env_contract,
    is_sensitive_name,
    load_env_example,
    mask_value,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Application settings
    export APP_NAME="demo app"
    PORT=8000  # type: int
    DEBUG=false # type: bool
    BASE_URL='https://example.test' # type: url
    SIGNING_MATERIAL= # type: secret
    DB_PASSWORD=changeme
    LOG_LEVEL=info # optional
    """
)

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "BASE_URL": "https://service.test/api",
    "SIGNING_MATERIAL": "hunter2",
    "DB_PASSWORD": "swordfish",
}


@pytest.fixture
def spec():
    return parse_env_example(EXAMPLE)


# --- parsing ---------------------------------------------------------------


def test_parse_reads_keys_types_and_defaults(spec):
    assert list(spec) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "BASE_URL",
        "SIGNING_MATERIAL",
        "DB_PASSWORD",
        "LOG_LEVEL",
    ]
    assert spec["APP_NAME"] == EnvEntry("APP_NAME", "str", True, 2, "demo app")
    assert spec["PORT"].type == "int"
    assert spec["PORT"].default == "8000"
    assert spec["DEBUG"].type == "bool"
    assert spec["BASE_URL"].type == "url"
    assert spec["BASE_URL"].default == "https://example.test"
    assert spec["SIGNING_MATERIAL"].type == "secret"
    assert spec["SIGNING_MATERIAL"].default == ""
    assert spec["DB_PASSWORD"].type == "str"
    assert spec["LOG_LEVEL"].required is False
    assert all(entry.required for key, entry in spec.items() if key != "LOG_LEVEL")


def test_parse_quoted_values_keep_hashes_and_escapes():
    spec = parse_env_example(
        'A="x # not a comment" # type: str\n'
        "B='single # literal \\n'\n"
        'C="line\\nbreak \\"q\\""\n'
        "D=plain#hash\n"
        "E = spaced # type: INT\n"
    )
    assert spec["A"].default == "x # not a comment"
    assert spec["B"].default == "single # literal \\n"
    assert spec["C"].default == 'line\nbreak "q"'
    assert spec["D"].default == "plain#hash"
    assert spec["E"].default == "spaced"
    assert spec["E"].type == "int"


def test_parse_skips_blank_and_comment_lines():
    assert parse_env_example("\n   \n# FOO=bar\n  # comment\n") == {}


def test_parse_optional_combined_with_type():
    entry = parse_env_example("WORKERS=4 # type: int, optional\n")["WORKERS"]
    assert entry.type == "int"
    assert entry.required is False


@pytest.mark.parametrize(
    "text, message",
    [
        ("NOT A DECLARATION\n", "line 1: expected KEY=value"),
        ('A="unterminated\n', "line 1: unterminated quoted value"),
        ('A="x" trailing\n', "line 1: unexpected text after quoted value"),
        ("A=1 # type: float\n", "line 1: unknown type 'float' for A"),
        ("A=1\nA=2\n", "line 2: duplicate key A"),
    ],
)
def test_parse_rejects_malformed_input(text, message):
    with pytest.raises(ValueError, match=message):
        parse_env_example(text)


def test_load_env_example_reads_file(tmp_path):
    path = tmp_path / ".env.example"
    path.write_text(EXAMPLE, encoding="utf-8")
    assert load_env_example(path) == parse_env_example(EXAMPLE)


def test_entry_repr_hides_default():
    entry = parse_env_example("TOKEN=hunter2\n")["TOKEN"]
    assert "hunter2" not in repr(entry)


# --- validation ------------------------------------------------------------


def test_valid_config_passes(spec):
    report = check_env_contract(spec, VALID)
    assert report.ok
    assert report.findings == ()
    assert report.format() == "env contract OK"


def test_optional_key_may_be_present_or_absent(spec):
    assert check_env_contract(spec, {**VALID, "LOG_LEVEL": "debug"}).ok


def test_missing_required_keys(spec):
    candidate = {key: value for key, value in VALID.items() if key not in {"PORT", "APP_NAME"}}
    report = check_env_contract(spec, candidate)
    assert report.of_kind(MISSING) == ("APP_NAME", "PORT")
    assert report.findings[0].message == "APP_NAME is required but not set"


def test_extra_undocumented_keys(spec):
    report = check_env_contract(spec, {**VALID, "ZETA": "1", "ALPHA": "two"})
    assert report.of_kind(EXTRA) == ("ALPHA", "ZETA")
    assert report.findings[0].message == "ALPHA='two' is not documented in .env.example"


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "eighty"),
        ("PORT", "8.5"),
        ("PORT", ""),
        ("DEBUG", "maybe"),
        ("BASE_URL", "not a url"),
        ("BASE_URL", "https://"),
        ("BASE_URL", "https://[::1"),
        ("SIGNING_MATERIAL", ""),
    ],
)
def test_type_mismatches(spec, key, value):
    report = check_env_contract(spec, {**VALID, key: value})
    assert report.of_kind(TYPE_MISMATCH) == (key,)
    assert len(report.findings) == 1


@pytest.mark.parametrize(
    "key, value",
    [("PORT", "-3"), ("PORT", "+42"), ("DEBUG", "YES"), ("DEBUG", "0"), ("BASE_URL", "postgres://db:5432/app")],
)
def test_accepted_typed_values(spec, key, value):
    assert check_env_contract(spec, {**VALID, key: value}).ok


def test_type_mismatch_message_shows_non_sensitive_value(spec):
    report = check_env_contract(spec, {**VALID, "PORT": "eighty"})
    assert report.findings[0].message == "PORT='eighty' is not a valid int"


def test_findings_are_sorted_and_input_order_independent(spec):
    candidate = {**VALID, "PORT": "x", "EXTRA_B": "1", "EXTRA_A": "1"}
    del candidate["APP_NAME"]
    forward = check_env_contract(spec, candidate)
    backward = check_env_contract(dict(reversed(spec.items())), dict(reversed(candidate.items())))
    assert forward == backward
    assert [(f.kind, f.key) for f in forward.findings] == [
        (MISSING, "APP_NAME"),
        (EXTRA, "EXTRA_A"),
        (EXTRA, "EXTRA_B"),
        (TYPE_MISMATCH, "PORT"),
    ]
    assert forward.format().splitlines()[-1] == "env contract violated: 4 finding(s)"


def test_non_string_candidate_value_rejected(spec):
    with pytest.raises(TypeError, match="value of PORT must be a string"):
        check_env_contract(spec, {**VALID, "PORT": 8080})


# --- masking ---------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    ["DB_PASSWORD", "API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SESSION_COOKIE", "auth_header"],
)
def test_sensitive_names(key):
    assert is_sensitive_name(key)


@pytest.mark.parametrize("key", ["PORT", "MONKEY", "TOKENIZER_MODEL", "AUTHOR"])
def test_non_sensitive_names(key):
    assert not is_sensitive_name(key)


def test_secret_annotated_value_is_masked():
    entry = parse_env_example("SIGNER=x # type: secret\n")["SIGNER"]
    assert entry.sensitive
    assert mask_value("SIGNER", "hunter2", entry) == MASK
    report = check_env_contract({"SIGNER": entry}, {"SIGNER": ""})
    assert report.findings[0].message == f"SIGNER={MASK} is not a valid secret"


def test_sensitive_named_value_is_masked_in_type_mismatch():
    raw = "s3cr3t-" + "value" * 3
    spec = parse_env_example("DB_PASSWORD_LEN=8 # type: int\n")
    report = check_env_contract(spec, {"DB_PASSWORD_LEN": raw})
    assert report.findings[0].message == f"DB_PASSWORD_LEN={MASK} is not a valid int"
    assert raw not in report.format()
    assert raw not in repr(report)


def test_sensitive_extra_keys_are_masked(spec):
    raw = "ghp_" + "x1y2" * 9
    report = check_env_contract(spec, {**VALID, "GITHUB_TOKEN": raw, "UNRELATED": "visible"})
    text = report.format()
    assert raw not in text
    assert f"GITHUB_TOKEN={MASK}" in text
    assert "UNRELATED='visible'" in text


def test_raw_values_never_appear_for_sensitive_keys():
    secret_values = {
        "SIGNING_MATERIAL": "hunter2",
        "DB_PASSWORD": "swordfish",
        "STRIPE_API_KEY": "sk_" + "test_" + "abc123" * 4,
        "PRIVATE_KEY_PEM": "-----BEGIN " + "KEY-----",
    }
    spec = parse_env_example("PORT=1 # type: int\nSIGNING_MATERIAL= # type: secret\nDB_PASSWORD=\n")
    report = check_env_contract(spec, {"PORT": "nope", **secret_values})
    rendered = report.format() + repr(report) + "".join(f.message for f in report.findings)
    for value in secret_values.values():
        assert value not in rendered
    assert "PORT='nope'" in rendered


def test_url_password_is_masked():
    raw = "hunter2"
    shown = mask_value("CALLBACK", f"ftp://user:{raw}@host.test/x")
    assert raw not in shown
    assert shown == f"'ftp://user:{MASK}@host.test/x'"


def test_url_password_masked_in_extra_finding(spec):
    report = check_env_contract(spec, {**VALID, "UPSTREAM_URL": "https://bob:hunter2@up.test"})
    assert "hunter2" not in report.format()
    assert "bob" in report.format()
