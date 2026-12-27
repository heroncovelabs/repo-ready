import textwrap

import pytest

from repo_ready.env_contract_checker_d27o9b_130 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    Diagnostic,
    EnvEntry,
    check_env_contract,
    format_diagnostics,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = textwrap.dedent(
    """\
    # Service configuration
    PORT=8080            # type: int
    export DEBUG="false" # type: bool, optional
    SITE_URL='https://example.com'  # type: url
    GREETING="hello # not a comment"
    API_TOKEN=           # type: secret
    DB_PASSWORD=changeme
    """
)

VALID = {
    "PORT": "8080",
    "DEBUG": "true",
    "SITE_URL": "https://example.org/app",
    "GREETING": "hi",
    "API_TOKEN": "hunter2",
    "DB_PASSWORD": "hunter2",
}


def kinds_and_keys(diagnostics):
    return [(item.kind, item.key) for item in diagnostics]


# Parsing


def test_parse_reads_types_quotes_comments_and_optional_marker():
    entries = parse_env_example(EXAMPLE)
    assert list(entries) == ["PORT", "DEBUG", "SITE_URL", "GREETING", "API_TOKEN", "DB_PASSWORD"]
    assert entries["PORT"] == EnvEntry("PORT", "8080", "int", True, 2)
    assert entries["DEBUG"] == EnvEntry("DEBUG", "false", "bool", False, 3)
    assert entries["SITE_URL"] == EnvEntry("SITE_URL", "https://example.com", "url", True, 4)
    assert entries["GREETING"] == EnvEntry("GREETING", "hello # not a comment", "str", True, 5)
    assert entries["API_TOKEN"] == EnvEntry("API_TOKEN", "", "secret", True, 6)
    assert entries["DB_PASSWORD"].type == "str"


def test_parse_handles_escapes_hash_in_bare_value_and_empty_input():
    entries = parse_env_example('QUOTED="say \\"hi\\""\nCOLOR=#fff\nTAG=a#b # type: str\n')
    assert entries["QUOTED"].default == 'say "hi"'
    assert entries["COLOR"].default == ""
    assert entries["TAG"].default == "a#b"
    assert parse_env_example("\n# only comments\n\n") == {}


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOT A LINE\n", "line 1: expected KEY=value"),
        ("1BAD=x\n", "line 1: expected KEY=value"),
        ("A=1\nA=2\n", "line 2: duplicate key 'A'"),
        ("A=1 # type: float\n", "unknown type 'float'"),
        ('A="open\n', "line 1: unterminated quoted value"),
        ('A="x" y\n', "line 1: unexpected text after quoted value"),
    ],
)
def test_parse_rejects_malformed_input(text, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_env_example(text)


def test_parse_errors_do_not_leak_values():
    with pytest.raises(ValueError) as excinfo:
        parse_env_example('SECRET_KEY="hunter2\n')
    assert "hunter2" not in str(excinfo.value)


# Validation


def test_valid_config_has_no_diagnostics():
    assert check_env_contract(EXAMPLE, VALID) == []
    assert format_diagnostics([]) == "ok"


def test_optional_key_may_be_absent():
    candidate = dict(VALID)
    del candidate["DEBUG"]
    assert check_env_contract(EXAMPLE, candidate) == []


def test_accepts_parsed_contract():
    assert check_env_contract(parse_env_example(EXAMPLE), VALID) == []


def test_missing_required_keys_are_reported():
    candidate = {key: value for key, value in VALID.items() if key not in {"PORT", "API_TOKEN"}}
    assert check_env_contract(EXAMPLE, candidate) == [
        Diagnostic(MISSING_KEY, "API_TOKEN", "API_TOKEN: required key is missing"),
        Diagnostic(MISSING_KEY, "PORT", "PORT: required key is missing"),
    ]


def test_extra_undocumented_keys_are_reported():
    candidate = dict(VALID, ZETA="1", ALPHA="2")
    assert kinds_and_keys(check_env_contract(EXAMPLE, candidate)) == [
        (EXTRA_KEY, "ALPHA"),
        (EXTRA_KEY, "ZETA"),
    ]


@pytest.mark.parametrize(
    "key, value",
    [
        ("PORT", "80a"),
        ("PORT", ""),
        ("DEBUG", "maybe"),
        ("SITE_URL", "example.com"),
        ("SITE_URL", "https://"),
    ],
)
def test_type_mismatches_are_reported(key, value):
    diagnostics = check_env_contract(EXAMPLE, dict(VALID, **{key: value}))
    assert kinds_and_keys(diagnostics) == [(TYPE_MISMATCH, key)]
    assert repr(value) in diagnostics[0].message


@pytest.mark.parametrize("value", ["-3", "+42", " 7 "])
def test_int_accepts_signed_and_padded_values(value):
    assert check_env_contract("N=1 # type: int\n", {"N": value}) == []


@pytest.mark.parametrize("value", ["TRUE", "no", "On", "0"])
def test_bool_accepts_common_spellings(value):
    assert check_env_contract("B=1 # type: bool\n", {"B": value}) == []


def test_diagnostics_are_sorted_by_kind_then_key():
    candidate = dict(VALID, PORT="x", EXTRA="1")
    del candidate["SITE_URL"]
    assert kinds_and_keys(check_env_contract(EXAMPLE, candidate)) == [
        (MISSING_KEY, "SITE_URL"),
        (EXTRA_KEY, "EXTRA"),
        (TYPE_MISMATCH, "PORT"),
    ]


def test_check_is_deterministic_regardless_of_candidate_order():
    candidate = dict(VALID, PORT="x", B_EXTRA="1", A_EXTRA="2")
    reordered = dict(reversed(list(candidate.items())))
    assert check_env_contract(EXAMPLE, candidate) == check_env_contract(EXAMPLE, reordered)


def test_non_string_candidate_values_raise():
    with pytest.raises(TypeError):
        check_env_contract(EXAMPLE, dict(VALID, PORT=8080))


# Masking


@pytest.mark.parametrize(
    "name", ["DB_PASSWORD", "api_key", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "SESSION_SALT"]
)
def test_sensitive_names_are_detected(name):
    assert is_sensitive(name)


@pytest.mark.parametrize("name", ["PORT", "DEBUG", "SITE_URL"])
def test_plain_names_are_not_sensitive(name):
    assert not is_sensitive(name)


def test_sensitive_named_value_is_masked_in_type_mismatch():
    raw = "hunter2-" + "s3cr3t"
    diagnostics = check_env_contract("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": raw})
    assert kinds_and_keys(diagnostics) == [(TYPE_MISMATCH, "DB_PASSWORD")]
    assert MASK in diagnostics[0].message
    assert raw not in format_diagnostics(diagnostics)


def test_secret_annotation_marks_plain_names_sensitive():
    assert EnvEntry("SIGNING", "", "secret").sensitive
    assert not EnvEntry("SIGNING", "", "int").sensitive


def test_secret_annotated_value_is_masked_where_it_leaks_into_other_values():
    raw = "hunter2"
    contract = "SIGNING= # type: secret\nCALLBACK= # type: url\n"
    candidate = {"SIGNING": raw, "CALLBACK": f"callback?sig={raw}"}
    diagnostics = check_env_contract(contract, candidate)
    assert kinds_and_keys(diagnostics) == [(TYPE_MISMATCH, "CALLBACK")]
    assert diagnostics[0].message == f"CALLBACK: expected url, got 'callback?sig={MASK}'"


def test_extra_sensitive_key_value_is_masked_in_other_values():
    raw = "hunter2"
    diagnostics = check_env_contract("PORT=1 # type: int\n", {"PORT": raw, "MY_TOKEN": raw})
    assert kinds_and_keys(diagnostics) == [(EXTRA_KEY, "MY_TOKEN"), (TYPE_MISMATCH, "PORT")]
    assert raw not in format_diagnostics(diagnostics)


def test_plain_value_is_echoed_for_context():
    diagnostics = check_env_contract("PORT=1 # type: int\n", {"PORT": "eighty"})
    assert format_diagnostics(diagnostics) == "type_mismatch: PORT: expected int, got 'eighty'"


def test_url_password_is_masked_in_non_sensitive_value():
    raw = "postgres://user:hunter2@db:5432/app"
    diagnostics = check_env_contract("DATABASE_PORT=1 # type: int\n", {"DATABASE_PORT": raw})
    message = format_diagnostics(diagnostics)
    assert "hunter2" not in message
    assert f"user:{MASK}@db" in message


def test_no_raw_sensitive_value_appears_in_any_diagnostic():
    raw = "hunter2-" + "Zq9"
    candidate = {
        "PORT": raw,
        "DB_PASSWORD": raw,
        "API_TOKEN": raw,
        "UNDOCUMENTED_SECRET": raw,
        "STRIPE_API_KEY": raw,
    }
    contract = EXAMPLE + "STRIPE_API_KEY= # type: int\n"
    diagnostics = check_env_contract(contract, candidate)
    rendered = format_diagnostics(diagnostics)
    assert (TYPE_MISMATCH, "STRIPE_API_KEY") in kinds_and_keys(diagnostics)
    assert (EXTRA_KEY, "UNDOCUMENTED_SECRET") in kinds_and_keys(diagnostics)
    assert (TYPE_MISMATCH, "PORT") in kinds_and_keys(diagnostics)
    assert raw not in rendered
    assert MASK in rendered
