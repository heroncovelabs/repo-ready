from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_m23_c00 import (
    MASK,
    EnvContractError,
    EnvVar,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=repo-ready
export PORT=8080 # type: int
DEBUG="false" # type: bool
DATABASE_URL= # type: url
API_TOKEN=
SECRET_NOTE=placeholder # type: secret
GREETING='hello # world'
QUOTED="a=b"
"""

VALID = {
    "APP_NAME": "repo-ready",
    "PORT": "9000",
    "DEBUG": "yes",
    "DATABASE_URL": "postgres://db.internal/app",
    "API_TOKEN": "tok-live-123",
    "SECRET_NOTE": "hunter2",
    "GREETING": "hi",
    "QUOTED": "a=b",
}


# --- parsing (C1) -----------------------------------------------------------

def test_parse_reads_keys_comments_and_export_prefix():
    specs = parse_env_example(EXAMPLE)
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "API_TOKEN",
        "SECRET_NOTE",
        "GREETING",
        "QUOTED",
    ]
    assert specs["PORT"].default == "8080"
    assert specs["PORT"].type == "int"


def test_parse_strips_double_and_single_quotes_keeping_hash_inside():
    specs = parse_env_example(EXAMPLE)
    assert specs["DEBUG"].default == "false"
    assert specs["GREETING"].default == "hello # world"
    assert specs["QUOTED"].default == "a=b"


def test_parse_reads_all_type_annotations_case_insensitively():
    text = "A=1 # type: INT\nB=x # type: Bool\nC=http://x # type: url\nD= # type: secret\nE=plain\n"
    specs = parse_env_example(text)
    assert specs["A"].type == "int"
    assert specs["B"].type == "bool"
    assert specs["C"].type == "url"
    assert specs["D"].type == "secret"
    assert specs["E"].type is None


def test_parse_required_means_empty_example_value():
    specs = parse_env_example(EXAMPLE)
    assert specs["API_TOKEN"].required is True
    assert specs["DATABASE_URL"].required is True
    assert specs["PORT"].required is False


def test_parse_ignores_comments_blank_and_invalid_lines():
    text = "# comment\n\n   # indented comment\nnot an assignment\n1BAD=x\nOK=1\n"
    assert list(parse_env_example(text)) == ["OK"]


def test_parse_repeated_key_keeps_last_definition():
    specs = parse_env_example("A=1\nA=2 # type: int\n")
    assert specs["A"].default == "2"
    assert specs["A"].type == "int"


def test_parse_hash_without_leading_space_is_part_of_value():
    assert parse_env_example("A=abc#def\n")["A"].default == "abc#def"


def test_parse_value_starting_with_hash_is_a_comment():
    spec = parse_env_example("A=# just a note\n")["A"]
    assert spec.default == ""
    assert spec.required is True


def test_parse_empty_text_gives_empty_contract():
    assert parse_env_example("") == {}


def test_parse_unterminated_quote_raises():
    with pytest.raises(EnvContractError, match="line 2: unterminated quoted value"):
        parse_env_example("A=1\nB=\"open\n")


def test_parse_unknown_annotation_raises():
    with pytest.raises(EnvContractError, match="unknown type annotation 'str'"):
        parse_env_example("A=1 # type: str\n")


def test_env_contract_error_is_value_error():
    assert issubclass(EnvContractError, ValueError)


# --- valid configs (C2) ------------------------------------------------------

def test_valid_config_has_no_diagnostics():
    report = check_env_contract(EXAMPLE, VALID)
    assert report.ok
    assert report.missing == ()
    assert report.extra == ()
    assert report.type_errors == ()
    assert report.diagnostics() == []


def test_optional_keys_may_be_omitted_or_empty():
    candidate = {"API_TOKEN": "x", "DATABASE_URL": "postgres://h/d", "PORT": ""}
    report = check_env_contract(EXAMPLE, candidate)
    assert report.ok, report.diagnostics()


def test_none_optional_value_is_accepted():
    specs = parse_env_example("PORT=8080 # type: int\n")
    assert validate_env(specs, {"PORT": None}).ok


def test_empty_contract_accepts_empty_candidate():
    assert validate_env({}, {}).ok


def test_int_accepts_signs_and_rejects_floats():
    specs = parse_env_example("N=1 # type: int\n")
    assert validate_env(specs, {"N": "-42"}).ok
    assert validate_env(specs, {"N": "+7"}).ok
    assert not validate_env(specs, {"N": "1.5"}).ok


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"])
def test_bool_accepts_known_words(value):
    specs = parse_env_example("B=false # type: bool\n")
    assert validate_env(specs, {"B": value}).ok


@pytest.mark.parametrize("value", ["maybe", "2", " true", "t"])
def test_bool_rejects_unknown_words(value):
    specs = parse_env_example("B=false # type: bool\n")
    report = validate_env(specs, {"B": value})
    assert [m.key for m in report.type_errors] == ["B"]


@pytest.mark.parametrize("value", ["https://example.com", "postgres://db/x", "http://h:80/p"])
def test_url_accepts_scheme_and_host(value):
    specs = parse_env_example("U=https://a.b # type: url\n")
    assert validate_env(specs, {"U": value}).ok


@pytest.mark.parametrize("value", ["example.com", "http:/missing-host", "://nohost", "just text"])
def test_url_rejects_missing_scheme_or_host(value):
    specs = parse_env_example("U=https://a.b # type: url\n")
    assert not validate_env(specs, {"U": value}).ok


# --- missing / extra keys (C2) ----------------------------------------------

def test_missing_required_keys_are_reported_in_contract_order():
    candidate = {k: v for k, v in VALID.items() if k not in ("API_TOKEN", "DATABASE_URL")}
    report = check_env_contract(EXAMPLE, candidate)
    assert report.missing == ("DATABASE_URL", "API_TOKEN")
    assert "missing required key: DATABASE_URL" in report.diagnostics()
    assert not report.ok


def test_empty_or_none_required_value_counts_as_missing():
    candidate = dict(VALID, API_TOKEN="", DATABASE_URL=None)
    report = check_env_contract(EXAMPLE, candidate)
    assert report.missing == ("DATABASE_URL", "API_TOKEN")


def test_extra_undocumented_keys_are_sorted():
    candidate = dict(VALID, ZETA="1", ALPHA="2")
    report = check_env_contract(EXAMPLE, candidate)
    assert report.extra == ("ALPHA", "ZETA")
    lines = report.diagnostics()
    assert lines[:2] == ["extra undocumented key: ALPHA", "extra undocumented key: ZETA"]


def test_extra_sensitive_key_name_is_listed_without_value():
    candidate = dict(VALID, NEW_API_KEY="raw-extra-value")
    report = check_env_contract(EXAMPLE, candidate)
    assert report.extra == ("NEW_API_KEY",)
    assert all("raw-extra-value" not in line for line in report.diagnostics())


def test_missing_and_extra_together():
    report = validate_env(parse_env_example("A=\n"), {"B": "1"})
    assert report.missing == ("A",)
    assert report.extra == ("B",)
    assert len(report.diagnostics()) == 2


# --- type errors (C2) --------------------------------------------------------

def test_type_mismatch_reports_key_and_expected_type():
    candidate = dict(VALID, PORT="eighty")
    report = check_env_contract(EXAMPLE, candidate)
    assert len(report.type_errors) == 1
    mismatch = report.type_errors[0]
    assert mismatch.key == "PORT"
    assert mismatch.expected == "int"
    assert mismatch.shown == "'eighty'"
    assert str(mismatch) == "type mismatch for PORT: expected int, got 'eighty'"
    assert not report.ok


def test_untyped_keys_accept_any_string():
    specs = parse_env_example("NAME=x\n")
    assert validate_env(specs, {"NAME": "anything at all"}).ok


def test_non_string_candidate_values_are_compared_as_text():
    specs = parse_env_example("PORT=1 # type: int\nON=1 # type: bool\n")
    report = validate_env(specs, {"PORT": 8080, "ON": 2})
    assert [m.key for m in report.type_errors] == ["ON"]
    assert validate_env(specs, {"PORT": 8080, "ON": True}).ok


# --- secret masking (C3) -----------------------------------------------------

def test_sensitive_named_int_value_is_masked_on_type_error_path():
    # secret-annotated keys never fail type checks, so use a sensitive name
    specs = parse_env_example("SECRET_PORT=1 # type: int\n")
    report = validate_env(specs, {"SECRET_PORT": "raw-secret-value"})
    assert report.type_errors[0].shown == MASK
    assert all("raw-secret-value" not in line for line in report.diagnostics())


def test_sensitive_name_value_never_appears_in_diagnostics():
    specs = parse_env_example("DB_PASSWORD=\nAPI_TOKEN=\nPLAIN=\n")
    candidate = {"DB_PASSWORD": "pw-raw-1", "API_TOKEN": "tok-raw-2", "PLAIN": "ok"}
    report = validate_env(specs, dict(candidate, EXTRA_SECRET="ex-raw-3"))
    rendered = "\n".join(report.diagnostics())
    for raw in ("pw-raw-1", "tok-raw-2", "ex-raw-3"):
        assert raw not in rendered
    assert report.ok is False  # extra key is reported, not the value


def test_secret_type_with_mismatch_free_value_has_no_error_and_no_leak():
    specs = parse_env_example("SHARED=x # type: secret\n")
    report = validate_env(specs, {"SHARED": "top-secret-raw"})
    assert report.ok
    assert report.diagnostics() == []


def test_mask_value_hides_secret_and_sensitive_keys():
    assert mask_value(EnvVar("X", "", "secret", True), "raw") == MASK
    assert mask_value(EnvVar("AUTH_TOKEN", "", None, True), "raw") == MASK
    assert mask_value(EnvVar("NAME", "", None, True), "shown") == "'shown'"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("API_KEY", True),
        ("db_password", True),
        ("CLIENT_SECRET_VALUE", True),
        ("PRIVATE_URL", True),
        ("MONKEY", False),
        ("PORT", False),
        ("", False),
    ],
)
def test_is_sensitive_name(name, expected):
    assert is_sensitive_name(name) is expected


def test_mismatch_on_sensitive_name_is_masked():
    specs = parse_env_example("DB_TOKEN_PORT=1 # type: int\nPLAIN_PORT=1 # type: int\n")
    report = validate_env(specs, {"DB_TOKEN_PORT": "leaky", "PLAIN_PORT": "leaky"})
    shown = {m.key: m.shown for m in report.type_errors}
    assert shown == {"DB_TOKEN_PORT": MASK, "PLAIN_PORT": "'leaky'"}


# --- report object -----------------------------------------------------------

def test_report_diagnostics_order_and_content():
    specs = parse_env_example("A=\nN=1 # type: int\n")
    report = validate_env(specs, {"N": "x", "Z": "1"})
    assert report.diagnostics() == [
        "missing required key: A",
        "extra undocumented key: Z",
        "type mismatch for N: expected int, got 'x'",
    ]
