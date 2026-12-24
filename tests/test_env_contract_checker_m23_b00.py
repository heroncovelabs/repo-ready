"""Unit tests for repo_ready.env_contract_checker_m23_b00."""

from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    MASK,
    ContractReport,
    EnvContractError,
    EnvSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    validate_candidate,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo  # trailing comment
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
export REGION="eu-west-1"
GREETING='hello # not a comment'
"""


def test_parse_handles_comments_quotes_and_annotations():
    specs = parse_env_example(TEMPLATE)
    assert list(specs) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "DATABASE_URL",
        "API_TOKEN",
        "REGION",
        "GREETING",
    ]
    assert specs["APP_NAME"] == EnvSpec("APP_NAME", "demo", False, None, False)
    assert specs["PORT"] == EnvSpec("PORT", "8080", False, "int", False)
    assert specs["DEBUG"].type == "bool"
    assert specs["DATABASE_URL"] == EnvSpec("DATABASE_URL", "", True, "url", False)
    assert specs["API_TOKEN"].secret is True
    assert specs["REGION"].default == "eu-west-1"
    assert specs["GREETING"].default == "hello # not a comment"


def test_parse_accepts_bom_empty_text_and_uppercase_annotation():
    assert parse_env_example("\ufeffA=1\n") == {"A": EnvSpec("A", "1", False, None, False)}
    assert parse_env_example("") == {}
    assert parse_env_example("# only comments\n\n") == {}
    specs = parse_env_example("PORT= # TYPE: INT")
    assert specs["PORT"].type == "int"


def test_parse_value_starting_with_hash_is_empty_required():
    spec = parse_env_example("KEY= # type: int")["KEY"]
    assert spec.default == ""
    assert spec.required is True
    assert spec.type == "int"


def test_parse_empty_quoted_value_is_required():
    assert parse_env_example('A=""')["A"].required is True
    assert parse_env_example("A=''")["A"].required is True


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("just words\n", "line 1: not a KEY=value assignment"),
        ("A=1\nB\n", "line 2: not a KEY=value assignment"),
        ('A="open\n', "line 1: unterminated quoted value"),
        ('A="x" trailing\n', "line 1: unexpected text after quoted value"),
        ("A=1 # type: float\n", "line 1: unknown type annotation 'float'"),
        ("A=1\nA=2\n", "line 2: duplicate key A"),
    ],
)
def test_parse_rejects_malformed_templates(text, fragment):
    with pytest.raises(EnvContractError, match=fragment):
        parse_env_example(text)


def test_parse_error_does_not_echo_value():
    with pytest.raises(EnvContractError) as info:
        parse_env_example("API_TOKEN=supersecret\nbad line supersecret\n")
    assert "supersecret" not in str(info.value)


def test_env_contract_error_is_value_error():
    assert issubclass(EnvContractError, ValueError)


def test_valid_candidate_produces_ok_report():
    candidate = {
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://db.local/app",
        "API_TOKEN": "tok-123",
    }
    report = check_env_contract(TEMPLATE, candidate)
    assert report == ContractReport(missing=(), extra=(), type_errors=())
    assert report.ok is True


def test_optional_keys_may_be_absent():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x.io", "API_TOKEN": "t"})
    assert report.ok is True


def test_missing_required_keys_reported_in_template_order():
    report = check_env_contract(TEMPLATE, {"PORT": "1"})
    assert report.missing == ("DATABASE_URL", "API_TOKEN")
    assert report.ok is False


def test_empty_required_value_counts_as_missing():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "", "API_TOKEN": "t"})
    assert report.missing == ("DATABASE_URL",)


def test_empty_optional_value_is_treated_as_unset():
    report = check_env_contract(TEMPLATE, {"PORT": "", "DATABASE_URL": "https://a.b", "API_TOKEN": "t"})
    assert report.ok is True


def test_extra_undocumented_keys_sorted():
    candidate = {"DATABASE_URL": "https://a.b", "API_TOKEN": "t", "ZETA": "1", "ALPHA": "2"}
    report = check_env_contract(TEMPLATE, candidate)
    assert report.extra == ("ALPHA", "ZETA")
    assert report.missing == ()
    assert report.ok is False


def test_validate_candidate_accepts_parsed_specs_and_empty_candidate():
    specs = parse_env_example("A=\nB=x\n")
    report = validate_candidate(specs, {})
    assert report.missing == ("A",)
    assert report.extra == ()
    assert validate_candidate({}, {}).ok is True


@pytest.mark.parametrize("value", ["8080", "-1", "+7", "0"])
def test_int_accepts_integers(value):
    assert check_env_contract("PORT= # type: int", {"PORT": value}).ok is True


@pytest.mark.parametrize("value", ["80.5", "abc", "1e3", " 4", "4 "])
def test_int_rejects_non_integers(value):
    report = check_env_contract("PORT= # type: int", {"PORT": value})
    assert report.type_errors == ("PORT: expected int, got '%s'" % value,)


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "yes", "no", "On", "off"])
def test_bool_accepts_common_spellings(value):
    assert check_env_contract("F= # type: bool", {"F": value}).ok is True


def test_bool_rejects_other_values():
    report = check_env_contract("F= # type: bool", {"F": "maybe"})
    assert report.type_errors == ("F: expected bool, got 'maybe'",)


@pytest.mark.parametrize(
    "value",
    ["https://example.com", "http://localhost:8000/path", "postgres://u@h/db", "redis://r:6379/0"],
)
def test_url_accepts_scheme_and_host(value):
    assert check_env_contract("U= # type: url", {"U": value}).ok is True


@pytest.mark.parametrize(
    "value",
    ["example.com", "https://", "://nohost", "https://exa mple.com", "1http://x.y", "http://[bad"],
)
def test_url_rejects_invalid_urls(value):
    report = check_env_contract("U= # type: url", {"U": value})
    assert report.type_errors == ("U: expected url, got '%s'" % value,)


def test_secret_type_accepts_any_non_empty_value():
    assert check_env_contract("S= # type: secret", {"S": "anything goes"}).ok is True


def test_type_errors_are_collected_with_missing_and_extra():
    template = "PORT= # type: int\nURL= # type: url\nNAME=x\n"
    report = check_env_contract(template, {"PORT": "x", "URL": "nope", "GHOST": "1"})
    assert report.type_errors == ("PORT: expected int, got 'x'", "URL: expected url, got 'nope'")
    assert report.extra == ("GHOST",)
    assert report.missing == ()


def test_secret_annotated_value_is_masked_in_type_errors():
    template = "API_KEY= # type: url\nHOST= # type: url\n"
    report = check_env_contract(template, {"API_KEY": "hunter2-not-a-url", "HOST": "bad"})
    joined = "\n".join(report.type_errors)
    assert "hunter2" not in joined
    assert report.type_errors[0] == f"API_KEY: expected url, got {MASK}"
    assert report.type_errors[1] == "HOST: expected url, got 'bad'"


def test_sensitive_name_without_annotation_is_masked():
    template = "DB_PASSWORD= # type: int\n"
    report = check_env_contract(template, {"DB_PASSWORD": "s3cr3t-value"})
    assert report.type_errors == (f"DB_PASSWORD: expected int, got {MASK}",)
    assert "s3cr3t" not in str(report)


def test_secret_value_never_appears_in_any_report_field():
    template = "AUTH_TOKEN= # type: secret\nPORT= # type: int\nMISSING_SECRET=\n"
    candidate = {"AUTH_TOKEN": "raw-token-value", "PORT": "oops-raw", "EXTRA_PRIVATE_KEY": "pk-raw"}
    report = check_env_contract(template, candidate)
    rendered = repr(report)
    assert "raw-token-value" not in rendered
    assert "pk-raw" not in rendered
    assert "oops-raw" in rendered  # non-sensitive values may be shown
    assert report.missing == ("MISSING_SECRET",)
    assert report.extra == ("EXTRA_PRIVATE_KEY",)


@pytest.mark.parametrize(
    "name, sensitive",
    [
        ("DB_PASSWORD", True),
        ("client_secret", True),
        ("GITHUB_TOKEN", True),
        ("STRIPE_API_KEY", True),
        ("PRIVATE_CERT", True),
        ("OAUTH_CREDENTIALS", True),
        ("AUTH_URL", True),
        ("APP_NAME", False),
        ("PORT", False),
    ],
)
def test_is_sensitive_name(name, sensitive):
    assert is_sensitive_name(name) is sensitive


def test_type_error_message_masks_value_for_sensitive_name_with_url_type():
    report = check_env_contract("DB_TOKEN= # type: url\n", {"DB_TOKEN": "plain text"})
    assert report.type_errors == (f"DB_TOKEN: expected url, got {MASK}",)
    assert "plain" not in str(report)


def test_report_is_frozen_and_ok_property():
    report = ContractReport(missing=(), extra=(), type_errors=())
    with pytest.raises(AttributeError):
        report.missing = ("X",)  # type: ignore[misc]
    assert report.ok is True
    assert ContractReport(missing=("A",), extra=(), type_errors=()).ok is False
    assert ContractReport(missing=(), extra=("A",), type_errors=()).ok is False
    assert ContractReport(missing=(), extra=(), type_errors=("x",)).ok is False


def test_env_spec_is_frozen():
    spec = EnvSpec("A", "", True, None, False)
    with pytest.raises(AttributeError):
        spec.name = "B"  # type: ignore[misc]
