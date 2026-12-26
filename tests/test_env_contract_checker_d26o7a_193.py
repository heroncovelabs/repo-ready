import pytest

from repo_ready.env_contract_checker_d26o7a_193 import (
    MASK,
    EnvContractError,
    format_report,
    is_sensitive_name,
    parse_env_example,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export DEBUG=false  # type: bool
PORT="8080"  # type: int
DATABASE_URL=postgres://localhost/db # type: url
API_KEY=
GREETING='hello # world'
ESCAPED="say \\"hi\\""
"""

SECRET_EXAMPLE = """\
SERVICE_TOKEN=
SIGNING=  # type: secret
RETRIES=3 # type: int
"""


def test_parse_reads_names_defaults_and_types():
    contract = parse_env_example(EXAMPLE)
    assert [s.name for s in contract] == ["APP_NAME", "DEBUG", "PORT", "DATABASE_URL", "API_KEY", "GREETING", "ESCAPED"]
    assert contract.specs["DEBUG"].type == "bool"
    assert contract.specs["DEBUG"].default == "false"
    assert contract.specs["PORT"].type == "int"
    assert contract.specs["PORT"].default == "8080"
    assert contract.specs["DATABASE_URL"].type == "url"
    assert contract.specs["APP_NAME"].type is None


def test_parse_skips_comments_and_blank_lines():
    contract = parse_env_example("\n# only a comment\n\n   # indented comment\nA=1\n")
    assert list(contract.specs) == ["A"]
    assert contract.specs["A"].line == 5


def test_parse_quoted_values_keep_hash_and_escapes():
    contract = parse_env_example(EXAMPLE)
    assert contract.specs["GREETING"].default == "hello # world"
    assert contract.specs["ESCAPED"].default == 'say "hi"'


def test_parse_bare_hash_without_space_is_part_of_value():
    contract = parse_env_example("COLOR=#ff00ff\n")
    assert contract.specs["COLOR"].default == "#ff00ff"


def test_parse_empty_default_is_required_and_secret_annotation_recognised():
    contract = parse_env_example(SECRET_EXAMPLE)
    assert contract.specs["SERVICE_TOKEN"].required
    assert contract.specs["SIGNING"].type == "secret"
    assert contract.specs["SIGNING"].secret
    assert not contract.specs["RETRIES"].required


@pytest.mark.parametrize(
    "text",
    [
        "NOT_AN_ASSIGNMENT\n",
        "BAD-KEY ON SPACE=1\n",
        "A=1\nA=2\n",
        "A='unterminated\n",
        "A=1 # type: float\n",
        "A='x' trailing\n",
    ],
)
def test_parse_rejects_malformed_input(text):
    with pytest.raises(EnvContractError):
        parse_env_example(text)


def test_parse_error_names_line_without_echoing_value():
    with pytest.raises(EnvContractError) as info:
        parse_env_example("OK=1\nDB_PASSWORD='s3cr3t-value\n")
    assert "line 2" in str(info.value)
    assert "s3cr3t-value" not in str(info.value)


def test_valid_config_has_no_diagnostics():
    contract = parse_env_example(EXAMPLE)
    report = validate_env(
        contract,
        {
            "APP_NAME": "svc",
            "DEBUG": "yes",
            "PORT": "9000",
            "DATABASE_URL": "https://db.example.com/x",
            "API_KEY": "abc",
            "GREETING": "hi",
            "ESCAPED": "x",
        },
    )
    assert report.ok
    assert report.diagnostics == ()
    assert format_report(report) == "env contract: ok"


def test_optional_keys_may_be_omitted_or_empty():
    contract = parse_env_example(EXAMPLE)
    report = validate_env(contract, {"API_KEY": "k", "PORT": ""})
    assert report.ok


def test_missing_required_key_is_reported():
    contract = parse_env_example(SECRET_EXAMPLE)
    report = validate_env(contract, {"SIGNING": "x", "RETRIES": "2"})
    assert not report.ok
    assert report.missing == ("SERVICE_TOKEN",)
    assert report.extra == ()
    assert report.mismatches == ()


def test_empty_required_value_counts_as_missing():
    contract = parse_env_example(SECRET_EXAMPLE)
    report = validate_env(contract, {"SERVICE_TOKEN": "", "SIGNING": "x"})
    assert report.missing == ("SERVICE_TOKEN",)


def test_extra_undocumented_key_is_reported():
    contract = parse_env_example(EXAMPLE)
    report = validate_env(contract, {"API_KEY": "k", "UNDOCUMENTED_FLAG": "1"})
    assert report.extra == ("UNDOCUMENTED_FLAG",)
    assert report.missing == ()


def test_extra_keys_are_sorted_for_determinism():
    contract = parse_env_example("A=1\n")
    report = validate_env(contract, {"ZED": "1", "ALPHA": "2", "A": "1"})
    assert report.extra == ("ALPHA", "ZED")


@pytest.mark.parametrize(
    "value",
    ["12x", "1.5", "--3", "abc"],
)
def test_int_type_mismatch(value):
    contract = parse_env_example("PORT=8080  # type: int\n")
    report = validate_env(contract, {"PORT": value})
    assert report.mismatches == ("PORT",)
    assert "expected int" in report.diagnostics[0].message


@pytest.mark.parametrize("value", ["42", "-7", "+3"])
def test_int_accepts_integers(value):
    contract = parse_env_example("PORT=8080  # type: int\n")
    assert validate_env(contract, {"PORT": value}).ok


@pytest.mark.parametrize("value", ["maybe", "2", "truthy"])
def test_bool_type_mismatch(value):
    contract = parse_env_example("DEBUG=false  # type: bool\n")
    report = validate_env(contract, {"DEBUG": value})
    assert report.mismatches == ("DEBUG",)
    assert "expected bool" in report.diagnostics[0].message


@pytest.mark.parametrize("value", ["TRUE", "off", "0", "Yes"])
def test_bool_accepts_words_case_insensitively(value):
    contract = parse_env_example("DEBUG=false  # type: bool\n")
    assert validate_env(contract, {"DEBUG": value}).ok


@pytest.mark.parametrize("value", ["localhost:5432", "not a url", "//host/path"])
def test_url_type_mismatch(value):
    contract = parse_env_example("DATABASE_URL=postgres://h/db  # type: url\n")
    report = validate_env(contract, {"DATABASE_URL": value})
    assert report.mismatches == ("DATABASE_URL",)
    assert "expected url" in report.diagnostics[0].message


def test_url_accepts_scheme_and_host():
    contract = parse_env_example("DATABASE_URL=postgres://h/db  # type: url\n")
    assert validate_env(contract, {"DATABASE_URL": "postgres://user@h:5432/db"}).ok


def test_empty_optional_typed_value_is_unset_not_mismatch():
    contract = parse_env_example("PORT=8080  # type: int\n")
    assert validate_env(contract, {"PORT": ""}).ok


def test_untyped_key_is_never_a_type_mismatch():
    contract = parse_env_example("APP_NAME=demo\n")
    assert validate_env(contract, {"APP_NAME": "anything at all"}).ok


def test_all_problem_kinds_reported_in_sorted_order():
    contract = parse_env_example(SECRET_EXAMPLE)
    report = validate_env(contract, {"RETRIES": "many", "EXTRA": "1"})
    assert [d.code for d in report.diagnostics] == [
        "missing-required",
        "missing-required",
        "extra-undocumented",
        "type-mismatch",
    ]
    assert report.missing == ("SERVICE_TOKEN", "SIGNING")
    assert report.extra == ("EXTRA",)
    assert report.mismatches == ("RETRIES",)


def test_is_sensitive_name_detects_fragments_case_insensitively():
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("STRIPE_API_KEY")
    assert is_sensitive_name("github_token")
    assert not is_sensitive_name("APP_NAME")


def test_secret_annotated_value_is_masked_in_type_diagnostics():
    contract = parse_env_example("SIGNING=  # type: secret\nPORT=1  # type: int\n")
    report = validate_env(contract, {"SIGNING": "sig-xyz-77", "PORT": "nope"})
    assert report.mismatches == ("PORT",)
    assert "sig-xyz-77" not in format_report(report)


def test_secret_type_rejects_empty_only_and_still_masks():
    contract = parse_env_example("SIGNING=  # type: secret\n")
    report = validate_env(contract, {"SIGNING": "   "})
    assert report.ok  # whitespace is a non-empty secret
    report = validate_env(contract, {"SIGNING": ""})
    assert report.missing == ("SIGNING",)


def test_sensitive_named_mismatch_value_is_masked():
    contract = parse_env_example("API_TOKEN=  # type: int\n")
    report = validate_env(contract, {"API_TOKEN": "tok-live-9f8e7d"})
    assert report.mismatches == ("API_TOKEN",)
    assert "tok-live-9f8e7d" not in format_report(report)
    assert report.diagnostics[0].message.endswith(f"(got {MASK})")


def test_sensitive_named_extra_key_value_is_masked():
    contract = parse_env_example("A=1\n")
    report = validate_env(contract, {"A": "1", "LEGACY_PASSWORD": "hunter2-legacy"})
    assert report.extra == ("LEGACY_PASSWORD",)
    assert "hunter2-legacy" not in format_report(report)
    assert MASK in report.diagnostics[0].message


def test_sensitive_name_value_masked_when_it_is_not_typed():
    contract = parse_env_example("DB_PASSWORD=\n")
    report = validate_env(contract, {"DB_PASSWORD": "pw-abc-123"})
    assert report.ok
    assert "pw-abc-123" not in format_report(report)


def test_secret_value_leaking_into_other_field_is_masked():
    contract = parse_env_example("SIGNING=  # type: secret\nPORT=1  # type: int\n")
    # PORT's bad value contains the secret text, so it must not be echoed.
    report = validate_env(contract, {"SIGNING": "zz-top-secret", "PORT": "zz-top-secret-port"})
    assert report.mismatches == ("PORT",)
    text = format_report(report)
    assert "zz-top-secret" not in text
    assert MASK in report.diagnostics[0].message


def test_non_secret_mismatch_value_is_shown_as_repr():
    contract = parse_env_example("PORT=1  # type: int\n")
    report = validate_env(contract, {"PORT": "eighty"})
    assert report.diagnostics[0].message == "PORT: expected int (got 'eighty')"


def test_none_candidate_value_is_treated_as_unset():
    contract = parse_env_example("SERVICE_TOKEN=\n")
    assert validate_env(contract, {"SERVICE_TOKEN": None}).missing == ("SERVICE_TOKEN",)


def test_format_report_lists_each_problem_once():
    contract = parse_env_example("A=\nB=1  # type: int\n")
    report = validate_env(contract, {"B": "x", "C": "1"})
    lines = format_report(report).splitlines()
    assert lines[0] == "env contract: 3 problem(s)"
    assert len(lines) == 4
