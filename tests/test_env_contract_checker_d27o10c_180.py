import pytest

from repo_ready.env_contract_checker_d27o10c_180 import (
    MASK,
    EnvContractError,
    EnvSpec,
    check_env_contract,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
LOG_LEVEL="info"  # plain comment
GREETING='hello # world'
"""


def _ok_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "svc",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "API_TOKEN": "tok-live-abc123",
        "LOG_LEVEL": "debug",
        "GREETING": "hi",
    }


# ---- C1: parsing -------------------------------------------------------

def test_parse_skips_comments_and_blank_lines():
    specs = parse_env_example("# only a comment\n\n   \nA=1\n")
    assert list(specs) == ["A"]


def test_parse_plain_and_export_keys():
    specs = parse_env_example(TEMPLATE)
    assert specs["APP_NAME"].default == "demo"
    assert specs["APP_NAME"].required is False
    assert specs["PORT"].default == "8080"
    assert specs["PORT"].type == "int"


def test_parse_double_quoted_value_with_escapes():
    specs = parse_env_example('MSG="say \\"hi\\" \\\\ ok"\n')
    assert specs["MSG"].default == 'say "hi" \\ ok'


def test_parse_single_quoted_keeps_hash_inside_quotes():
    specs = parse_env_example(TEMPLATE)
    assert specs["GREETING"].default == "hello # world"
    assert specs["GREETING"].type is None


def test_parse_inline_comment_without_annotation_is_ignored():
    specs = parse_env_example(TEMPLATE)
    assert specs["LOG_LEVEL"].default == "info"
    assert specs["LOG_LEVEL"].type is None


@pytest.mark.parametrize("annotation", ["int", "bool", "url", "secret"])
def test_parse_each_inline_type_annotation(annotation):
    specs = parse_env_example(f"KEY=x  # type: {annotation}\n")
    assert specs["KEY"].type == annotation


def test_parse_empty_value_marks_required_and_non_empty_is_optional():
    specs = parse_env_example("NEEDED=\nOPTIONAL=1\n")
    assert specs["NEEDED"].required is True
    assert specs["OPTIONAL"].required is False


def test_parse_marks_secret_annotation_and_sensitive_names_as_sensitive():
    specs = parse_env_example("API_TOKEN=\nPLAIN=x # type: secret\nHOST=localhost\n")
    assert specs["API_TOKEN"].sensitive is True
    assert specs["PLAIN"].sensitive is True
    assert specs["HOST"].sensitive is False


def test_parse_records_line_numbers():
    specs = parse_env_example("# c\n\nA=1\nB=2\n")
    assert specs["A"].line == 3
    assert specs["B"].line == 4


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example("A=1  # type: float\n")


def test_parse_rejects_duplicate_key():
    with pytest.raises(EnvContractError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_line_without_equals():
    with pytest.raises(EnvContractError, match="line 2"):
        parse_env_example("A=1\njust text\n")


def test_parse_rejects_invalid_key_name():
    with pytest.raises(EnvContractError, match="invalid key name"):
        parse_env_example("1BAD=x\n")


def test_parse_rejects_unterminated_quotes():
    with pytest.raises(EnvContractError, match="unterminated double-quoted"):
        parse_env_example('A="open\n')
    with pytest.raises(EnvContractError, match="unterminated single-quoted"):
        parse_env_example("A='open\n")


def test_parse_error_messages_do_not_echo_line_content():
    with pytest.raises(EnvContractError) as info:
        parse_env_example("API_TOKEN=supersecretvalue # type: float\n")
    assert "supersecretvalue" not in str(info.value)


# ---- C2: validation ----------------------------------------------------

def test_valid_config_passes():
    report = check_env_contract(TEMPLATE, _ok_candidate())
    assert report.ok
    assert report.missing_required == ()
    assert report.extra_keys == ()
    assert report.type_errors == ()
    assert format_report(report) == "env contract OK"


def test_valid_config_checks_typed_keys():
    report = check_env_contract(TEMPLATE, _ok_candidate())
    assert report.checked == ("API_TOKEN", "DATABASE_URL", "DEBUG", "PORT")


def test_accepts_pre_parsed_template():
    specs = parse_env_example(TEMPLATE)
    assert check_env_contract(specs, _ok_candidate()).ok


def test_missing_required_key_reported():
    candidate = _ok_candidate()
    del candidate["API_TOKEN"]
    del candidate["DATABASE_URL"]
    report = check_env_contract(TEMPLATE, candidate)
    assert report.missing_required == ("API_TOKEN", "DATABASE_URL")
    assert not report.ok


def test_empty_required_value_counts_as_missing():
    candidate = _ok_candidate() | {"DATABASE_URL": ""}
    report = check_env_contract(TEMPLATE, candidate)
    assert report.missing_required == ("DATABASE_URL",)
    assert report.type_errors == ()


def test_missing_optional_key_is_allowed():
    candidate = _ok_candidate()
    del candidate["APP_NAME"]
    assert check_env_contract(TEMPLATE, candidate).ok


def test_extra_undocumented_key_reported():
    candidate = _ok_candidate() | {"ZZZ_NEW": "1", "AAA_NEW": "2"}
    report = check_env_contract(TEMPLATE, candidate)
    assert report.extra_keys == ("AAA_NEW", "ZZZ_NEW")
    assert not report.ok


def test_int_type_mismatch_reported():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"PORT": "eighty"})
    assert [(e.name, e.expected) for e in report.type_errors] == [("PORT", "int")]
    assert report.type_errors[0].reason == "not an integer"


def test_bool_type_mismatch_reported():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"DEBUG": "maybe"})
    assert [(e.name, e.expected) for e in report.type_errors] == [("DEBUG", "bool")]


def test_url_type_mismatch_reported():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"DATABASE_URL": "not a url"})
    assert [(e.name, e.expected) for e in report.type_errors] == [("DATABASE_URL", "url")]
    assert report.type_errors[0].reason == "not a URL with scheme and host"


def test_url_without_host_is_type_error():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"DATABASE_URL": "postgres:///app"})
    assert [e.name for e in report.type_errors] == ["DATABASE_URL"]


def test_valid_int_forms_accepted():
    for value in ("0", "-5", "+7", "42"):
        assert check_env_contract(TEMPLATE, _ok_candidate() | {"PORT": value}).ok, value


def test_valid_bool_forms_accepted():
    for value in ("true", "FALSE", "1", "0", "on", "Off", "No"):
        assert check_env_contract(TEMPLATE, _ok_candidate() | {"DEBUG": value}).ok, value


def test_empty_optional_typed_value_skips_type_check():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"PORT": ""})
    assert report.type_errors == ()
    assert "PORT" not in report.checked


def test_untyped_keys_are_never_type_checked():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"APP_NAME": "!!! anything"})
    assert report.type_errors == ()


def test_multiple_problems_reported_in_sorted_order():
    candidate = {"PORT": "x", "EXTRA": "1"}
    report = check_env_contract(TEMPLATE, candidate)
    assert report.missing_required == ("API_TOKEN", "DATABASE_URL")
    assert report.extra_keys == ("EXTRA",)
    assert [e.name for e in report.type_errors] == ["PORT"]


def test_format_report_lists_each_problem():
    report = check_env_contract(TEMPLATE, {"PORT": "x", "EXTRA": "1"})
    text = format_report(report)
    assert text.splitlines()[0] == "env contract FAILED"
    assert "missing required: API_TOKEN" in text
    assert "extra undocumented: EXTRA" in text
    assert "type error: PORT expected int (not an integer)" in text


def test_output_is_deterministic():
    candidate = {"PORT": "x", "EXTRA": "1", "DEBUG": "bad"}
    first = format_report(check_env_contract(TEMPLATE, candidate))
    second = format_report(check_env_contract(TEMPLATE, dict(reversed(list(candidate.items())))))
    assert first == second


# ---- C3: masking -------------------------------------------------------

SECRET_VALUE = "tok-live-abc123-SECRETVALUE"


@pytest.mark.parametrize(
    "name",
    ["API_TOKEN", "db_password", "CLIENT_SECRET", "APIKEY", "AWS_ACCESS_KEY", "PRIVATE_KEY", "SERVICE_CREDENTIAL"],
)
def test_sensitive_names_detected(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["APP_NAME", "PORT", "DATABASE_URL", "KEYBOARD_LAYOUT", "LOG_LEVEL"])
def test_ordinary_names_not_sensitive(name):
    assert not is_sensitive_name(name)


def test_mask_value_never_returns_raw_value():
    assert mask_value(SECRET_VALUE) == MASK
    assert mask_value("") == MASK


def test_secret_value_absent_from_report_text_when_valid():
    report = check_env_contract(TEMPLATE, _ok_candidate())
    assert SECRET_VALUE not in format_report(report)
    assert SECRET_VALUE not in repr(report)


def test_secret_value_absent_when_type_error_on_secret_key():
    # secret key annotated as int: value must still never appear in diagnostics
    template = "DB_PASSWORD= # type: int\n"
    report = check_env_contract(template, {"DB_PASSWORD": SECRET_VALUE})
    assert [e.name for e in report.type_errors] == ["DB_PASSWORD"]
    assert SECRET_VALUE not in format_report(report)
    assert SECRET_VALUE not in repr(report)


def test_sensitive_named_key_value_absent_from_diagnostics():
    template = "SERVICE_TOKEN=\nPORT=\n"
    candidate = {"SERVICE_TOKEN": "", "PORT": "1", "EXTRA_SECRET": SECRET_VALUE}
    report = check_env_contract(template, candidate)
    text = format_report(report)
    assert "extra undocumented: EXTRA_SECRET" in text
    assert SECRET_VALUE not in text
    assert SECRET_VALUE not in repr(report)


def test_url_credentials_absent_from_type_error_output():
    url = "not-a-url-with-password:" + SECRET_VALUE + "@"
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"DATABASE_URL": url})
    assert [e.name for e in report.type_errors] == ["DATABASE_URL"]
    assert SECRET_VALUE not in format_report(report)


def test_ordinary_type_error_value_also_masked():
    report = check_env_contract(TEMPLATE, _ok_candidate() | {"PORT": "plainvalue123"})
    text = format_report(report)
    assert "plainvalue123" not in text
    assert MASK in text


def test_secret_spec_is_frozen_dataclass():
    spec = EnvSpec(name="A", default="", type="secret", required=True, sensitive=True, line=1)
    with pytest.raises(Exception):
        spec.name = "B"  # type: ignore[misc]
