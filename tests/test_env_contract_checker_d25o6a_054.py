import pytest

from repo_ready.env_contract_checker_d25o6a_054 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
GREETING="hello # not a comment"
SINGLE='it works'
export REGION=eu-west-1
"""

SECRET_VALUE = "s3cr3t-value-XYZ"


def contract():
    return parse_env_example(EXAMPLE)


def valid_candidate(**overrides):
    base = {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "false",
        "DATABASE_URL": "postgres://db.internal/app",
        "API_TOKEN": SECRET_VALUE,
        "GREETING": "hello # not a comment",
        "SINGLE": "it works",
        "REGION": "eu-west-1",
    }
    base.update(overrides)
    return base


# C1: parsing ---------------------------------------------------------------

def test_parse_skips_comments_and_blank_lines():
    c = parse_env_example("# header\n\n   # indented comment\nA=1\n")
    assert c.names == ("A",)


def test_parse_reads_inline_type_annotations():
    c = contract()
    assert c.get("PORT").type == "int"
    assert c.get("DEBUG").type == "bool"
    assert c.get("DATABASE_URL").type == "url"
    assert c.get("API_TOKEN").type == "secret"
    assert c.get("APP_NAME").type == "str"


def test_parse_quoted_values_keep_hash_and_strip_quotes():
    c = contract()
    assert c.get("GREETING").default == "hello # not a comment"
    assert c.get("SINGLE").default == "it works"


def test_parse_inline_comment_is_not_part_of_value():
    c = contract()
    assert c.get("PORT").default == "8080"
    assert c.get("PORT").type == "int"


def test_parse_export_prefix_and_required_flags():
    c = contract()
    assert c.get("REGION").default == "eu-west-1"
    assert c.get("DATABASE_URL").required is True
    assert c.get("DATABASE_URL").default is None
    assert c.get("APP_NAME").required is False


def test_parse_marks_secret_by_annotation_and_by_name():
    c = parse_env_example("API_TOKEN=\nDB_PASSWORD=x\nPLAIN=y\n")
    assert c.get("API_TOKEN").secret is True
    assert c.get("DB_PASSWORD").secret is True
    assert c.get("PLAIN").secret is False


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example("A=1 # type: float\n")


def test_parse_rejects_malformed_line():
    with pytest.raises(EnvContractError, match="line 2"):
        parse_env_example("A=1\nnot a pair\n")


def test_parse_rejects_duplicate_key():
    with pytest.raises(EnvContractError, match="duplicate"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(EnvContractError, match="unterminated"):
        parse_env_example('A="oops\n')


# C2: validation -----------------------------------------------------------

def test_valid_config_is_ok():
    report = check_env_contract(contract(), valid_candidate())
    assert report.ok
    assert report.missing == () and report.extra == () and report.type_errors == ()


def test_optional_keys_may_be_absent():
    candidate = valid_candidate()
    del candidate["PORT"]
    del candidate["REGION"]
    assert check_env_contract(contract(), candidate).ok


def test_missing_required_key_is_reported():
    candidate = valid_candidate()
    del candidate["DATABASE_URL"]
    report = check_env_contract(contract(), candidate)
    assert report.missing == ("DATABASE_URL",)
    assert not report.ok


def test_blank_required_key_counts_as_missing():
    report = check_env_contract(contract(), valid_candidate(API_TOKEN="   "))
    assert report.missing == ("API_TOKEN",)


def test_extra_undocumented_key_is_reported():
    report = check_env_contract(contract(), valid_candidate(ROGUE_FLAG="1"))
    assert report.extra == ("ROGUE_FLAG",)
    assert not report.ok


def test_extra_secret_named_key_is_reported_by_name_only():
    report = check_env_contract(contract(), valid_candidate(LEAKED_PASSWORD=SECRET_VALUE))
    assert report.extra == ("LEAKED_PASSWORD",)
    assert SECRET_VALUE not in render_report(contract(), valid_candidate(LEAKED_PASSWORD=SECRET_VALUE), report)


def test_int_type_mismatch_is_reported():
    report = check_env_contract(contract(), valid_candidate(PORT="eighty"))
    assert report.type_errors == ("PORT: expected int",)


def test_bool_type_mismatch_is_reported():
    report = check_env_contract(contract(), valid_candidate(DEBUG="maybe"))
    assert report.type_errors == ("DEBUG: expected bool",)


def test_bool_accepts_common_spellings():
    for spelling in ("true", "FALSE", "1", "0", "yes", "off"):
        assert check_env_contract(contract(), valid_candidate(DEBUG=spelling)).ok


def test_url_type_mismatch_is_reported():
    report = check_env_contract(contract(), valid_candidate(DATABASE_URL="not a url"))
    assert report.type_errors == ("DATABASE_URL: expected url",)


def test_int_accepts_signed_digits_only():
    assert check_env_contract(contract(), valid_candidate(PORT="-5")).ok
    assert check_env_contract(contract(), valid_candidate(PORT="5.5")).type_errors == ("PORT: expected int",)


def test_multiple_problems_reported_together():
    candidate = valid_candidate(PORT="x", ROGUE="1")
    del candidate["DATABASE_URL"]
    report = check_env_contract(contract(), candidate)
    assert report.missing == ("DATABASE_URL",)
    assert report.extra == ("ROGUE",)
    assert report.type_errors == ("PORT: expected int",)


# C3: masking --------------------------------------------------------------

def test_secret_name_value_is_masked_in_type_error_output():
    # API_TOKEN is secret by name; its value must be masked even when it fails the type check.
    c = parse_env_example("API_TOKEN= # type: int\n")
    candidate = {"API_TOKEN": SECRET_VALUE}
    report = check_env_contract(c, candidate)
    assert report.type_errors == ("API_TOKEN: expected int",)
    text = render_report(c, candidate, report)
    assert SECRET_VALUE not in text
    assert MASK in text


def test_sensitive_named_value_with_type_error_is_masked():
    c = parse_env_example("DB_PASSWORD= # type: int\n")
    candidate = {"DB_PASSWORD": SECRET_VALUE}
    text = render_report(c, candidate, check_env_contract(c, candidate))
    assert SECRET_VALUE not in text
    assert MASK in text


def test_ordinary_value_is_shown_in_type_error_output():
    c = contract()
    candidate = valid_candidate(PORT="eighty")
    text = render_report(c, candidate, check_env_contract(c, candidate))
    assert "'eighty'" in text


def test_raw_secret_never_appears_in_any_report_line():
    # Secret-annotated and sensitive-named keys, both in type errors and as extras.
    c = contract()
    candidate = valid_candidate(API_TOKEN=SECRET_VALUE, PORT="x", DEBUG="?")
    del candidate["GREETING"]
    text = render_report(c, candidate, check_env_contract(c, candidate))
    assert SECRET_VALUE not in text


def test_mask_value_masks_secret_and_passes_plain():
    assert mask_value("API_TOKEN", SECRET_VALUE) == MASK
    assert mask_value("APP_NAME", "demo") == "demo"
    assert mask_value("APP_NAME", SECRET_VALUE, secret=True) == MASK
    assert mask_value("API_TOKEN", "", secret=True) == ""


def test_sensitive_name_detection():
    for name in ("API_KEY", "clientSecret", "DB_PASSWORD", "ACCESS_TOKEN", "PRIVATE_KEY", "AWS_CREDENTIALS"):
        assert is_sensitive_name(name), name
    for name in ("PORT", "APP_NAME", "KEYBOARD_LAYOUT"):
        assert not is_sensitive_name(name), name


def test_render_ok_for_valid_config():
    c = contract()
    candidate = valid_candidate()
    assert render_report(c, candidate, check_env_contract(c, candidate)) == "ok"


def test_render_is_deterministic():
    c = contract()
    candidate = valid_candidate(ZED="1", ALPHA="2", PORT="x")
    del candidate["APP_NAME"]
    report = check_env_contract(c, candidate)
    assert report.extra == ("ALPHA", "ZED")
    first = render_report(c, candidate, report)
    assert first == render_report(c, candidate, check_env_contract(c, candidate))


def test_contract_names_follow_file_order():
    assert contract().names == ("APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_TOKEN", "GREETING", "SINGLE", "REGION")
