from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_m23_d00 import (
    MASK,
    ContractReport,
    EnvContractError,
    check_contract,
    mask_value,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# application settings
APP_NAME=demo
export DEBUG="false"  # type: bool
PORT=8000 # type: int
DATABASE_URL=  # type: url
API_TOKEN=
QUOTED='hello # type: int'
EMPTY_OPTIONAL=""
"""


def _valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "svc",
        "DEBUG": "true",
        "PORT": "9000",
        "DATABASE_URL": "postgres://db.internal/app",
        "API_TOKEN": "tok-123",
        "EMPTY_OPTIONAL": "filled",
    }


# ---------- parsing ----------


def test_parse_reads_keys_comments_quotes_and_types():
    contract = parse_env_example(EXAMPLE)
    assert sorted(contract.specs) == [
        "API_TOKEN",
        "APP_NAME",
        "DATABASE_URL",
        "DEBUG",
        "EMPTY_OPTIONAL",
        "PORT",
        "QUOTED",
    ]
    assert contract.specs["APP_NAME"].default == "demo"
    assert contract.specs["APP_NAME"].type is None
    assert contract.specs["DEBUG"].default == "false"
    assert contract.specs["DEBUG"].type == "bool"
    assert contract.specs["PORT"].type == "int"
    assert contract.specs["PORT"].default == "8000"
    assert contract.specs["DATABASE_URL"].type == "url"
    assert contract.specs["QUOTED"].default == "hello # type: int"
    assert contract.specs["QUOTED"].type is None


def test_required_is_empty_default():
    contract = parse_env_example(EXAMPLE)
    assert contract.specs["API_TOKEN"].required is True
    assert contract.specs["DATABASE_URL"].required is True
    assert contract.specs["EMPTY_OPTIONAL"].required is True
    assert contract.specs["PORT"].required is False
    assert contract.specs["APP_NAME"].required is False


def test_secret_flag_from_type_annotation_and_name():
    contract = parse_env_example("VENDOR=x  # type: secret\nAPI_TOKEN=\nPLAIN=1\n")
    assert contract.specs["VENDOR"].secret is True
    assert contract.specs["API_TOKEN"].secret is True
    assert contract.specs["PLAIN"].secret is False


def test_type_annotation_is_case_insensitive():
    contract = parse_env_example("PORT=1 # Type: INT\n")
    assert contract.specs["PORT"].type == "int"


def test_empty_and_comment_only_text_parses_to_empty_contract():
    assert parse_env_example("").specs == {}
    assert parse_env_example("# only a comment\n\n").specs == {}


def test_invalid_lines_are_ignored():
    contract = parse_env_example("not an assignment\n1BAD=1\nGOOD=2\n")
    assert list(contract.specs) == ["GOOD"]


def test_unknown_type_raises_with_line_number():
    with pytest.raises(EnvContractError, match="line 2: unknown type 'float' for PORT"):
        parse_env_example("HOST=a\nPORT=1  # type: float\n")


def test_unterminated_quote_raises():
    with pytest.raises(EnvContractError, match="line 1: unterminated quoted value for NAME"):
        parse_env_example("NAME='abc\n")


def test_text_after_closing_quote_raises():
    with pytest.raises(EnvContractError, match="unexpected text after quoted value for NAME"):
        parse_env_example('NAME="abc" trailing\n')


def test_duplicate_key_raises():
    with pytest.raises(EnvContractError, match="line 2: duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_error_messages_do_not_contain_values():
    with pytest.raises(EnvContractError) as info:
        parse_env_example("SECRET_KEY='supersecretvalue\n")
    assert "supersecretvalue" not in str(info.value)


# ---------- validation ----------


def test_valid_config_passes():
    report = check_contract(parse_env_example(EXAMPLE), _valid_candidate())
    assert report.ok
    assert report == ContractReport()
    assert render_report(report) == "env contract: ok"


def test_optional_keys_may_be_absent_or_empty():
    contract = parse_env_example("PORT=8000  # type: int\nNOTE=hi\n")
    report = check_contract(contract, {"NOTE": "", "PORT": None})
    assert report.ok


def test_missing_required_keys_reported_sorted():
    report = check_contract(parse_env_example(EXAMPLE), {"APP_NAME": "svc"})
    assert report.missing == ("API_TOKEN", "DATABASE_URL", "EMPTY_OPTIONAL")
    assert not report.ok


def test_required_key_with_empty_or_none_value_is_missing():
    contract = parse_env_example("A=\nB=\n")
    report = check_contract(contract, {"A": "", "B": None})
    assert report.missing == ("A", "B")


def test_extra_undocumented_keys_reported_sorted():
    candidate = {**_valid_candidate(), "ZED": "1", "ALPHA": "2"}
    report = check_contract(parse_env_example(EXAMPLE), candidate)
    assert report.extra == ("ALPHA", "ZED")
    assert report.missing == ()
    assert report.mismatches == ()


def test_int_type_mismatch():
    candidate = {**_valid_candidate(), "PORT": "80x"}
    report = check_contract(parse_env_example(EXAMPLE), candidate)
    assert [(m.key, m.expected, m.got) for m in report.mismatches] == [("PORT", "int", "80x")]


@pytest.mark.parametrize("value", ["1", "0", "true", "FALSE", "Yes", "off"])
def test_bool_accepts_known_words(value):
    contract = parse_env_example("DEBUG=false  # type: bool\n")
    assert check_contract(contract, {"DEBUG": value}).ok


def test_bool_rejects_other_words():
    contract = parse_env_example("DEBUG=false  # type: bool\n")
    report = check_contract(contract, {"DEBUG": "maybe"})
    assert [m.key for m in report.mismatches] == ["DEBUG"]


@pytest.mark.parametrize("value", ["-5", "+7", "42"])
def test_int_accepts_signed_digits(value):
    contract = parse_env_example("N=0  # type: int\n")
    assert check_contract(contract, {"N": value}).ok


@pytest.mark.parametrize("value", ["1.5", "", " 3", "3 4", "abc"])
def test_int_rejects_non_integers(value):
    contract = parse_env_example("N=0  # type: int\n")
    if value == "":
        assert check_contract(contract, {"N": value}).ok  # optional: empty is unset
        return
    assert not check_contract(contract, {"N": value}).ok


@pytest.mark.parametrize("value", ["https://example.com", "postgres://db.internal/app", "http://h:80/p?q=1"])
def test_url_accepts_scheme_and_host(value):
    contract = parse_env_example("U=x  # type: url\n")
    assert check_contract(contract, {"U": value}).ok


@pytest.mark.parametrize("value", ["example.com", "http://", "http:/x", "ht tp://x"])
def test_url_rejects_malformed(value):
    contract = parse_env_example("U=x  # type: url\n")
    assert [m.key for m in check_contract(contract, {"U": value}).mismatches] == ["U"]


def test_secret_type_accepts_any_value():
    contract = parse_env_example("S=x  # type: secret\n")
    assert check_contract(contract, {"S": "anything at all"}).ok


def test_non_string_values_are_coerced():
    contract = parse_env_example("PORT=1  # type: int\nDEBUG=false  # type: bool\n")
    assert check_contract(contract, {"PORT": 8080, "DEBUG": True}).ok


def test_multiple_problems_reported_together():
    report = check_contract(parse_env_example(EXAMPLE), {"PORT": "x", "NEW": "1"})
    assert report.missing == ("API_TOKEN", "DATABASE_URL", "EMPTY_OPTIONAL")
    assert report.extra == ("NEW",)
    assert [m.key for m in report.mismatches] == ["PORT"]


def test_empty_contract_accepts_empty_mapping_and_flags_extras():
    contract = parse_env_example("")
    assert check_contract(contract, {}).ok
    assert check_contract(contract, {"X": "1"}).extra == ("X",)


# ---------- secret masking ----------


def test_secret_type_mismatch_is_masked():
    contract = parse_env_example("DB_PASSWORD=  # type: url\n")
    raw = "not a url secret-value"
    report = check_contract(contract, {"DB_PASSWORD": raw})
    assert report.mismatches[0].got == MASK
    text = render_report(report)
    assert raw not in text
    assert "not a url" not in text


def test_sensitive_named_mismatch_is_masked():
    contract = parse_env_example("API_TOKEN=  # type: int\n")
    report = check_contract(contract, {"API_TOKEN": "tok-raw-value"})
    assert report.mismatches[0].got == MASK
    assert "tok-raw-value" not in render_report(report)


def test_non_secret_mismatch_shows_value():
    contract = parse_env_example("PORT=1  # type: int\n")
    report = check_contract(contract, {"PORT": "abc"})
    assert report.mismatches[0].got == "abc"


def test_secret_values_never_appear_in_full_report():
    contract = parse_env_example(
        "API_TOKEN=\nVENDOR=x  # type: secret\nPORT=1  # type: int\nSHORT_KEY=\n"
    )
    candidate = {
        "API_TOKEN": "raw-token-AAA",
        "VENDOR": "raw-vendor-BBB",
        "PORT": "bad-port-CCC",
        "SHORT_KEY": "raw-key-DDD",
        "EXTRA_SECRET": "raw-extra-EEE",
    }
    report = check_contract(contract, candidate)
    text = render_report(report)
    for raw in ("raw-token-AAA", "raw-vendor-BBB", "raw-key-DDD", "raw-extra-EEE"):
        assert raw not in text
    assert "bad-port-CCC" in text  # non-secret mismatch value is shown
    assert "EXTRA_SECRET" in text  # names are reported, values are not


def test_mask_value_helper():
    contract = parse_env_example("A=  # type: secret\nB=\nTOKEN_X=\n")
    assert mask_value(contract.specs["A"], "v") == MASK
    assert mask_value(contract.specs["B"], "v") == "v"
    assert mask_value(contract.specs["TOKEN_X"], "v") == MASK


def test_render_report_lists_each_section():
    contract = parse_env_example("A=\nPORT=1  # type: int\n")
    report = check_contract(contract, {"PORT": "x", "ZZ": "1"})
    text = render_report(report)
    assert text.splitlines() == [
        "env contract: failed",
        "missing required: A",
        "extra undocumented: ZZ",
        "type mismatch: PORT expected int, got x",
    ]
