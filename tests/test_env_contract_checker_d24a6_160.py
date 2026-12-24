import pytest

from repo_ready.env_contract_checker_d24a6_160 import (
    MASK,
    check_env,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
export PORT=8080  # type: int
DEBUG=false # type: bool
HOMEPAGE="https://example.com/app"  # type: url
API_TOKEN="abc # not a comment"  # type: secret
QUOTED='single "quoted"'
ESCAPED="line\\nnext \\"q\\""
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "HOMEPAGE": "https://example.com/app",
    "API_TOKEN": "s3cr3t-value",
    "QUOTED": 'single "quoted"',
    "ESCAPED": 'line\nnext "q"',
}


def kinds(report):
    return [(f.kind, f.variable) for f in report.findings]


# --- parsing -----------------------------------------------------------------


def test_parse_handles_comments_export_quotes_and_annotations():
    specs = parse_env_example(EXAMPLE)
    assert specs["APP_NAME"].value == "demo"
    assert specs["APP_NAME"].type == "string"
    assert specs["PORT"].value == "8080"
    assert specs["PORT"].type == "int"
    assert specs["DEBUG"].value == "false"
    assert specs["DEBUG"].type == "bool"
    assert specs["HOMEPAGE"].type == "url"
    assert specs["API_TOKEN"].value == "abc # not a comment"
    assert specs["API_TOKEN"].type == "secret"
    assert specs["QUOTED"].value == 'single "quoted"'
    assert specs["ESCAPED"].value == 'line\nnext "q"'
    assert specs["PORT"].line == 3


def test_parse_skips_blank_and_comment_lines_and_returns_empty_for_empty_text():
    assert parse_env_example("") == {}
    assert parse_env_example("\n# only a comment\n\n") == {}


def test_parse_first_definition_wins():
    specs = parse_env_example("A=1\nA=2\n")
    assert specs["A"].value == "1"
    assert specs["A"].line == 1


def test_parse_unquoted_value_with_inline_comment_without_annotation():
    specs = parse_env_example("NAME=value # plain note\nEMPTY=\nHASH=#x\n")
    assert specs["NAME"].value == "value"
    assert specs["NAME"].type == "string"
    assert specs["EMPTY"].value == ""
    assert specs["HASH"].value == ""


def test_parse_single_quoted_keeps_backslashes_literally():
    specs = parse_env_example("PATH_LIKE='a\\nb'\n")
    assert specs["PATH_LIKE"].value == "a\\nb"


def test_parse_rejects_non_string_input():
    with pytest.raises(TypeError):
        parse_env_example(None)


@pytest.mark.parametrize(
    "text",
    [
        "NOT A LINE\n",
        "1BAD=x\n",
        "A=\"unterminated\n",
        "A='unterminated\n",
        "A=\"quoted\" trailing\n",
        "A=1  # type: float\n",
        "A=1  # type: string\n",
    ],
)
def test_parse_errors_name_the_line_but_not_its_content(text):
    with pytest.raises(ValueError) as info:
        parse_env_example(text)
    assert "line 1" in str(info.value)


def test_parse_error_message_does_not_echo_secret_content():
    with pytest.raises(ValueError) as info:
        parse_env_example("TOKEN=\"hunter2 hunter2\" extra\n")
    assert "hunter2" not in str(info.value)


# --- validation: valid configs and missing / extra keys ------------------------


def test_valid_candidate_is_ok():
    report = check_env(EXAMPLE, GOOD)
    assert report.ok
    assert report.findings == ()
    assert format_report(report).startswith("OK")


def test_missing_required_keys_are_reported_sorted():
    candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "APP_NAME")}
    report = check_env(EXAMPLE, candidate)
    assert not report.ok
    assert kinds(report) == [("missing", "APP_NAME"), ("missing", "PORT")]
    assert report.findings[0].message == "APP_NAME: required variable is not set"


def test_extra_undocumented_keys_are_reported():
    candidate = dict(GOOD, ZETA="1", ALPHA="2")
    report = check_env(EXAMPLE, candidate)
    assert kinds(report) == [("extra", "ALPHA"), ("extra", "ZETA")]
    assert report.findings[0].message == "ALPHA: not documented in .env.example"


def test_findings_sorted_by_kind_then_variable():
    candidate = {"PORT": "x", "EXTRA": "1"}
    report = check_env(EXAMPLE, candidate)
    assert [f.kind for f in report.findings] == ["missing"] * 6 + ["extra", "type"]


def test_empty_template_and_empty_candidate_is_ok():
    assert check_env("", {}).ok


def test_empty_template_flags_every_candidate_key_as_extra():
    report = check_env("", {"A": "1"})
    assert kinds(report) == [("extra", "A")]


def test_empty_candidate_reports_all_documented_keys_missing():
    report = check_env("A=1\nB=2\n", {})
    assert kinds(report) == [("missing", "A"), ("missing", "B")]


def test_candidate_must_be_mapping_of_strings():
    with pytest.raises(TypeError):
        check_env("A=1\n", ["A"])
    with pytest.raises(TypeError):
        check_env("A=1\n", {"A": 1})
    with pytest.raises(TypeError):
        check_env("A=1\n", {1: "x"})


def test_template_must_be_string():
    with pytest.raises(TypeError):
        check_env(None, {})


# --- validation: type mismatches -----------------------------------------------


@pytest.mark.parametrize("value", ["8080", "-1", "+3", "0"])
def test_int_accepts_integers(value):
    assert check_env("PORT=1 # type: int\n", {"PORT": value}).ok


@pytest.mark.parametrize("value", ["", "80.5", "12a", " 1", "1 2"])
def test_int_rejects_non_integers(value):
    report = check_env("PORT=1 # type: int\n", {"PORT": value})
    assert kinds(report) == [("type", "PORT")]
    assert report.findings[0].message == "PORT: expected int, got " + repr(value)


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"])
def test_bool_accepts_boolean_words(value):
    assert check_env("F=true # type: bool\n", {"F": value}).ok


@pytest.mark.parametrize("value", ["maybe", "", "2", "tru"])
def test_bool_rejects_other_words(value):
    report = check_env("F=true # type: bool\n", {"F": value})
    assert kinds(report) == [("type", "F")]


@pytest.mark.parametrize(
    "value", ["https://example.com", "postgres://u@db:5432/x", "http://a"]
)
def test_url_accepts_scheme_and_host(value):
    assert check_env("U=x # type: url\n", {"U": value}).ok


@pytest.mark.parametrize("value", ["example.com", "http://", "not a url", "://x", ""])
def test_url_rejects_malformed_values(value):
    report = check_env("U=x # type: url\n", {"U": value})
    assert kinds(report) == [("type", "U")]
    assert "expected url" in report.findings[0].message


def test_url_mismatch_does_not_echo_value():
    report = check_env("U=x # type: url\n", {"U": "user:pw-leak@host"})
    assert "pw-leak" not in report.findings[0].message


def test_secret_must_be_non_empty():
    report = check_env("S=x # type: secret\n", {"S": ""})
    assert kinds(report) == [("type", "S")]
    assert report.findings[0].message == f"S: expected secret, got {MASK}"


def test_string_type_accepts_anything():
    assert check_env("S=x\n", {"S": ""}).ok


# --- masking -------------------------------------------------------------------


def test_secret_annotated_value_is_never_in_output():
    report = check_env("N=1 # type: int\nS=x # type: secret\n", {"N": "bad-raw", "S": ""})
    text = format_report(report)
    assert "bad-raw" in text
    assert MASK in text


def test_sensitive_named_value_is_masked_on_type_error():
    report = check_env("DB_PASSWORD=x # type: int\n", {"DB_PASSWORD": "hunter2"})
    assert kinds(report) == [("type", "DB_PASSWORD")]
    assert "hunter2" not in format_report(report)
    assert MASK in report.findings[0].message


def test_sensitive_named_value_is_masked_even_without_annotation():
    report = check_env("API_KEY=x # type: url\n", {"API_KEY": "rawsecretvalue"})
    assert "rawsecretvalue" not in format_report(report)


def test_missing_and_extra_findings_never_contain_values():
    report = check_env("A=1 # type: int\n", {"EXTRA_SECRET": "leakme"})
    text = format_report(report)
    assert "leakme" not in text
    assert "EXTRA_SECRET" in text


def test_template_default_of_secret_is_never_echoed():
    report = check_env("TOKEN=placeholder-value # type: secret\n", {})
    assert "placeholder-value" not in format_report(report)


@pytest.mark.parametrize(
    "name",
    ["API_KEY", "SECRET", "DB_PASSWORD", "auth_header", "private_key", "GITHUB_TOKEN", "pwd"],
)
def test_sensitive_names_detected(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "MONKEY", "TOKENIZER_MODE", "APP_NAME"])
def test_non_sensitive_names(name):
    assert not is_sensitive_name(name)


def test_mask_value_behaviour():
    assert mask_value("PORT", "8080") == "8080"
    assert mask_value("API_KEY", "abc") == MASK
    assert mask_value("PORT", "8080", secret=True) == MASK


def test_format_report_lists_each_finding():
    report = check_env("A=1 # type: int\nB=2\n", {"A": "x", "C": "1"})
    text = format_report(report)
    assert text.splitlines()[0] == "FAIL: 3 finding(s)"
    assert "[missing] B: required variable is not set" in text
    assert "[extra] C: not documented in .env.example" in text
    assert "[type] A: expected int, got 'x'" in text
