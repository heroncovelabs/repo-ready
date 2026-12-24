import pytest

from repo_ready.env_contract_checker_m23_d00 import (
    MASK,
    format_report,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env_contract,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
export PORT="8080" # type: int
DEBUG='false' # type: bool
HOMEPAGE=https://example.com/home # type: url
API_TOKEN="" # type: secret
DB_PASSWORD=changeme
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "HOMEPAGE": "https://example.com/home",
    "API_TOKEN": "tok-123",
    "DB_PASSWORD": "hunter2",
}


# --- parsing ---------------------------------------------------------------


def test_parse_skips_comments_and_blank_lines():
    variables = parse_env_example(TEMPLATE)
    assert list(variables) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "HOMEPAGE",
        "API_TOKEN",
        "DB_PASSWORD",
    ]
    assert variables["APP_NAME"].line == 2


def test_parse_strips_export_and_quotes():
    variables = parse_env_example(TEMPLATE)
    assert variables["PORT"].value == "8080"
    assert variables["DEBUG"].value == "false"
    assert variables["API_TOKEN"].value == ""


def test_parse_reads_inline_type_annotations():
    variables = parse_env_example(TEMPLATE)
    assert variables["APP_NAME"].type == "string"
    assert variables["PORT"].type == "int"
    assert variables["DEBUG"].type == "bool"
    assert variables["HOMEPAGE"].type == "url"
    assert variables["API_TOKEN"].type == "secret"


def test_parse_type_annotation_is_case_insensitive():
    variables = parse_env_example("N=1 # TYPE: INT\n")
    assert variables["N"].type == "int"


def test_parse_unquoted_value_ends_at_inline_comment():
    variables = parse_env_example("A=value # just a note\nB=x#y\n")
    assert variables["A"].value == "value"
    assert variables["B"].value == "x#y"


def test_parse_hash_value_is_empty():
    assert parse_env_example("A=#note\n")["A"].value == ""


def test_parse_quoted_value_keeps_hash_and_spaces():
    variables = parse_env_example('A="x # y"\nB=\'  pad  \'\n')
    assert variables["A"].value == "x # y"
    assert variables["B"].value == "  pad  "


def test_parse_ignores_non_annotation_comments():
    variables = parse_env_example("A=1 # the number of workers\n")
    assert variables["A"].type == "string"


def test_parse_empty_text_gives_no_variables():
    assert parse_env_example("") == {}
    assert parse_env_example("# only comments\n\n") == {}


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)


def test_parse_rejects_malformed_line():
    with pytest.raises(ValueError, match="line 2"):
        parse_env_example("A=1\nnot a pair\n")


def test_parse_rejects_duplicate_key():
    with pytest.raises(ValueError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(ValueError, match="unknown type annotation"):
        parse_env_example("A=1 # type: float\n")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(ValueError, match="unterminated"):
        parse_env_example('A="oops\n')


def test_parse_rejects_text_after_quoted_value():
    with pytest.raises(ValueError, match="unexpected text"):
        parse_env_example('A="x" y\n')


# --- validation: valid configs ---------------------------------------------


def test_valid_candidate_is_ok():
    report = validate_env_contract(TEMPLATE, GOOD)
    assert report.ok
    assert report.missing == ()
    assert report.extra == ()
    assert report.type_errors == ()
    assert format_report(report) == ""


def test_optional_extra_whitespace_in_int_and_bool_values():
    template = "N=1 # type: int\nF=0 # type: bool\n"
    assert validate_env_contract(template, {"N": "-42", "F": "No"}).ok
    assert validate_env_contract(template, {"N": "+7", "F": "ON"}).ok


def test_valid_url_and_string_values():
    template = "U=x # type: url\nS=x\n"
    report = validate_env_contract(
        template, {"U": "postgres://db:5432/app", "S": "anything goes ✓"}
    )
    assert report.ok


def test_empty_template_accepts_empty_candidate():
    assert validate_env_contract("", {}).ok


# --- validation: missing and extra keys -------------------------------------


def test_missing_required_keys_reported_in_template_order():
    report = validate_env_contract(TEMPLATE, {"PORT": "1"})
    assert report.missing == ("APP_NAME", "DEBUG", "HOMEPAGE", "API_TOKEN", "DB_PASSWORD")
    assert not report.ok


def test_empty_value_counts_as_missing():
    report = validate_env_contract("A=x\n", {"A": ""})
    assert report.missing == ("A",)
    assert report.type_errors == ()


def test_extra_undocumented_keys_sorted():
    candidate = dict(GOOD, ZED="1", ALPHA="2")
    report = validate_env_contract(TEMPLATE, candidate)
    assert report.extra == ("ALPHA", "ZED")
    assert report.missing == ()
    assert not report.ok


def test_extra_sensitive_key_is_named_but_not_printed():
    report = validate_env_contract("", {"NEW_SECRET": "raw-value-xyz"})
    assert report.extra == ("NEW_SECRET",)
    assert "raw-value-xyz" not in format_report(report)


# --- validation: type errors ------------------------------------------------


@pytest.mark.parametrize(
    "template, bad",
    [
        ("N=1 # type: int\n", "1.5"),
        ("N=1 # type: int\n", "abc"),
        ("N=1 # type: int\n", "1e3"),
        ("F=true # type: bool\n", "maybe"),
        ("U=x # type: url\n", "not a url"),
        ("U=x # type: url\n", "example.com"),
        ("U=x # type: url\n", "https://exa mple.com"),
        ("U=x # type: url\n", "://nohost"),
    ],
)
def test_type_mismatch_detected(template, bad):
    key = next(iter(parse_env_example(template)))
    report = validate_env_contract(template, {key: bad})
    assert not report.ok
    assert len(report.type_errors) == 1
    assert report.type_errors[0].name == key


def test_type_error_reports_expected_type():
    report = validate_env_contract("N=1 # type: int\n", {"N": "abc"})
    assert report.type_errors[0].expected == "int"
    assert format_report(report) == (
        "type mismatch: N expected int, got 'abc'"
    )


def test_secret_type_accepts_any_non_empty_value():
    assert validate_env_contract("S=x # type: secret\n", {"S": " "}).ok


def test_mismatch_on_sensitive_name_is_masked():
    report = validate_env_contract("PORT_TOKEN=1 # type: int\n", {"PORT_TOKEN": "hunter2"})
    assert report.type_errors[0].display == MASK
    assert "hunter2" not in format_report(report)


# --- validation: bad inputs -------------------------------------------------


def test_candidate_must_be_mapping():
    with pytest.raises(TypeError):
        validate_env_contract("", ["A=1"])


@pytest.mark.parametrize(
    "candidate",
    [{"A": 1}, {"A": None}, {1: "x"}],
)
def test_candidate_keys_and_values_must_be_str(candidate):
    with pytest.raises(TypeError):
        validate_env_contract("", candidate)


def test_template_errors_propagate():
    with pytest.raises(ValueError):
        validate_env_contract("bad line\n", {})


# --- secret masking ---------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "API_KEY",
        "APIKEY",
        "DB_PASSWORD",
        "DB_PASSWD",
        "GITHUB_TOKEN",
        "CLIENT_SECRET",
        "AWS_SECRET_ACCESS_KEY",
        "SESSION_CREDENTIALS",
        "PRIVATE_CERT",
        "AUTH_HEADER",
    ],
)
def test_sensitive_names_detected(name):
    assert is_sensitive_name(name)
    assert mask_value(name, "raw") == MASK


@pytest.mark.parametrize("name", ["PORT", "APP_NAME", "MONKEY_BUSINESS", "KEYBOARD"])
def test_non_sensitive_names_not_masked(name):
    assert not is_sensitive_name(name)
    assert mask_value(name, "visible") == "visible"


def test_secret_type_masked_even_with_plain_name():
    assert mask_value("PLAIN", "raw", "secret") == MASK


def test_secret_type_value_never_in_report():
    template = "PLAIN=x # type: secret\n"
    report = validate_env_contract(template, {"PLAIN": "", "EXTRA_SECRET_STUFF": "zzz"})
    text = format_report(report)
    assert "zzz" not in text
    assert report.missing == ("PLAIN",)


def test_no_raw_sensitive_values_in_any_output():
    template = (
        "API_TOKEN=x # type: secret\n"
        "DB_PASSWORD=x # type: int\n"
        "PORT=1 # type: int\n"
    )
    candidate = {
        "API_TOKEN": "",
        "DB_PASSWORD": "super-secret-pw",
        "PORT": "not-a-number",
        "STRAY_KEY": "stray-raw-value",
    }
    report = validate_env_contract(template, candidate)
    text = format_report(report) + repr(report)
    assert "super-secret-pw" not in text
    assert "stray-raw-value" not in text
    assert "not-a-number" in text
    assert report.type_errors[0].display == MASK


def test_format_report_lists_all_problems():
    template = "A=1\nN=1 # type: int\n"
    report = validate_env_contract(template, {"N": "x", "EXTRA": "y"})
    lines = format_report(report).splitlines()
    assert lines == [
        "missing required: A",
        "extra undocumented: EXTRA",
        "type mismatch: N expected int, got 'x'",
    ]
