import pytest

from repo_ready.env_contract_checker_d26o7b_193 import (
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
"""


def kinds(report):
    return [(f.kind, f.key) for f in report.findings]


# ---- C1: parsing -------------------------------------------------------

def test_parse_skips_blank_and_comment_lines():
    specs = parse_env_example("# header\n\n   \n# more\nA=1\n")
    assert list(specs) == ["A"]
    assert specs["A"].example_value == "1"


def test_parse_inline_comment_is_not_part_of_value():
    specs = parse_env_example("PORT=8080 # type: int\n")
    assert specs["PORT"].example_value == "8080"
    assert specs["PORT"].type_name == "int"


def test_parse_hash_without_preceding_space_stays_in_value():
    specs = parse_env_example("COLOR=ab#cd\n")
    assert specs["COLOR"].example_value == "ab#cd"


def test_parse_value_starting_with_hash_is_a_comment():
    specs = parse_env_example("COLOR=#ff00aa\n")
    assert specs["COLOR"].example_value == ""


def test_parse_double_quoted_value_with_escape_and_hash():
    specs = parse_env_example('GREETING="hi \\"there\\" # not a comment"\n')
    assert specs["GREETING"].example_value == 'hi "there" # not a comment'


def test_parse_single_quoted_value_with_annotation():
    specs = parse_env_example("NAME='x y' # type: str\n")
    assert specs["NAME"].example_value == "x y"
    assert specs["NAME"].type_name == "str"


def test_parse_export_prefix_and_default_type():
    specs = parse_env_example("export LEVEL=info\n")
    assert specs["LEVEL"].type_name == "str"
    assert specs["LEVEL"].required is False


def test_parse_type_annotations_all_recognised():
    text = "A=1 # type: int\nB=x # type: bool\nC=u # type: url\nD=s # type: secret\n"
    specs = parse_env_example(text)
    assert [specs[k].type_name for k in "ABCD"] == ["int", "bool", "url", "secret"]


def test_parse_secret_annotation_marks_sensitive():
    specs = parse_env_example("PLAIN_NAME=abc # type: secret\n")
    assert specs["PLAIN_NAME"].sensitive is True


def test_parse_empty_value_is_required_and_nonempty_optional():
    specs = parse_env_example("NEEDED=\nOPTIONAL=5\n")
    assert specs["NEEDED"].required is True
    assert specs["OPTIONAL"].required is False


def test_parse_records_line_numbers():
    specs = parse_env_example("# c\n\nA=1\nB=2\n")
    assert (specs["A"].line, specs["B"].line) == (3, 4)


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("NOEQUALS\n", "expected KEY=value"),
        ("1BAD=x\n", "invalid variable name"),
        ("A=1\nA=2\n", "duplicate key A"),
        ("A=x # type: float\n", "unknown type annotation"),
        ('A="open\n', "unterminated quoted value"),
        ('A="x" junk\n', "unexpected text after quoted value"),
    ],
)
def test_parse_rejects_malformed_lines(text, fragment):
    with pytest.raises(EnvContractError, match=fragment):
        parse_env_example(text)


# ---- C2: validation ----------------------------------------------------

def test_valid_config_has_no_findings():
    candidate = {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://user@db:5432/app",
        "API_TOKEN": "abc123",
    }
    report = check_env_contract(EXAMPLE, candidate)
    assert report.ok
    assert render_report(report) == "env contract: ok"


def test_optional_keys_may_be_omitted():
    candidate = {"DATABASE_URL": "https://db.local", "API_TOKEN": "t"}
    report = check_env_contract(EXAMPLE, candidate)
    assert report.ok


def test_missing_required_key_reported():
    candidate = {"API_TOKEN": "t"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("missing_required", "DATABASE_URL")]


def test_empty_required_value_counts_as_missing():
    candidate = {"DATABASE_URL": "https://db", "API_TOKEN": ""}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("missing_required", "API_TOKEN")]


def test_extra_undocumented_key_reported():
    candidate = {"DATABASE_URL": "https://db", "API_TOKEN": "t", "NEW_FLAG": "1"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("extra_undocumented", "NEW_FLAG")]


def test_int_type_mismatch_reported():
    candidate = {"DATABASE_URL": "https://db", "API_TOKEN": "t", "PORT": "eighty"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("type_mismatch", "PORT")]
    assert "expected int" in report.findings[0].message


def test_bool_type_mismatch_reported():
    candidate = {"DATABASE_URL": "https://db", "API_TOKEN": "t", "DEBUG": "maybe"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("type_mismatch", "DEBUG")]


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "on", "Off", "yes", "no"])
def test_bool_accepts_documented_spellings(value):
    report = check_env_contract(EXAMPLE, {"DATABASE_URL": "https://db", "API_TOKEN": "t", "DEBUG": value})
    assert report.ok


def test_url_type_mismatch_reported():
    candidate = {"DATABASE_URL": "not a url", "API_TOKEN": "t"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("type_mismatch", "DATABASE_URL")]


def test_int_accepts_signed_digits_only():
    text = "N=1 # type: int\n"
    assert check_env_contract(text, {"N": "-42"}).ok
    assert check_env_contract(text, {"N": "+7"}).ok
    assert not check_env_contract(text, {"N": "4.2"}).ok


def test_findings_are_deterministically_ordered():
    candidate = {"ZED": "1", "ALPHA": "2", "PORT": "x", "DEBUG": "maybe"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [
        ("missing_required", "API_TOKEN"),
        ("missing_required", "DATABASE_URL"),
        ("type_mismatch", "DEBUG"),
        ("type_mismatch", "PORT"),
        ("extra_undocumented", "ALPHA"),
        ("extra_undocumented", "ZED"),
    ]


def test_non_string_candidate_rejected():
    with pytest.raises(TypeError):
        check_env_contract(EXAMPLE, {"PORT": 8080})


def test_render_lists_each_problem():
    report = check_env_contract(EXAMPLE, {"PORT": "x"})
    text = render_report(report)
    assert text.splitlines()[0] == "env contract: 3 problem(s)"
    assert "[missing_required] DATABASE_URL" in text


# ---- C3: masking -------------------------------------------------------

def test_sensitive_name_detection():
    assert is_sensitive_name("DB_PASSWORD")
    assert is_sensitive_name("stripe_api_key")
    assert is_sensitive_name("AUTH_HEADER")
    assert not is_sensitive_name("PORT")
    assert not is_sensitive_name("MONKEY_COUNT")  # token match, not substring


def test_secret_annotated_key_accepts_any_nonempty_value_and_masks_it():
    text = "WEBHOOK= # type: secret\n"
    report = check_env_contract(text, {"WEBHOOK": "hunter2-raw"})
    assert report.ok
    assert "hunter2-raw" not in render_report(report)


def test_sensitive_named_type_mismatch_is_masked():
    text = "API_KEY=0 # type: int\n"
    report = check_env_contract(text, {"API_KEY": "raw-key-value"})
    assert kinds(report) == [("type_mismatch", "API_KEY")]
    assert report.findings[0].message == "API_KEY: expected int, got " + MASK
    assert "raw-key-value" not in render_report(report)


def test_url_password_masked_in_diagnostics():
    text = "DATABASE_URL= # type: url\nPORT=1 # type: int\n"
    candidate = {"DATABASE_URL": "postgres://app:s3cr3t-pw@db:5432/x", "PORT": "nope"}
    report = check_env_contract(text, candidate)
    assert kinds(report) == [("type_mismatch", "PORT")]
    # a well-formed url with a password is accepted and never printed raw
    assert "s3cr3t-pw" not in render_report(report)
    bad = check_env_contract("DATABASE_URL= # type: url\n", {"DATABASE_URL": "bad url"})
    assert kinds(bad) == [("type_mismatch", "DATABASE_URL")]


def test_url_with_password_displayed_masked_by_mask_value():
    spec = parse_env_example("DATABASE_URL= # type: url\n")["DATABASE_URL"]
    shown = mask_value(spec, "postgres://app:s3cr3t-pw@db:5432/x")
    assert "s3cr3t-pw" not in shown
    assert "app:" in shown and "db:5432" in shown


def test_sensitive_extra_key_value_masked():
    report = check_env_contract("A=1\n", {"A": "1", "LEAKY_TOKEN": "tok-9f8e7d"})
    rendered = render_report(report)
    assert "tok-9f8e7d" not in rendered
    assert kinds(report) == [("extra_undocumented", "LEAKY_TOKEN")]


def test_mask_value_hides_sensitive_and_shows_plain():
    assert mask_value("DB_PASSWORD", "pw") == MASK
    assert mask_value("PORT", "80") == repr("80")


def test_secret_value_never_in_any_message():
    text = "DB_PASSWORD=\nPORT=1 # type: int\nAPI_TOKEN=\n"
    candidate = {"PORT": "sekrit-port", "DB_PASSWORD": "pw-raw-1", "EXTRA_SECRET": "pw-raw-2"}
    report = check_env_contract(text, candidate)
    rendered = render_report(report)
    for raw in ("pw-raw-1", "pw-raw-2"):
        assert raw not in rendered
    for f in report.findings:
        assert "pw-raw-1" not in f.message and "pw-raw-2" not in f.message


# ---- C4 supporting: input validation ----------------------------------

def test_empty_example_reports_every_candidate_key_as_extra():
    report = check_env_contract("", {"ANY": "x"})
    assert kinds(report) == [("extra_undocumented", "ANY")]
