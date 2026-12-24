import pytest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    ContractCheckResult,
    EnvExampleError,
    EnvVar,
    check_env_contract,
    format_findings,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false  # type: bool
API_URL="https://api.example.com" # type: url
API_SECRET=  # type: secret
DB_PASSWORD='hunter2'
export REGION="us-east-1"
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "yes",
    "API_URL": "https://api.example.com/v1",
    "API_SECRET": "s3cr3t-value",
    "DB_PASSWORD": "hunter2",
    "REGION": "us-east-1",
}


def kinds(result: ContractCheckResult):
    return [(f.kind, f.key) for f in result.findings]


# --- parsing ---------------------------------------------------------------


def test_parse_handles_comments_quotes_export_and_annotations():
    variables = {v.name: v for v in parse_env_example(TEMPLATE)}
    assert list(variables) == [
        "APP_NAME",
        "PORT",
        "DEBUG",
        "API_URL",
        "API_SECRET",
        "DB_PASSWORD",
        "REGION",
    ]
    assert variables["APP_NAME"] == EnvVar("APP_NAME", "demo", "string", False, 2)
    assert variables["PORT"].type == "int"
    assert variables["PORT"].value == "8080"
    assert variables["DEBUG"].type == "bool"
    assert variables["API_URL"].value == "https://api.example.com"
    assert variables["API_URL"].type == "url"
    assert variables["API_SECRET"].type == "secret"
    assert variables["API_SECRET"].secret is True
    assert variables["API_SECRET"].value == ""
    assert variables["DB_PASSWORD"].value == "hunter2"
    assert variables["DB_PASSWORD"].secret is True  # sensitive name
    assert variables["REGION"].value == "us-east-1"
    assert variables["REGION"].line == 8


def test_parse_hash_inside_quotes_is_not_a_comment():
    (var,) = parse_env_example('GREETING="a # b"')
    assert var.value == "a # b"


def test_parse_double_quote_escapes():
    (var,) = parse_env_example(r'MSG="say \"hi\" \\ now"')
    assert var.value == 'say "hi" \\ now'


def test_parse_single_quotes_are_literal():
    (var,) = parse_env_example(r"RAW='a\nb'")
    assert var.value == r"a\nb"


def test_parse_empty_and_comment_only_text():
    assert parse_env_example("") == ()
    assert parse_env_example("# nothing\n\n   \n") == ()


def test_parse_unquoted_value_strips_whitespace_and_comment():
    (var,) = parse_env_example("NAME =  spaced   # note")
    assert var.name == "NAME"
    assert var.value == "spaced"


def test_parse_default_type_is_string_and_not_secret():
    (var,) = parse_env_example("HOST=localhost")
    assert var.type == "string"
    assert var.secret is False


def test_parse_annotation_is_case_insensitive():
    (var,) = parse_env_example("PORT=1 # TYPE: INT")
    assert var.type == "int"


@pytest.mark.parametrize(
    "text",
    [
        "NOEQUALS",
        "1BAD=value",
        'QUOTED="open',
        'QUOTED="closed" trailing',
        "KEY=1 # type: float",
        "A=1\nA=2",
    ],
)
def test_parse_errors_report_line_without_content(text):
    with pytest.raises(EnvExampleError) as info:
        parse_env_example(text)
    assert str(info.value).startswith("line ")


def test_parse_error_message_does_not_echo_value():
    with pytest.raises(EnvExampleError) as info:
        parse_env_example('TOKEN="abc123" junk')
    assert "abc123" not in str(info.value)


def test_parse_error_is_value_error_subclass():
    assert issubclass(EnvExampleError, ValueError)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)  # type: ignore[arg-type]


# --- valid configs ----------------------------------------------------------


def test_valid_candidate_passes():
    result = check_env_contract(TEMPLATE, GOOD)
    assert result.ok
    assert result.findings == ()
    assert format_findings(result) == "env contract: ok"


def test_extra_key_alongside_valid_config():
    candidate = dict(GOOD, EXTRA_FLAG="1")
    result = check_env_contract(TEMPLATE, candidate)
    assert kinds(result) == [("extra", "EXTRA_FLAG")]


# --- missing / extra keys ---------------------------------------------------


def test_missing_required_keys_reported():
    candidate = {k: v for k, v in GOOD.items() if k not in ("PORT", "REGION")}
    result = check_env_contract(TEMPLATE, candidate)
    assert kinds(result) == [("missing", "PORT"), ("missing", "REGION")]
    assert not result.ok


def test_empty_value_counts_as_missing():
    result = check_env_contract(TEMPLATE, dict(GOOD, APP_NAME=""))
    assert kinds(result) == [("missing", "APP_NAME")]


def test_extra_undocumented_keys_reported_sorted():
    candidate = dict(GOOD, ZZZ="1", AAA="2")
    result = check_env_contract(TEMPLATE, candidate)
    assert kinds(result) == [("extra", "AAA"), ("extra", "ZZZ")]


def test_findings_grouped_by_kind_order():
    candidate = {"PORT": "abc", "ZZZ": "1"}
    result = check_env_contract(TEMPLATE, candidate)
    assert [f.kind for f in result.findings] == ["missing"] * 6 + ["extra", "type"]


def test_extra_key_message_does_not_echo_value():
    result = check_env_contract("A=1", {"A": "1", "NEW_SECRET_X": "topsecretvalue"})
    assert "topsecretvalue" not in format_findings(result)


# --- type errors -------------------------------------------------------------


@pytest.mark.parametrize(
    "key,bad",
    [
        ("PORT", "80.5"),
        ("PORT", "eighty"),
        ("PORT", "8 0"),
        ("DEBUG", "maybe"),
        ("API_URL", "not a url"),
        ("API_URL", "example.com"),
        ("API_URL", "https://"),
    ],
)
def test_type_mismatch_reported(key, bad):
    result = check_env_contract(TEMPLATE, dict(GOOD, **{key: bad}))
    assert kinds(result) == [("type", key)]


@pytest.mark.parametrize(
    "key,good",
    [
        ("PORT", "-3"),
        ("PORT", "+7"),
        ("DEBUG", "TRUE"),
        ("DEBUG", "0"),
        ("DEBUG", "off"),
        ("API_URL", "postgres://db:5432/x"),
    ],
)
def test_valid_type_values_accepted(key, good):
    assert check_env_contract(TEMPLATE, dict(GOOD, **{key: good})).ok


def test_type_error_message_names_expected_type():
    result = check_env_contract(TEMPLATE, dict(GOOD, PORT="abc"))
    assert format_findings(result) == "[type] PORT: expected int, got 'abc'"


def test_string_type_accepts_anything_non_empty():
    assert check_env_contract("HOST=x", {"HOST": "  weird value  "}).ok


def test_candidate_must_be_mapping_of_strings():
    with pytest.raises(TypeError):
        check_env_contract(TEMPLATE, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_env_contract("A=1", {"A": 1})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        check_env_contract("A=1", {1: "x"})  # type: ignore[dict-item]


def test_template_error_propagates_from_check():
    with pytest.raises(EnvExampleError):
        check_env_contract("bad line", {})


# --- secret masking ---------------------------------------------------------


def test_sensitive_name_detection():
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("GITHUB_TOKEN")
    assert is_sensitive_name("api_key")
    assert is_sensitive_name("PRIVATE_KEY_PATH")
    assert not is_sensitive_name("PORT")


def test_mask_value():
    assert mask_value("PORT", "8080") == "'8080'"
    assert mask_value("PORT", "8080", secret=True) == MASK
    assert mask_value("API_TOKEN", "abc") == MASK


def test_secret_type_mismatch_never_shows_raw_value():
    template = "PORT=1 # type: int\nAPI_KEY=k"
    raw = "raw-secret-value-xyz"
    result = check_env_contract(template, {"PORT": "nope", "API_KEY": raw})
    text = format_findings(result)
    assert raw not in text
    assert "nope" in text


def test_sensitive_named_type_mismatch_masked():
    template = "ACCESS_PASSWORD=x # type: int"
    raw = "plain-but-sensitive"
    result = check_env_contract(template, {"ACCESS_PASSWORD": raw})
    assert [f.kind for f in result.findings] == ["type"]
    assert raw not in format_findings(result)
    assert MASK in format_findings(result)


def test_secret_annotated_variable_masked_on_type_error():
    template = "PORT=1 # type: int\nSIGNING=s # type: secret\nHOST_URL=h # type: url"
    raw = "not-a-url-but-secret"
    result = check_env_contract(
        template, {"PORT": "1", "SIGNING": raw, "HOST_URL": "bad url"}
    )
    assert kinds(result) == [("type", "HOST_URL")]
    assert raw not in format_findings(result)


def test_sensitive_name_type_error_masked_when_not_annotated():
    template = "RETRY_TOKEN=1 # type: int"
    raw = "abc-not-int-secret"
    text = format_findings(check_env_contract(template, {"RETRY_TOKEN": raw}))
    assert raw not in text
    assert MASK in text


def test_no_raw_secret_leaks_across_all_findings():
    template = (
        "DB_PASSWORD=pw # type: secret\n"
        "API_TOKEN=t\n"
        "RETRY_TOKEN=1 # type: int\n"
        "API_URL=u # type: url"
    )
    secrets = ["pw-leak-1", "tok-leak-2"]
    candidate = {
        "DB_PASSWORD": "",
        "API_TOKEN": secrets[1],
        "RETRY_TOKEN": secrets[0],
        "API_URL": "",
        "UNDOCUMENTED_SECRET": "extra-leak-3",
    }
    result = check_env_contract(template, candidate)
    text = format_findings(result)
    for raw in secrets + ["extra-leak-3"]:
        assert raw not in text
    assert ("missing", "DB_PASSWORD") in kinds(result)


def test_format_findings_joins_lines():
    result = check_env_contract("A=1\nB=2 # type: int", {"B": "x"})
    text = format_findings(result)
    assert text.splitlines() == [
        "[missing] A: required but not set",
        "[type] B: expected int, got 'x'",
    ]
