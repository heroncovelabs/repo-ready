import pytest

from repo_ready.env_contract_checker_d27o9a_018 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# application settings
APP_NAME=demo
export PORT=8080 # type: int
DEBUG="false" # type: bool
API_URL='https://api.example.com' # type: url
SESSION_KEY=changeme # type: secret
PLAIN="a # not a comment"
"""


def _candidate(**overrides):
    base = {
        "APP_NAME": "demo",
        "PORT": "8080",
        "DEBUG": "false",
        "API_URL": "https://api.example.com",
        "SESSION_KEY": "s3cr3t-value",
        "PLAIN": "a # not a comment",
    }
    base.update(overrides)
    return base


# --- parsing -------------------------------------------------------------

def test_parse_reads_names_values_lines_and_annotations():
    entries = {e.name: e for e in parse_env_example(TEMPLATE)}
    assert set(entries) == {"APP_NAME", "PORT", "DEBUG", "API_URL", "SESSION_KEY", "PLAIN"}
    assert entries["PORT"].value == "8080"
    assert entries["PORT"].annotation == "int"
    assert entries["PORT"].line == 3
    assert entries["DEBUG"].value == "false"
    assert entries["DEBUG"].annotation == "bool"
    assert entries["API_URL"].value == "https://api.example.com"
    assert entries["API_URL"].annotation == "url"
    assert entries["SESSION_KEY"].annotation == "secret"
    assert entries["SESSION_KEY"].secret is True
    assert entries["APP_NAME"].annotation is None
    assert entries["APP_NAME"].secret is False


def test_parse_keeps_hash_inside_quotes():
    entries = {e.name: e for e in parse_env_example(TEMPLATE)}
    assert entries["PLAIN"].value == "a # not a comment"


def test_parse_skips_blank_and_comment_lines():
    assert parse_env_example("\n# only a comment\n   \n") == []


def test_parse_empty_value_and_unannotated_inline_comment():
    entries = parse_env_example("EMPTY=\nNOTE=x # just a note\n")
    assert entries[0].value == ""
    assert entries[1].value == "x"
    assert entries[1].annotation is None


def test_parse_ignores_unknown_annotation():
    entries = parse_env_example("FOO=bar # type: float\n")
    assert entries[0].annotation is None


def test_parse_single_quoted_value_with_annotation():
    entries = parse_env_example("NAME='x y' # type: secret\n")
    assert entries[0].value == "x y"
    assert entries[0].annotation == "secret"


@pytest.mark.parametrize(
    "text, message",
    [
        ("just words\n", "line 1: malformed entry"),
        ("OK=1\n1BAD=2\n", "line 2: malformed entry"),
        ("BAD NAME=2\n", "line 1: malformed entry"),
        ("A=1\nA=2\n", "line 2: duplicate key"),
        ("X=\"open\n", "line 1: unterminated quoted value"),
        ("X='one' extra\n", "line 1: unexpected text after quoted value"),
    ],
)
def test_parse_errors_name_line_only(text, message):
    with pytest.raises(ValueError) as info:
        parse_env_example(text)
    assert str(info.value) == message


def test_parse_error_does_not_echo_line_contents():
    with pytest.raises(ValueError) as info:
        parse_env_example("not-a-key sk-LEAKME\n")
    assert "LEAKME" not in str(info.value)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)


# --- valid configs -------------------------------------------------------

def test_valid_candidate_is_ok():
    result = check_env_contract(parse_env_example(TEMPLATE), _candidate())
    assert result.ok
    assert result.findings == []
    assert result.render() == "env contract: ok"


def test_empty_template_and_empty_candidate_is_ok():
    assert check_env_contract([], {}).ok


def test_bool_accepts_several_spellings():
    entries = parse_env_example("FLAG=x # type: bool\n")
    for spelling in ("true", "FALSE", "1", "0", "yes", "no", "On", "off"):
        assert check_env_contract(entries, {"FLAG": spelling}).ok, spelling


def test_int_accepts_signed_numbers():
    entries = parse_env_example("N=0 # type: int\n")
    for spelling in ("0", "-12", "+7"):
        assert check_env_contract(entries, {"N": spelling}).ok, spelling


# --- missing / extra -----------------------------------------------------

def test_missing_required_keys_reported_sorted():
    result = check_env_contract(parse_env_example(TEMPLATE), {"APP_NAME": "demo"})
    missing = [f.variable for f in result.findings if f.kind == "missing"]
    assert missing == ["API_URL", "DEBUG", "PLAIN", "PORT", "SESSION_KEY"]
    assert not result.ok


def test_extra_undocumented_keys_reported():
    result = check_env_contract(
        parse_env_example(TEMPLATE), _candidate(ZED="1", ALPHA="2")
    )
    extra = [f.variable for f in result.findings if f.kind == "extra"]
    assert extra == ["ALPHA", "ZED"]
    assert all(f.kind == "extra" for f in result.findings)


def test_findings_ordered_by_kind_then_name():
    result = check_env_contract(
        parse_env_example("B=1 # type: int\nA=1 # type: int\n"),
        {"B": "x", "Z": "1"},
    )
    assert [(f.kind, f.variable) for f in result.findings] == [
        ("missing", "A"),
        ("extra", "Z"),
        ("type", "B"),
    ]


def test_extra_message_never_shows_value():
    result = check_env_contract([], {"MYSTERY": "visible-value-xyz"})
    assert "visible-value-xyz" not in result.render()


# --- type errors --------------------------------------------------------

@pytest.mark.parametrize(
    "annotation, bad",
    [
        ("int", "12ab"),
        ("int", ""),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "https://"),
        ("secret", "   "),
    ],
)
def test_type_mismatch_reported(annotation, bad):
    entries = parse_env_example(f"KEY=x # type: {annotation}\n")
    result = check_env_contract(entries, {"KEY": bad})
    assert [f.kind for f in result.findings] == ["type"]
    assert result.findings[0].variable == "KEY"
    assert not result.ok


def test_type_mismatch_message_shows_non_secret_value():
    entries = parse_env_example("PORT=1 # type: int\n")
    result = check_env_contract(entries, {"PORT": "abc"})
    assert "expected int" in result.findings[0].message
    assert "'abc'" in result.findings[0].message


def test_type_mismatch_on_sensitive_name_is_masked():
    entries = parse_env_example("DB_PASSWORD=x # type: int\n")
    result = check_env_contract(entries, {"DB_PASSWORD": "hunter2-raw"})
    assert [f.kind for f in result.findings] == ["type"]
    assert "hunter2-raw" not in result.render()
    assert MASK in result.findings[0].message


def test_unannotated_variables_are_not_type_checked():
    entries = parse_env_example("ANY=x\n")
    assert check_env_contract(entries, {"ANY": ""}).ok


def test_mixed_problems_all_reported():
    result = check_env_contract(
        parse_env_example(TEMPLATE),
        _candidate(PORT="nope", SESSION_KEY="", EXTRA="1"),
    )
    kinds = sorted((f.kind, f.variable) for f in result.findings)
    assert kinds == [("extra", "EXTRA"), ("type", "PORT"), ("type", "SESSION_KEY")]


# --- secret masking -----------------------------------------------------

@pytest.mark.parametrize(
    "name, sensitive",
    [
        ("SESSION_KEY", False),
        ("GITHUB_TOKEN", True),
        ("DB_PASSWORD", True),
        ("DB_PASSWD", True),
        ("STRIPE_API_KEY", True),
        ("STRIPE_APIKEY", True),
        ("PRIVATE_PEM", True),
        ("OAUTH_CREDENTIAL", True),
        ("AUTH_HEADER", True),
        ("APP_NAME", False),
    ],
)
def test_sensitive_name_detection(name, sensitive):
    assert is_sensitive_name(name) is sensitive


def test_secret_annotation_masked_in_masked_helper():
    entries = parse_env_example("SESSION_KEY=x # type: secret\n")
    result = check_env_contract(entries, {"SESSION_KEY": "raw-secret-123"})
    assert result.masked("SESSION_KEY") == MASK
    assert "raw-secret-123" not in result.render()


def test_sensitive_named_value_masked_without_annotation():
    entries = parse_env_example("GITHUB_TOKEN=\n")
    result = check_env_contract(entries, {"GITHUB_TOKEN": "ghp_raw_value"})
    assert result.ok
    assert result.masked("GITHUB_TOKEN") == MASK
    assert "ghp_raw_value" not in result.render()


def test_plain_value_is_not_masked():
    entries = parse_env_example("APP_NAME=x\n")
    result = check_env_contract(entries, {"APP_NAME": "demo"})
    assert result.masked("APP_NAME") == "demo"


def test_masked_unknown_name_returns_empty():
    result = check_env_contract([], {})
    assert result.masked("NOPE") == ""


def test_secret_values_absent_from_full_render():
    entries = parse_env_example(
        "SESSION_KEY=x # type: secret\nAPI_TOKEN=y # type: int\n"
    )
    result = check_env_contract(
        entries,
        {"SESSION_KEY": "", "API_TOKEN": "tok-raw-999", "EXTRA_SECRET": "xyz-raw"},
    )
    text = result.render()
    for raw in ("tok-raw-999", "xyz-raw"):
        assert raw not in text
    assert "SESSION_KEY" in text


# --- argument validation ------------------------------------------------

def test_candidate_must_be_mapping():
    with pytest.raises(TypeError):
        check_env_contract([], None)


def test_candidate_values_must_be_str():
    with pytest.raises(TypeError):
        check_env_contract([], {"A": 1})


def test_candidate_keys_must_be_str():
    with pytest.raises(TypeError):
        check_env_contract([], {1: "a"})
