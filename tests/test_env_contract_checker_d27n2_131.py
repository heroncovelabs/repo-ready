import pytest

from repo_ready.env_contract_checker_d27n2_131 import (
    MASK,
    EnvEntry,
    mask_value,
    parse_env_example,
    validate_env_contract,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
HOMEPAGE="https://example.com/app" # type: url
DB_PASSWORD=changeme # type: secret
OPTIONAL_FLAG=yes # optional
export LOG_LEVEL='info'
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "HOMEPAGE": "https://example.com/app",
    "DB_PASSWORD": "hunter2-real",
    "LOG_LEVEL": "debug",
}


def kinds(findings):
    return [(f.kind, f.variable) for f in findings]


# --- parsing -----------------------------------------------------------------


def test_parse_skips_comments_and_blank_lines():
    entries = parse_env_example("# c\n\n   \nA=1\n")
    assert list(entries) == ["A"]
    assert entries["A"].line == 4


def test_parse_quoted_and_unquoted_values():
    entries = parse_env_example(
        'A="x y"\nB=\'lit\\n\'\nC=plain # trailing note\nD="esc \\" q"\n'
    )
    assert entries["A"].value == "x y"
    assert entries["B"].value == "lit\\n"
    assert entries["C"].value == "plain"
    assert entries["D"].value == 'esc " q'


def test_parse_quoted_value_with_inline_comment_and_hash_inside():
    entries = parse_env_example('A="a#b" # type: int\n')
    assert entries["A"].value == "a#b"
    assert entries["A"].type == "int"


def test_parse_hash_without_space_is_part_of_value():
    assert parse_env_example("A=x#y\n")["A"].value == "x#y"


def test_parse_export_prefix_and_empty_value():
    entries = parse_env_example("export A=1\nB=\nC=  \n")
    assert entries["A"].value == "1"
    assert entries["B"].value == ""
    assert entries["C"].value == ""


def test_parse_type_annotations_and_optional():
    entries = parse_env_example(TEMPLATE)
    assert entries["PORT"].type == "int"
    assert entries["DEBUG"].type == "bool"
    assert entries["HOMEPAGE"].type == "url"
    assert entries["DB_PASSWORD"].type == "secret"
    assert entries["APP_NAME"].type == "string"
    assert entries["OPTIONAL_FLAG"].required is False
    assert entries["APP_NAME"].required is True


def test_parse_first_definition_wins():
    entries = parse_env_example("A=1\nA=2\n")
    assert entries["A"].value == "1"
    assert entries["A"].line == 1


def test_parse_is_deterministic():
    assert parse_env_example(TEMPLATE) == parse_env_example(TEMPLATE)


def test_entry_secret_property():
    assert EnvEntry("X", "", "secret", True, 1).secret is True
    assert EnvEntry("API_TOKEN", "", "string", True, 1).secret is True
    assert EnvEntry("PORT", "", "int", True, 1).secret is False


@pytest.mark.parametrize(
    "text",
    [
        "just words\n",
        "1BAD=x\n",
        "A B=x\n",
        'A="open\n',
        'A="closed" trailing\n',
    ],
)
def test_parse_malformed_lines_raise_value_error(text):
    with pytest.raises(ValueError):
        parse_env_example(text)


def test_parse_unknown_type_annotation_raises():
    with pytest.raises(ValueError, match="unknown type"):
        parse_env_example("A=1 # type: float\n")


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)  # type: ignore[arg-type]


def test_parse_errors_do_not_echo_template_values():
    with pytest.raises(ValueError) as info:
        parse_env_example('DB_PASSWORD="supersecret\n')
    assert "supersecret" not in str(info.value)


# --- validation: valid and missing/extra ------------------------------------


def test_valid_config_has_no_findings():
    assert validate_env_contract(TEMPLATE, GOOD) == []


def test_optional_key_may_be_absent():
    assert validate_env_contract(TEMPLATE, GOOD) == []
    assert "OPTIONAL_FLAG" not in GOOD


def test_missing_required_keys_reported():
    candidate = {k: v for k, v in GOOD.items() if k not in ("APP_NAME", "DB_PASSWORD")}
    findings = validate_env_contract(TEMPLATE, candidate)
    assert kinds(findings) == [("missing", "APP_NAME"), ("missing", "DB_PASSWORD")]
    assert findings[0].message == "APP_NAME: required key is not set"


def test_extra_undocumented_keys_reported():
    candidate = dict(GOOD, ZZ_EXTRA="1", AA_EXTRA="2")
    findings = validate_env_contract(TEMPLATE, candidate)
    assert kinds(findings) == [("extra", "AA_EXTRA"), ("extra", "ZZ_EXTRA")]


def test_empty_candidate_reports_all_required():
    findings = validate_env_contract(TEMPLATE, {})
    missing = [f.variable for f in findings if f.kind == "missing"]
    assert missing == sorted(["APP_NAME", "PORT", "DEBUG", "HOMEPAGE", "DB_PASSWORD", "LOG_LEVEL"])


def test_findings_sorted_by_kind_then_name():
    findings = validate_env_contract(TEMPLATE, {"PORT": "x", "ZED": "1", "ABC": "2"})
    assert [f.kind for f in findings] == sorted(
        [f.kind for f in findings], key=["missing", "extra", "type_mismatch"].index
    )
    extras = [f.variable for f in findings if f.kind == "extra"]
    assert extras == sorted(extras)


def test_candidate_must_be_mapping():
    with pytest.raises(TypeError):
        validate_env_contract(TEMPLATE, ["APP_NAME=demo"])  # type: ignore[arg-type]


def test_candidate_value_must_be_str():
    with pytest.raises(TypeError, match="must be a str"):
        validate_env_contract(TEMPLATE, dict(GOOD, PORT=8080))  # type: ignore[dict-item]


# --- validation: type errors -------------------------------------------------


@pytest.mark.parametrize(
    "variable,bad",
    [
        ("PORT", "eighty"),
        ("PORT", ""),
        ("PORT", "1.5"),
        ("DEBUG", "maybe"),
        ("HOMEPAGE", "example.com"),
        ("HOMEPAGE", "ftp://example.com"),
        ("HOMEPAGE", "https://"),
    ],
)
def test_type_mismatch_detected(variable, bad):
    findings = validate_env_contract(TEMPLATE, dict(GOOD, **{variable: bad}))
    assert kinds(findings) == [("type_mismatch", variable)]


@pytest.mark.parametrize(
    "variable,good",
    [
        ("PORT", "-3"),
        ("PORT", "+7"),
        ("DEBUG", "FALSE"),
        ("DEBUG", "0"),
        ("HOMEPAGE", "http://localhost:8000"),
    ],
)
def test_valid_typed_values_accepted(variable, good):
    assert validate_env_contract(TEMPLATE, dict(GOOD, **{variable: good})) == []


def test_empty_secret_is_type_mismatch():
    findings = validate_env_contract(TEMPLATE, dict(GOOD, DB_PASSWORD=""))
    assert kinds(findings) == [("type_mismatch", "DB_PASSWORD")]
    assert MASK in findings[0].message


def test_empty_string_is_valid_for_string_type():
    assert validate_env_contract("A=x\n", {"A": ""}) == []


# --- masking -----------------------------------------------------------------


def test_secret_value_never_appears_in_type_mismatch():
    raw = "not-a-url-but-secret-material"
    template = "API_TOKEN=x # type: url\nHOMEPAGE=x # type: url\n"
    findings = validate_env_contract(template, {"API_TOKEN": raw, "HOMEPAGE": raw})
    assert kinds(findings) == [("type_mismatch", "API_TOKEN"), ("type_mismatch", "HOMEPAGE")]
    assert raw not in findings[0].message
    assert f"HOMEPAGE: expected url, got {raw!r}" == findings[1].message


def test_secret_typed_value_masked_in_mismatch():
    template = "CERT=x # type: secret\n"
    findings = validate_env_contract(template, {"CERT": ""})
    assert findings[0].message == f"CERT: expected secret, got {MASK}"


def test_sensitive_named_value_masked_in_type_mismatch():
    template = "DB_PORT=5432 # type: int\nSECRET_PORT=1 # type: int\n"
    raw = "p@ss-word-value"
    findings = validate_env_contract(template, {"DB_PORT": "x", "SECRET_PORT": raw})
    messages = " ".join(f.message for f in findings)
    assert raw not in messages
    assert "DB_PORT: expected int, got 'x'" in messages
    assert f"SECRET_PORT: expected int, got {MASK}" in messages


def test_no_findings_leak_raw_secret_for_any_kind():
    raw = "LEAK-ME-123"
    template = "DB_PASSWORD=x\nTOKEN_URL=x # type: url\n"
    findings = validate_env_contract(
        template, {"TOKEN_URL": raw, "EXTRA_API_KEY": raw}
    )
    text = "\n".join(f.message for f in findings)
    assert raw not in text
    assert kinds(findings) == [
        ("missing", "DB_PASSWORD"),
        ("extra", "EXTRA_API_KEY"),
        ("type_mismatch", "TOKEN_URL"),
    ]


@pytest.mark.parametrize(
    "name",
    ["DB_PASSWORD", "passwd_x", "MY_SECRET", "GITHUB_TOKEN", "PRIVATE_KEY_PATH",
     "STRIPE_API_KEY", "AWS_ACCESS_KEY_ID", "DB_CREDENTIAL"],
)
def test_sensitive_names_are_masked(name):
    assert mask_value(name, "raw", "string") == MASK


def test_non_sensitive_names_show_value():
    assert mask_value("PORT", "80", "int") == repr("80")


def test_mask_value_secret_type_forces_mask():
    assert mask_value("PLAIN", "raw", "secret") == MASK
