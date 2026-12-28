import pytest

from repo_ready.env_contract_checker_d27n2_143 import (
    MASK,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL="postgres://user@localhost/db" # type: url
API_TOKEN=changeme # type: secret
export REGION='eu-west-1'
"""

VALID = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "https://db.example.com/x",
    "API_TOKEN": "s3cr3t-value",
    "REGION": "us-east-1",
}


def kinds(findings):
    return [(f.kind, f.variable) for f in findings]


# --- parsing -----------------------------------------------------------------


def test_parse_declarations_and_types():
    decls = parse_env_example(TEMPLATE)
    assert sorted(decls) == [
        "API_TOKEN",
        "APP_NAME",
        "DATABASE_URL",
        "DEBUG",
        "PORT",
        "REGION",
    ]
    assert decls["PORT"].type == "int"
    assert decls["DEBUG"].type == "bool"
    assert decls["DATABASE_URL"].type == "url"
    assert decls["API_TOKEN"].type == "secret"
    assert decls["APP_NAME"].type == "string"
    assert decls["REGION"].line == 7
    assert decls["APP_NAME"].line == 2


def test_parse_quoted_values_keep_hash_and_strip_quotes():
    decls = parse_env_example('A="x # y"\nB=\'z\'\nC=v#frag\n')
    assert set(decls) == {"A", "B", "C"}


def test_parse_inline_comment_not_part_of_value_and_annotation_case():
    decls = parse_env_example("PORT=1 # TYPE: INT\n")
    assert decls["PORT"].type == "int"


def test_parse_ignores_plain_comments_and_blank_lines():
    decls = parse_env_example("\n# just a note\n\nNAME=x # not a type\n")
    assert decls["NAME"].type == "string"


def test_parse_first_definition_wins():
    decls = parse_env_example("A=1 # type: int\nA=x\n")
    assert decls["A"].type == "int"
    assert decls["A"].line == 1


def test_parse_secret_flag_from_annotation_and_name():
    decls = parse_env_example("PLAIN=x # type: secret\nDB_PASSWORD=x\nHOST=h\n")
    assert decls["PLAIN"].secret is True
    assert decls["DB_PASSWORD"].secret is True
    assert decls["HOST"].secret is False


def test_parse_empty_template():
    assert parse_env_example("") == {}


@pytest.mark.parametrize(
    "text",
    [
        "NOEQUALS\n",
        "1BAD=x\n",
        "BAD-NAME=x\n",
        "A=\"unterminated\n",
        "A='x' trailing\n",
        "A=x # type: float\n",
    ],
)
def test_parse_malformed_lines_raise(text):
    with pytest.raises(ValueError):
        parse_env_example(text)


def test_parse_error_message_hides_values():
    with pytest.raises(ValueError) as exc:
        parse_env_example("API_KEY=hunter2 trailing\nBROKEN\nX=\"oops\n")
    assert "hunter2" not in str(exc.value)
    assert "line 2" in str(exc.value)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)  # type: ignore[arg-type]


# --- validation: valid and missing/extra -------------------------------------


def test_valid_config_has_no_findings():
    assert check_env_contract(TEMPLATE, VALID) == []


def test_missing_required_keys_are_errors():
    candidate = dict(VALID)
    del candidate["PORT"]
    candidate["REGION"] = ""
    findings = check_env_contract(TEMPLATE, candidate)
    assert kinds(findings) == [("missing", "PORT"), ("missing", "REGION")]
    assert all(f.severity == "error" for f in findings)
    assert findings[0].message == "PORT is required but not set"


def test_extra_undocumented_keys_are_warnings():
    candidate = dict(VALID, UNKNOWN="1", ZZZ_TOKEN="abc")
    findings = check_env_contract(TEMPLATE, candidate)
    assert kinds(findings) == [("extra", "UNKNOWN"), ("extra", "ZZZ_TOKEN")]
    assert all(f.severity == "warning" for f in findings)
    assert "abc" not in " ".join(f.message for f in findings)


def test_findings_sorted_by_kind_then_variable():
    candidate = {"Z_EXTRA": "1", "A_EXTRA": "2", "PORT": "x"}
    findings = check_env_contract(TEMPLATE, candidate)
    assert [f.kind for f in findings] == sorted(
        [f.kind for f in findings], key=["missing", "type", "extra"].index
    )
    extras = [f.variable for f in findings if f.kind == "extra"]
    assert extras == ["A_EXTRA", "Z_EXTRA"]


def test_empty_template_flags_every_candidate_key_as_extra():
    findings = check_env_contract("", {"B": "1", "A": "2"})
    assert kinds(findings) == [("extra", "A"), ("extra", "B")]


def test_empty_candidate_reports_all_as_missing():
    findings = check_env_contract(TEMPLATE, {})
    assert [f.kind for f in findings] == ["missing"] * 6


# --- type errors -------------------------------------------------------------


@pytest.mark.parametrize(
    "name,bad",
    [
        ("PORT", "eighty"),
        ("PORT", "80.5"),
        ("PORT", "1e3"),
        ("DEBUG", "maybe"),
        ("DATABASE_URL", "not a url"),
        ("DATABASE_URL", "localhost:5432"),
    ],
)
def test_type_mismatch_reported(name, bad):
    findings = check_env_contract(TEMPLATE, dict(VALID, **{name: bad}))
    assert kinds(findings) == [("type", name)]
    assert findings[0].severity == "error"
    assert f"must be" in findings[0].message


@pytest.mark.parametrize("good", ["0", "-7", "+3", " 12 "])
def test_int_accepts(good):
    assert check_env_contract(TEMPLATE, dict(VALID, PORT=good)) == []


@pytest.mark.parametrize("good", ["true", "FALSE", "yes", "no", "1", "0"])
def test_bool_accepts(good):
    assert check_env_contract(TEMPLATE, dict(VALID, DEBUG=good)) == []


def test_non_string_candidate_values_raise():
    with pytest.raises(TypeError):
        check_env_contract(TEMPLATE, {"PORT": 8080})  # type: ignore[dict-item]


def test_non_mapping_candidate_raises():
    with pytest.raises(TypeError):
        check_env_contract(TEMPLATE, ["PORT=1"])  # type: ignore[arg-type]


def test_non_string_template_raises():
    with pytest.raises(TypeError):
        check_env_contract(None, {})  # type: ignore[arg-type]


# --- secret masking ----------------------------------------------------------


def test_secret_type_mismatch_never_shows_value():
    # A secret-annotated key is a string type, so it never mismatches; the
    # type-mismatch path must still mask a secret-named key with a bad int.
    template = "DB_PASSWORD=x # type: int\n"
    findings = check_env_contract(template, {"DB_PASSWORD": "hunter2hunter2"})
    assert kinds(findings) == [("type", "DB_PASSWORD")]
    assert "hunter2" not in findings[0].message
    assert MASK in findings[0].message


def test_secret_annotated_value_never_appears_in_any_finding():
    template = "API_TOKEN=x # type: secret\nPORT=1 # type: int\n"
    findings = check_env_contract(
        template, {"API_TOKEN": "topsecret-abc", "PORT": "nope-xyz"}
    )
    text = repr(findings)
    assert "topsecret-abc" not in text
    assert "nope-xyz" in text  # non-secret value may be shown


def test_sensitive_named_value_masked_in_type_error():
    template = "AUTH_KEY=x # type: bool\n"
    findings = check_env_contract(template, {"AUTH_KEY": "raw-key-value"})
    assert "raw-key-value" not in repr(findings)
    assert findings[0].message.endswith(f"got '{MASK}'")


def test_extra_secret_key_name_only():
    findings = check_env_contract("", {"STRIPE_SECRET": "sk_live_123"})
    assert "sk_live_123" not in repr(findings)
    assert findings[0].variable == "STRIPE_SECRET"


def test_mask_value_helper():
    decls = parse_env_example("TOKEN_X=a\nHOST=h\n")
    assert mask_value(decls["TOKEN_X"], "abc") == MASK
    assert mask_value(decls["HOST"], "abc") == "abc"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("DB_PASSWORD", True),
        ("github_token", True),
        ("API_KEY", True),
        ("PRIVATE_URL", True),
        ("SECRET", True),
        ("HOST", False),
        ("PORT", False),
    ],
)
def test_is_sensitive_name(name, expected):
    assert is_sensitive_name(name) is expected
