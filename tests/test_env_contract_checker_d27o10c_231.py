import dataclasses

import pytest

from repo_ready.env_contract_checker_d27o10c_231 import (
    MASK,
    ContractReport,
    EnvContractError,
    EnvSpec,
    TypeMismatch,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_candidate,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://api.example.com/v1" # type: url
DATABASE_URL=
SESSION_KEY=  # type: secret
export REGION='us-east-1'
GREETING="hello # not a comment"
"""

SECRET_VALUE = "hunter2-very-secret"


# --- C1: parsing -----------------------------------------------------------

def test_parse_ignores_blank_lines_and_full_line_comments():
    specs = parse_env_example("\n# only a comment\n\nA=1\n")
    assert list(specs) == ["A"]


def test_parse_unquoted_value_strips_inline_comment():
    specs = parse_env_example("PORT=8080  # the port\n")
    assert specs["PORT"].default == "8080"


def test_parse_double_and_single_quoted_values():
    specs = parse_env_example(EXAMPLE)
    assert specs["API_URL"].default == "https://api.example.com/v1"
    assert specs["REGION"].default == "us-east-1"


def test_parse_hash_inside_quotes_is_literal():
    specs = parse_env_example(EXAMPLE)
    assert specs["GREETING"].default == "hello # not a comment"


def test_parse_export_prefix_is_accepted():
    specs = parse_env_example("export REGION=eu\n")
    assert specs["REGION"].name == "REGION"
    assert specs["REGION"].default == "eu"


def test_parse_inline_type_annotations():
    specs = parse_env_example(EXAMPLE)
    assert specs["PORT"].type == "int"
    assert specs["DEBUG"].type == "bool"
    assert specs["API_URL"].type == "url"
    assert specs["SESSION_KEY"].type == "secret"


def test_parse_unannotated_key_defaults_to_str():
    assert parse_env_example("NAME=x\n")["NAME"].type == "str"


def test_parse_empty_value_is_required_and_non_empty_is_optional():
    specs = parse_env_example(EXAMPLE)
    assert specs["DATABASE_URL"].required is True
    assert specs["APP_NAME"].required is False


def test_parse_records_line_numbers():
    specs = parse_env_example("# c\n\nA=1\nB=2\n")
    assert specs["A"].line == 3
    assert specs["B"].line == 4


def test_parse_type_annotation_is_case_insensitive():
    assert parse_env_example("N=1 # TYPE: INT\n")["N"].type == "int"


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="line 1.*unknown type annotation 'float'"):
        parse_env_example("N=1 # type: float\n")


def test_parse_rejects_duplicate_keys():
    with pytest.raises(EnvContractError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_line_without_equals():
    with pytest.raises(EnvContractError, match="expected KEY=value"):
        parse_env_example("JUST_A_WORD\n")


def test_parse_rejects_invalid_key_name():
    with pytest.raises(EnvContractError, match="invalid key name"):
        parse_env_example("1BAD=x\n")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(EnvContractError, match="unterminated quoted value"):
        parse_env_example('A="oops\n')


def test_parse_rejects_text_after_closing_quote():
    with pytest.raises(EnvContractError, match="after quoted value"):
        parse_env_example('A="x" trailing\n')


def test_spec_is_frozen():
    spec = parse_env_example("A=1\n")["A"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.required = True  # type: ignore[misc]


# --- C2: validation --------------------------------------------------------

VALID_CANDIDATE = {
    "APP_NAME": "svc",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_URL": "http://localhost:9000",
    "DATABASE_URL": "postgres://db/main",
    "SESSION_KEY": "abc123",
    "REGION": "eu-west-1",
    "GREETING": "hi",
}


def test_valid_config_is_ok():
    report = check_env_contract(EXAMPLE, VALID_CANDIDATE)
    assert report == ContractReport()
    assert report.ok
    assert report.render() == []


def test_optional_keys_may_be_omitted():
    candidate = {k: v for k, v in VALID_CANDIDATE.items() if k not in {"APP_NAME", "REGION", "GREETING"}}
    assert check_env_contract(EXAMPLE, candidate).ok


def test_missing_required_key_is_reported():
    candidate = dict(VALID_CANDIDATE)
    del candidate["DATABASE_URL"]
    report = check_env_contract(EXAMPLE, candidate)
    assert report.missing == ("DATABASE_URL",)
    assert not report.ok


def test_required_key_with_blank_value_counts_as_missing():
    candidate = dict(VALID_CANDIDATE, DATABASE_URL="   ")
    assert check_env_contract(EXAMPLE, candidate).missing == ("DATABASE_URL",)


def test_blank_optional_value_is_not_an_error():
    candidate = dict(VALID_CANDIDATE, PORT="")
    assert check_env_contract(EXAMPLE, candidate).ok


def test_extra_undocumented_key_is_reported():
    candidate = dict(VALID_CANDIDATE, UNDOCUMENTED="1")
    report = check_env_contract(EXAMPLE, candidate)
    assert report.extra == ("UNDOCUMENTED",)
    assert report.missing == ()
    assert not report.ok


def test_extra_keys_are_sorted():
    report = validate_candidate({}, {"Z": "1", "A": "2"})
    assert report.extra == ("A", "Z")


def test_missing_and_extra_are_both_reported():
    candidate = {"DATABASE_URL": "x", "STRAY": "y"}
    report = check_env_contract(EXAMPLE, candidate)
    assert "APP_NAME" not in report.missing
    assert report.extra == ("STRAY",)
    # DATABASE_URL is supplied; SESSION_KEY (empty template value) is required and absent.
    assert report.missing == ("SESSION_KEY",)


def test_int_type_mismatch_is_reported():
    report = check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, PORT="eighty"))
    assert [e.name for e in report.type_errors] == ["PORT"]
    assert report.type_errors[0].expected == "int"


def test_int_accepts_signed_values():
    assert check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, PORT="-3")).ok
    assert check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, PORT="+3")).ok


def test_int_rejects_float():
    assert not check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, PORT="1.5")).ok


@pytest.mark.parametrize("value", ["true", "False", "1", "0", "yes", "NO", "on", "off"])
def test_bool_accepts_known_spellings(value):
    assert check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, DEBUG=value)).ok


def test_bool_type_mismatch_is_reported():
    report = check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, DEBUG="maybe"))
    assert [e.name for e in report.type_errors] == ["DEBUG"]
    assert report.type_errors[0].expected == "bool"


def test_url_type_mismatch_is_reported():
    report = check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, API_URL="not a url"))
    assert [e.name for e in report.type_errors] == ["API_URL"]
    assert report.type_errors[0].expected == "url"


def test_url_without_host_is_rejected():
    assert not check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, API_URL="https:///path")).ok


def test_str_type_accepts_anything():
    assert check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, APP_NAME="!!! anything")).ok


def test_type_errors_are_sorted_by_key():
    report = check_env_contract(EXAMPLE, dict(VALID_CANDIDATE, PORT="x", DEBUG="y"))
    assert [e.name for e in report.type_errors] == ["DEBUG", "PORT"]


def test_render_lists_each_problem_kind():
    candidate = {"PORT": "x", "EXTRA": "1"}
    lines = check_env_contract(EXAMPLE, candidate).render()
    assert "missing required key: API_URL" not in lines
    assert "missing required key: DATABASE_URL" in lines
    assert "extra undocumented key: EXTRA" in lines
    assert "type error: PORT: expected int, got 'x'" in lines


def test_validate_candidate_accepts_pre_parsed_spec():
    spec = parse_env_example("A=1 # type: int\n")
    assert validate_candidate(spec, {"A": "2"}).ok


def test_report_is_frozen():
    report = ContractReport()
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.missing = ("X",)  # type: ignore[misc]


# --- C3: secret masking ----------------------------------------------------

def test_is_sensitive_name_matches_credential_like_names():
    for name in ["DB_PASSWORD", "api-key", "APIKEY", "AUTH_TOKEN", "client_secret", "PRIVATE_KEY", "SESSION_ID"]:
        assert is_sensitive_name(name), name


def test_is_sensitive_name_ignores_ordinary_names():
    for name in ["PORT", "APP_NAME", "REGION", "DEBUG"]:
        assert not is_sensitive_name(name), name


def test_mask_value_hides_secret_and_shows_plain_value():
    assert mask_value("abc", secret=True) == MASK
    assert mask_value("abc", secret=False) == "'abc'"


def test_secret_annotated_key_is_secret():
    assert parse_env_example("SESSION_KEY= # type: secret\n")["SESSION_KEY"].secret


def test_sensitive_named_key_is_secret_without_annotation():
    assert parse_env_example("DB_PASSWORD=\n")["DB_PASSWORD"].secret


def test_plain_key_is_not_secret():
    assert not parse_env_example("PORT=1\n")["PORT"].secret


def test_secret_type_mismatch_never_renders_raw_value():
    text = "API_TOKEN=  # type: int\n"
    report = check_env_contract(text, {"API_TOKEN": SECRET_VALUE})
    assert len(report.type_errors) == 1
    rendered = "\n".join(report.render())
    assert SECRET_VALUE not in rendered
    assert MASK in rendered


def test_sensitive_named_type_mismatch_never_renders_raw_value():
    text = "DB_PASSWORD=  # type: int\n"
    report = check_env_contract(text, {"DB_PASSWORD": SECRET_VALUE})
    rendered = "\n".join(report.render())
    assert SECRET_VALUE not in rendered


def test_secret_annotated_key_with_bad_value_is_masked_in_render():
    text = "SESSION_KEY=  # type: secret\nPORT=1 # type: int\n"
    report = check_env_contract(text, {"SESSION_KEY": SECRET_VALUE, "PORT": "x"})
    assert report.missing == ()
    assert [e.name for e in report.type_errors] == ["PORT"]
    assert SECRET_VALUE not in "\n".join(report.render())


def test_extra_secret_named_key_is_not_leaked():
    report = check_env_contract("A=1\n", {"A": "1", "STRIPE_SECRET": SECRET_VALUE})
    rendered = "\n".join(report.render())
    assert report.extra == ("STRIPE_SECRET",)
    assert SECRET_VALUE not in rendered


def test_secret_default_is_not_shown_by_repr():
    spec = parse_env_example("API_TOKEN=default-token-value # type: secret\n")["API_TOKEN"]
    assert "default-token-value" not in repr(spec)
    assert spec.default == "default-token-value"


def test_type_mismatch_repr_hides_secret_value():
    mismatch = TypeMismatch(name="API_TOKEN", expected="int", value=SECRET_VALUE, secret=True)
    assert SECRET_VALUE not in repr(mismatch)
    assert SECRET_VALUE not in mismatch.describe()


def test_plain_type_mismatch_shows_value_for_debugging():
    mismatch = TypeMismatch(name="PORT", expected="int", value="x", secret=False)
    assert mismatch.describe() == "PORT: expected int, got 'x'"


def test_envspec_secret_property_for_explicit_secret_type():
    spec = EnvSpec(name="ANYTHING", type="secret")
    assert spec.secret
