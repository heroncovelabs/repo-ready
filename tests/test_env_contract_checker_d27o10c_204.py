import pytest

from repo_ready.env_contract_checker_d27o10c_204 import (
    MASK,
    ContractReport,
    EnvContractError,
    EnvContractSpec,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain string with default
DEBUG=false  # type: bool
PORT=8080 # type: int
DATABASE_URL= # type: url
export API_TOKEN= # type: secret
SMTP_PASSWORD=
GREETING="hello # world"
QUOTED='single quoted'  # type: url
"""


def spec() -> EnvContractSpec:
    return parse_env_example(EXAMPLE)


def valid_candidate() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "DEBUG": "true",
        "PORT": "8080",
        "DATABASE_URL": "postgres://db.internal:5432/app",
        "API_TOKEN": "tok-live-123",
        "SMTP_PASSWORD": "pw-live-456",
        "GREETING": "hi",
        "QUOTED": "https://example.com/x",
    }


# ---- C1: parsing -------------------------------------------------------------


def test_parse_collects_all_documented_names_sorted():
    assert spec().names() == (
        "API_TOKEN",
        "APP_NAME",
        "DATABASE_URL",
        "DEBUG",
        "GREETING",
        "PORT",
        "QUOTED",
        "SMTP_PASSWORD",
    )


def test_parse_skips_comments_and_blank_lines_and_records_line_numbers():
    assert spec()["APP_NAME"].line == 2
    assert spec()["QUOTED"].line == 9


def test_parse_reads_int_bool_url_and_secret_annotations():
    s = spec()
    assert s["PORT"].type == "int"
    assert s["DEBUG"].type == "bool"
    assert s["DATABASE_URL"].type == "url"
    assert s["API_TOKEN"].type == "secret"
    assert s["API_TOKEN"].secret is True


def test_parse_inline_comment_does_not_become_value():
    s = spec()
    assert s["APP_NAME"].required is False
    assert s["PORT"].required is False


def test_parse_quoted_value_keeps_hash_inside_quotes():
    s = spec()
    assert s["GREETING"].type is None
    assert s["GREETING"].required is False


def test_parse_quoted_value_with_annotation_after_quote():
    assert spec()["QUOTED"].type == "url"


def test_parse_empty_value_marks_required():
    s = spec()
    assert s["DATABASE_URL"].required is True
    assert s["API_TOKEN"].required is True
    assert s["SMTP_PASSWORD"].required is True


def test_parse_export_prefix_is_accepted():
    assert "API_TOKEN" in spec()


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example("A=1 # type: float\n")


def test_parse_rejects_duplicate_keys():
    with pytest.raises(EnvContractError, match="duplicate"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_malformed_line():
    with pytest.raises(EnvContractError, match="line 2"):
        parse_env_example("A=1\nthis is not an assignment\n")


def test_parse_rejects_unterminated_quote_without_echoing_content():
    with pytest.raises(EnvContractError) as info:
        parse_env_example('A="sk-leaked-value\n')
    assert "sk-leaked-value" not in str(info.value)
    assert "line 1" in str(info.value)


def test_parse_rejects_text_after_closing_quote():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example('A="x" trailing\n')


# ---- C2: validation ----------------------------------------------------------


def test_valid_config_produces_no_findings():
    report = check_env_contract(spec(), valid_candidate())
    assert report.ok
    assert report.findings == ()
    assert report.render() == "env contract: OK"


def test_optional_keys_may_be_absent():
    candidate = valid_candidate()
    del candidate["APP_NAME"]
    del candidate["PORT"]
    assert check_env_contract(spec(), candidate).ok


def test_missing_required_key_is_reported():
    candidate = valid_candidate()
    del candidate["DATABASE_URL"]
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("missing_required", "DATABASE_URL")]


def test_required_key_with_empty_value_counts_as_missing():
    candidate = valid_candidate()
    candidate["API_TOKEN"] = ""
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("missing_required", "API_TOKEN")]


def test_each_missing_required_key_is_reported_separately():
    report = check_env_contract(spec(), {})
    missing = [f.key for f in report.of_kind("missing_required")]
    assert missing == ["API_TOKEN", "DATABASE_URL", "SMTP_PASSWORD"]


def test_extra_undocumented_key_is_reported():
    candidate = valid_candidate()
    candidate["NEW_FLAG"] = "1"
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("extra_undocumented", "NEW_FLAG")]


def test_extra_undocumented_sensitive_key_value_is_not_shown():
    candidate = valid_candidate()
    candidate["LEGACY_API_KEY"] = "raw-legacy-value-999"
    report = check_env_contract(spec(), candidate)
    assert [f.kind for f in report.findings] == ["extra_undocumented"]
    assert "raw-legacy-value-999" not in report.render()


def test_int_type_mismatch_is_reported():
    candidate = valid_candidate()
    candidate["PORT"] = "eighty"
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("type_mismatch", "PORT")]
    assert "expected an integer" in report.findings[0].detail
    assert "'eighty'" in report.findings[0].detail


def test_int_accepts_signed_digits_and_rejects_floats():
    candidate = valid_candidate()
    candidate["PORT"] = "-1"
    assert check_env_contract(spec(), candidate).ok
    candidate["PORT"] = "1.5"
    assert [f.kind for f in check_env_contract(spec(), candidate).findings] == ["type_mismatch"]


def test_bool_type_mismatch_is_reported_and_accepts_common_spellings():
    candidate = valid_candidate()
    for truthy in ("1", "yes", "On", "FALSE", "0"):
        candidate["DEBUG"] = truthy
        assert check_env_contract(spec(), candidate).ok, truthy
    candidate["DEBUG"] = "maybe"
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("type_mismatch", "DEBUG")]


def test_url_type_mismatch_is_reported():
    candidate = valid_candidate()
    candidate["DATABASE_URL"] = "not a url"
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("type_mismatch", "DATABASE_URL")]


def test_url_without_host_is_reported():
    candidate = valid_candidate()
    candidate["QUOTED"] = "example.com/path"
    report = check_env_contract(spec(), candidate)
    assert [(f.kind, f.key) for f in report.findings] == [("type_mismatch", "QUOTED")]


def test_malformed_url_does_not_raise():
    candidate = valid_candidate()
    candidate["QUOTED"] = "http://[::1"
    report = check_env_contract(spec(), candidate)
    assert [f.kind for f in report.findings] == ["type_mismatch"]


def test_unannotated_variable_accepts_any_string():
    candidate = valid_candidate()
    candidate["GREETING"] = "anything at all !!"
    assert check_env_contract(spec(), candidate).ok


def test_findings_are_sorted_and_deterministic():
    candidate = {"ZZZ": "1", "PORT": "x", "DEBUG": "nope"}
    first = check_env_contract(spec(), candidate)
    second = check_env_contract(spec(), dict(reversed(list(candidate.items()))))
    assert first == second
    keys = [f.key for f in first.findings]
    assert keys == sorted(keys)


def test_report_render_lists_each_problem():
    report = check_env_contract(spec(), {"PORT": "x"})
    text = report.render()
    assert text.startswith("env contract: ")
    assert "[missing_required] API_TOKEN" in text
    assert "[type_mismatch] PORT" in text


def test_report_is_frozen_dataclass_with_ok_flag():
    report = check_env_contract(spec(), valid_candidate())
    assert isinstance(report, ContractReport)
    assert report.ok is True


# ---- C3: masking -------------------------------------------------------------


def test_sensitive_name_detection():
    assert is_sensitive_name("API_TOKEN")
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("CLIENT_SECRET")
    assert is_sensitive_name("STRIPE_API_KEY")
    assert is_sensitive_name("PRIVATE_KEY")
    assert not is_sensitive_name("APP_NAME")
    assert not is_sensitive_name("PORT")


def test_secret_annotated_type_mismatch_is_masked():
    s = parse_env_example("PAYLOAD_SECRET= # type: int\nAPI_TOKEN=\n")
    report = check_env_contract(s, {"PAYLOAD_SECRET": "raw-secret-abc", "API_TOKEN": "x"})
    assert [f.kind for f in report.findings] == ["type_mismatch"]
    rendered = report.render()
    assert "raw-secret-abc" not in rendered
    assert MASK in rendered


def test_secret_annotated_value_never_appears_in_diagnostics():
    candidate = valid_candidate()
    candidate["API_TOKEN"] = ""  # forces a missing_required finding
    candidate["SMTP_PASSWORD"] = "pw-live-456"
    candidate["DATABASE_URL"] = "plain-text-not-a-url-XYZ"
    report = check_env_contract(spec(), candidate)
    rendered = report.render()
    assert "pw-live-456" not in rendered
    assert "tok-live-123" not in rendered


def test_sensitive_named_type_mismatch_is_masked_without_secret_annotation():
    s = parse_env_example("DB_PASSWORD= # type: int\n")
    report = check_env_contract(s, {"DB_PASSWORD": "hunter2-raw"})
    assert [f.kind for f in report.findings] == ["type_mismatch"]
    assert "hunter2-raw" not in report.render()
    assert MASK in report.findings[0].detail


def test_sensitive_named_variable_is_not_flagged_as_missing_when_present():
    s = parse_env_example("DB_PASSWORD=\n")
    assert check_env_contract(s, {"DB_PASSWORD": "hunter2-raw"}).ok


def test_sensitive_named_variable_with_type_mismatch_masks_value():
    s = parse_env_example("ACCESS_TOKEN= # type: url\n")
    report = check_env_contract(s, {"ACCESS_TOKEN": "bad value with secret-xyz"})
    rendered = report.render()
    assert "secret-xyz" not in rendered
    assert "bad value" not in rendered
    assert MASK in rendered


def test_masking_applies_to_every_finding_kind_that_can_show_a_value():
    s = parse_env_example("DB_SECRET_PORT= # type: int\nAPI_SECRET=\n")
    report = check_env_contract(s, {"DB_SECRET_PORT": "raw-port-val", "API_SECRET": "", "EXTRA_PASSWORD": "leak-me-42"})
    rendered = report.render()
    for raw in ("leak-me-42", "raw-port-val"):
        assert raw not in rendered
    assert "[extra_undocumented] EXTRA_PASSWORD" in rendered
    assert "[missing_required] API_SECRET" in rendered


def test_mask_is_fixed_length_and_hides_value_length():
    s = parse_env_example("API_TOKEN= # type: int\n")
    short = check_env_contract(s, {"API_TOKEN": "a"}).render()
    long = check_env_contract(s, {"API_TOKEN": "a" * 60}).render()
    assert short == long
    assert MASK in short


def test_non_sensitive_values_are_still_shown_for_type_errors():
    s = parse_env_example("PORT= # type: int\n")
    report = check_env_contract(s, {"PORT": "visible-value"})
    assert "'visible-value'" in report.render()


# ---- C4: broader coverage ----------------------------------------------------


def test_empty_contract_accepts_empty_candidate_and_flags_extras():
    s = parse_env_example("# nothing documented\n\n")
    assert s.names() == ()
    assert check_env_contract(s, {}).ok
    assert [f.kind for f in check_env_contract(s, {"X": "1"}).findings] == ["extra_undocumented"]


def test_contract_spec_membership_and_lookup():
    s = spec()
    assert "PORT" in s
    assert "MISSING" not in s
    assert s["PORT"].name == "PORT"


def test_secret_type_rejects_empty_but_is_required_only_when_empty_documented():
    s = parse_env_example("TOKEN_A= # type: secret\n")
    assert check_env_contract(s, {"TOKEN_A": "v"}).ok
    report = check_env_contract(s, {"TOKEN_A": ""})
    assert [f.kind for f in report.findings] == ["missing_required"]


def test_documented_default_makes_variable_optional_and_typed():
    s = parse_env_example("RETRIES=3 # type: int\n")
    assert s["RETRIES"].required is False
    assert check_env_contract(s, {}).ok
    assert [f.kind for f in check_env_contract(s, {"RETRIES": "many"}).findings] == ["type_mismatch"]
