import dataclasses

import pytest

from repo_ready.env_contract_checker_d27n2_104 import (
    MASK,
    ContractReport,
    EnvExampleError,
    EnvSpec,
    Finding,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    render_report,
    validate_env,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # display name
export DEBUG=false # type: bool
PORT="8080"  # type: int
GREETING='hello # world'

# Upstream API
API_URL=https://api.example.com # type: url
API_KEY=changeme # type: secret
TOKEN_TTL=60 # type: int
LOG_HINT=verbose # optional
"""


def spec_of(text: str = EXAMPLE) -> dict[str, EnvSpec]:
    return parse_env_example(text)


VALID = {
    "APP_NAME": "demo",
    "DEBUG": "false",
    "PORT": "8080",
    "GREETING": "hello",
    "API_URL": "https://api.example.com",
    "API_KEY": "s3cr3t-value",
    "TOKEN_TTL": "120",
}


# --- C1: parsing -----------------------------------------------------------


def test_parse_collects_all_documented_keys_and_skips_comments():
    spec = spec_of()
    assert sorted(spec) == sorted(
        ["APP_NAME", "DEBUG", "PORT", "GREETING", "API_URL", "API_KEY", "TOKEN_TTL", "LOG_HINT"]
    )


def test_parse_strips_inline_comment_from_unquoted_value():
    assert spec_of()["APP_NAME"].example == "demo"


def test_parse_keeps_hash_inside_quoted_value():
    assert spec_of()["GREETING"].example == "hello # world"


def test_parse_strips_double_quotes_and_export_prefix():
    spec = spec_of()
    assert spec["PORT"].example == "8080"
    assert spec["DEBUG"].key == "DEBUG"


def test_parse_reads_int_bool_url_and_secret_annotations():
    spec = spec_of()
    assert spec["PORT"].type == "int"
    assert spec["DEBUG"].type == "bool"
    assert spec["API_URL"].type == "url"
    assert spec["API_KEY"].type == "str" and spec["API_KEY"].secret is True


def test_parse_annotation_is_case_insensitive():
    assert spec_of("X=1 # TYPE: INT\n")["X"].type == "int"


def test_parse_unannotated_key_is_plain_string_and_required():
    spec = spec_of("NAME=abc\n")["NAME"]
    assert spec == EnvSpec(key="NAME", type="str", required=True, secret=False, example="abc")


def test_parse_optional_marker_makes_key_not_required():
    assert spec_of()["LOG_HINT"].required is False
    assert spec_of()["APP_NAME"].required is True


def test_parse_sensitive_name_is_secret_even_with_other_type():
    spec = spec_of()["TOKEN_TTL"]
    assert spec.type == "int"
    assert spec.secret is True


def test_parse_rejects_unknown_annotation():
    with pytest.raises(EnvExampleError, match="unknown type annotation"):
        parse_env_example("X=1 # type: float\n")


def test_parse_rejects_duplicate_key():
    with pytest.raises(EnvExampleError, match="duplicate key"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_line_without_equals():
    with pytest.raises(EnvExampleError, match="expected KEY=value"):
        parse_env_example("NOT A PAIR\n")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(EnvExampleError, match="unterminated"):
        parse_env_example('A="oops\n')


def test_parse_rejects_text_after_closing_quote():
    with pytest.raises(EnvExampleError, match="after quoted value"):
        parse_env_example('A="x" junk\n')


def test_parse_empty_text_gives_empty_contract():
    assert parse_env_example("") == {}


# --- C2: validation --------------------------------------------------------


def test_valid_config_has_no_findings():
    report = validate_env(spec_of(), VALID)
    assert report.ok
    assert report == ContractReport(())


def test_missing_required_key_is_reported():
    candidate = dict(VALID)
    del candidate["PORT"]
    report = validate_env(spec_of(), candidate)
    assert [f.key for f in report.of_kind("missing")] == ["PORT"]


def test_empty_required_value_counts_as_missing():
    report = validate_env(spec_of(), {**VALID, "APP_NAME": "   "})
    assert [f.key for f in report.of_kind("missing")] == ["APP_NAME"]


def test_optional_key_may_be_absent():
    report = validate_env(spec_of(), VALID)
    assert "LOG_HINT" not in [f.key for f in report.findings]


def test_extra_undocumented_key_is_reported():
    report = validate_env(spec_of(), {**VALID, "SURPRISE": "1"})
    assert [f.key for f in report.of_kind("extra")] == ["SURPRISE"]


def test_int_type_mismatch_is_reported():
    report = validate_env(spec_of(), {**VALID, "PORT": "eighty"})
    [finding] = report.of_kind("type")
    assert finding.key == "PORT"
    assert "expected type int" in finding.message


def test_int_accepts_signed_digits_only():
    assert validate_env(spec_of(), {**VALID, "PORT": "-3"}).ok
    assert not validate_env(spec_of(), {**VALID, "PORT": "3.5"}).ok


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "yes", "off"])
def test_bool_accepts_known_spellings(value):
    assert validate_env(spec_of(), {**VALID, "DEBUG": value}).ok


def test_bool_rejects_other_values():
    report = validate_env(spec_of(), {**VALID, "DEBUG": "maybe"})
    assert [f.key for f in report.of_kind("type")] == ["DEBUG"]


@pytest.mark.parametrize("value", ["https://x.example/a", "postgres://u@h/db"])
def test_url_accepts_scheme_and_host(value):
    assert validate_env(spec_of(), {**VALID, "API_URL": value}).ok


@pytest.mark.parametrize("value", ["api.example.com", "https://", "://nohost"])
def test_url_rejects_missing_scheme_or_host(value):
    report = validate_env(spec_of(), {**VALID, "API_URL": value})
    assert [f.key for f in report.of_kind("type")] == ["API_URL"]


def test_findings_are_sorted_and_deterministic():
    candidate = {"ZED": "1", "ALPHA": "2", "PORT": "x"}
    first = validate_env(spec_of(), candidate)
    second = validate_env(spec_of(), dict(reversed(list(candidate.items()))))
    assert first == second
    spec_missing_or_type = [f.key for f in first.findings if f.kind in ("missing", "type")]
    assert spec_missing_or_type == sorted(spec_missing_or_type)
    extras = [f.key for f in first.findings if f.kind == "extra"]
    assert extras == sorted(extras)


# --- C3: masking -----------------------------------------------------------

RAW_SECRET = "hunter2-SUPER-secret-9981"


def test_sensitive_name_detection():
    assert is_sensitive_name("API_KEY")
    assert is_sensitive_name("db_password")
    assert is_sensitive_name("GITHUB_TOKEN")
    assert not is_sensitive_name("PORT")


def test_mask_value_hides_content_and_length():
    assert mask_value(RAW_SECRET) == MASK
    assert mask_value("") == MASK
    assert mask_value(None) == MASK


def test_secret_type_mismatch_masks_value_in_finding():
    spec = spec_of("TOKEN_TTL=60 # type: int\n")
    report = validate_env(spec, {"TOKEN_TTL": RAW_SECRET})
    [finding] = report.of_kind("type")
    assert finding.display == MASK
    assert RAW_SECRET not in render_report(report)


def test_secret_annotated_key_is_masked_when_it_is_the_only_problem():
    spec = spec_of("API_KEY=x # type: secret\nPORT=80 # type: int\n")
    report = validate_env(spec, {"API_KEY": RAW_SECRET, "PORT": "80"})
    assert report.ok


def test_extra_sensitive_key_value_is_masked():
    report = validate_env(spec_of(), {**VALID, "LEGACY_PASSWORD": RAW_SECRET})
    [finding] = report.of_kind("extra")
    assert finding.display == MASK
    assert RAW_SECRET not in render_report(report)


def test_extra_plain_key_value_is_not_echoed():
    report = validate_env(spec_of(), {**VALID, "SURPRISE": "visible"})
    [finding] = report.of_kind("extra")
    assert finding.display is None


def test_type_error_on_plain_key_shows_value():
    report = validate_env(spec_of(), {**VALID, "PORT": "eighty"})
    [finding] = report.of_kind("type")
    assert finding.display == "eighty"


def test_secret_value_never_appears_in_any_report_output():
    candidate = {
        **VALID,
        "API_KEY": RAW_SECRET,
        "TOKEN_TTL": RAW_SECRET,
        "EXTRA_TOKEN": RAW_SECRET,
    }
    report = validate_env(spec_of(), candidate)
    text = render_report(report)
    assert RAW_SECRET not in text
    assert RAW_SECRET not in repr(report)
    assert all(RAW_SECRET not in str(f) for f in report.findings)


def test_missing_secret_is_reported_without_value():
    report = validate_env(spec_of(), {**VALID, "API_KEY": ""})
    assert [f.key for f in report.of_kind("missing")] == ["API_KEY"]
    assert all(f.display is None for f in report.of_kind("missing"))


# --- C4 supporting: report rendering and immutability ----------------------


def test_render_ok_report():
    assert render_report(validate_env(spec_of(), VALID)) == "env contract: OK"


def test_render_lists_each_problem_in_order():
    report = validate_env(spec_of(), {"PORT": "x", "EXTRA": "1"})
    text = render_report(report)
    lines = text.splitlines()
    assert lines[0] == f"env contract: {len(report.findings)} problem(s)"
    assert lines[1].startswith("- [missing]")
    assert "- [extra] EXTRA is not documented" in text
    assert "- [type] PORT expected type int (value: x)" in text


def test_report_and_finding_are_frozen():
    report = validate_env(spec_of(), VALID)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.findings = ()  # type: ignore[misc]
    finding = Finding("extra", "X", "msg")
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.key = "Y"  # type: ignore[misc]
