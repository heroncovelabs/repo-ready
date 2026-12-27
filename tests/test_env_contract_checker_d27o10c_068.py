import pytest

from repo_ready.env_contract_checker_d27o10c_068 import (
    MASKED,
    EnvContract,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG=false # type: bool
DATABASE_URL=postgresql://localhost:5432/app # type: url
API_TOKEN=  # type: secret
export REGION=eu-west-1
"""

VALID_ENV = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "false",
    "DATABASE_URL": "postgresql://db.internal:5432/app",
    "API_TOKEN": "tok-live-9f8e7d6c5b4a",
    "REGION": "eu-west-1",
}


def names_of(report):
    return [(f.code, f.key) for f in report.findings]


def contract_of(text: str) -> EnvContract:
    return parse_env_example(text)


# ---- C1: parsing ----------------------------------------------------------


def test_parse_skips_blank_lines_and_comments():
    contract = contract_of("# only a comment\n\n   # indented comment\nA=1\n")
    assert contract.names == ("A",)


def test_parse_plain_values_keep_defaults():
    contract = contract_of("APP_NAME=demo\n")
    var = contract.get("APP_NAME")
    assert var.default == "demo"
    assert var.type == "str"
    assert var.required is False
    assert var.line == 1


def test_parse_empty_value_is_required():
    var = contract_of("API_HOST=\n").get("API_HOST")
    assert var.required is True
    assert var.default == ""


def test_parse_required_annotation_makes_defaulted_key_required():
    var = contract_of("REGION=eu-west-1 # required\n").get("REGION")
    assert var.required is True
    assert var.default == "eu-west-1"


def test_parse_inline_type_annotations():
    contract = contract_of(EXAMPLE)
    assert contract.get("PORT").type == "int"
    assert contract.get("DEBUG").type == "bool"
    assert contract.get("DATABASE_URL").type == "url"
    assert contract.get("API_TOKEN").type == "secret"
    assert contract.get("API_TOKEN").required is True


def test_parse_inline_comment_is_not_part_of_unquoted_value():
    var = contract_of("PORT=8080  # type: int\n").get("PORT")
    assert var.default == "8080"


def test_parse_hash_without_leading_space_stays_in_value():
    var = contract_of("ANCHOR=abc#def\n").get("ANCHOR")
    assert var.default == "abc#def"


def test_parse_double_quoted_value_keeps_hash_and_spaces():
    var = contract_of('GREETING="hello # world  "  # type: str\n').get("GREETING")
    assert var.default == "hello # world  "


def test_parse_double_quoted_escapes():
    var = contract_of('MULTI="a\\nb\\t\\"c\\"\\\\"\n').get("MULTI")
    assert var.default == 'a\nb\t"c"\\'


def test_parse_single_quoted_value_is_literal():
    var = contract_of("RAW='a\\nb # not a comment'\n").get("RAW")
    assert var.default == "a\\nb # not a comment"


def test_parse_export_prefix_is_accepted():
    assert contract_of("export REGION=eu\n").names == ("REGION",)


def test_parse_inline_annotation_only_applies_to_its_line():
    contract = contract_of("PORT=1 # type: int\nHOST=localhost\n")
    assert contract.get("HOST").type == "str"


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example("X=1 # type: float\n")


def test_parse_rejects_line_without_assignment():
    with pytest.raises(EnvContractError, match="line 2"):
        parse_env_example("A=1\nthis is not valid\n")


def test_parse_rejects_duplicate_keys():
    with pytest.raises(EnvContractError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_parse_rejects_unterminated_quotes():
    with pytest.raises(EnvContractError, match="unterminated double-quoted"):
        parse_env_example('A="open\n')
    with pytest.raises(EnvContractError, match="unterminated single-quoted"):
        parse_env_example("A='open\n")


def test_parse_error_does_not_echo_line_content():
    with pytest.raises(EnvContractError) as info:
        parse_env_example('TOKEN_VALUE="leaked-secret-123\n')
    assert "leaked-secret-123" not in str(info.value)


def test_parse_empty_text_gives_empty_contract():
    assert parse_env_example("").variables == ()


# ---- C2: validation -------------------------------------------------------


def test_valid_configuration_passes():
    report = check_env_contract(contract_of(EXAMPLE), VALID_ENV)
    assert report.ok
    assert report.findings == ()
    assert render_report(report) == "env contract: ok"


def test_missing_required_key_is_reported():
    env = dict(VALID_ENV)
    del env["API_TOKEN"]
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert ("missing-required", "API_TOKEN") in names_of(report)
    assert not report.ok


def test_empty_required_value_counts_as_missing():
    env = dict(VALID_ENV, API_TOKEN="")
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert ("missing-required", "API_TOKEN") in names_of(report)


def test_missing_optional_key_is_allowed():
    env = dict(VALID_ENV)
    del env["APP_NAME"]
    assert check_env_contract(contract_of(EXAMPLE), env).ok


def test_extra_undocumented_key_is_reported():
    env = dict(VALID_ENV, UNDOCUMENTED_FLAG="on")
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert names_of(report) == [("extra-undocumented", "UNDOCUMENTED_FLAG")]
    assert "on" in report.findings[0].message


def test_extra_undocumented_secret_like_key_is_reported_without_value():
    env = dict(VALID_ENV, LEGACY_PASSWORD="hunter2-legacy")
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert ("extra-undocumented", "LEGACY_PASSWORD") in names_of(report)
    assert "hunter2-legacy" not in render_report(report)


def test_int_type_mismatch():
    env = dict(VALID_ENV, PORT="eighty")
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert names_of(report) == [("type-mismatch", "PORT")]


def test_int_accepts_signed_digits():
    assert check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, PORT="-1")).ok
    assert check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, PORT="+42")).ok


def test_int_rejects_float():
    report = check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, PORT="80.5"))
    assert names_of(report) == [("type-mismatch", "PORT")]


def test_bool_type_mismatch():
    report = check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, DEBUG="maybe"))
    assert names_of(report) == [("type-mismatch", "DEBUG")]


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "yes", "No", "on", "OFF"])
def test_bool_accepts_common_spellings(value):
    assert check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, DEBUG=value)).ok


def test_url_type_mismatch_without_host():
    report = check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, DATABASE_URL="localhost:5432"))
    assert names_of(report) == [("type-mismatch", "DATABASE_URL")]


def test_url_type_mismatch_with_whitespace():
    report = check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, DATABASE_URL="https://exa mple.com"))
    assert names_of(report) == [("type-mismatch", "DATABASE_URL")]


def test_secret_type_accepts_any_non_empty_value():
    assert check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, API_TOKEN="x")).ok


def test_str_type_accepts_anything():
    assert check_env_contract(contract_of(EXAMPLE), dict(VALID_ENV, APP_NAME="")).ok


def test_non_string_candidate_values_are_coerced():
    env = dict(VALID_ENV, PORT=8080, DEBUG=False)
    assert check_env_contract(contract_of(EXAMPLE), env).ok


def test_report_findings_are_sorted_and_deterministic():
    env = {"ZZZ": "1", "AAA": "2"}
    first = check_env_contract(contract_of(EXAMPLE), env)
    second = check_env_contract(contract_of(EXAMPLE), dict(reversed(list(env.items()))))
    assert first == second
    assert names_of(first) == sorted(names_of(first))


def test_render_report_lists_each_problem_once():
    env = {"PORT": "x"}
    text = render_report(check_env_contract(contract_of(EXAMPLE), env))
    lines = text.splitlines()
    assert lines[0] == "env contract: 2 problem(s)"
    assert sum(1 for line in lines if line.startswith("type-mismatch: PORT")) == 1


# ---- C3: masking ----------------------------------------------------------


def test_secret_annotated_value_never_appears_in_type_mismatch():
    contract = contract_of("PRIVATE_BLOB=  # type: secret\nPORT=1 # type: int\n")
    env = {"PRIVATE_BLOB": "sk-live-ABC123", "PORT": "x"}
    report = check_env_contract(contract, env)
    rendered = render_report(report)
    assert "sk-live-ABC123" not in rendered
    assert "sk-live-ABC123" not in repr(report)


def test_sensitive_named_value_is_masked_in_type_mismatch():
    contract = contract_of("DB_PASSWORD=  # type: int\n")
    env = {"DB_PASSWORD": "not-an-int-s3cret"}
    report = check_env_contract(contract, env)
    assert names_of(report) == [("type-mismatch", "DB_PASSWORD")]
    assert "not-an-int-s3cret" not in render_report(report)
    assert MASKED in report.findings[0].message


def test_sensitive_name_without_annotation_is_masked_in_type_mismatch():
    contract = contract_of("ACCESS_TOKEN=\nDEBUG=false # type: bool\n")
    env = {"ACCESS_TOKEN": "tok-abc", "DEBUG": "maybe"}
    assert "tok-abc" not in render_report(check_env_contract(contract, env))


def test_undocumented_values_masked_only_when_sensitive():
    report = check_env_contract(contract_of("A=1\n"), {"A": "1", "EXTRA": "x"})
    assert "x" in render_report(report)  # non-sensitive values may be shown
    sensitive = check_env_contract(contract_of("A=1\n"), {"A": "1", "SESSION_SECRET": "sess-zz9"})
    assert "sess-zz9" not in render_report(sensitive)


def test_secret_annotated_candidate_value_masked_even_when_name_is_neutral():
    contract = contract_of("PLAIN_NAME= # type: secret\nPORT=1 # type: int\n")
    report = check_env_contract(contract, {"PLAIN_NAME": "abc123", "PORT": "zz"})
    assert "abc123" not in render_report(report)


def test_empty_sensitive_value_is_not_reported_as_secret():
    contract = contract_of("API_KEY=  # type: secret\n")
    report = check_env_contract(contract, {})
    assert names_of(report) == [("missing-required", "API_KEY")]


@pytest.mark.parametrize(
    "name",
    ["DB_PASSWORD", "password", "API_KEY", "apikey", "CLIENT_SECRET", "GITHUB_TOKEN", "PRIVATE_KEY", "AWS_ACCESS_KEY"],
)
def test_is_sensitive_name_detects_credentials(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "APP_NAME", "DEBUG", "DATABASE_URL", "REGION"])
def test_is_sensitive_name_ignores_plain_config(name):
    assert not is_sensitive_name(name)


# ---- C4: edge cases and rendering ----------------------------------------


def test_missing_and_extra_reported_together_in_one_report():
    env = {"PORT": "8080", "NEW_THING": "1"}
    report = check_env_contract(contract_of(EXAMPLE), env)
    assert set(names_of(report)) >= {
        ("missing-required", "API_TOKEN"),
        ("extra-undocumented", "NEW_THING"),
    }


def test_render_report_counts_problems():
    report = check_env_contract(contract_of("A=  # type: int\n"), {"A": "x", "B": "y"})
    assert render_report(report).splitlines()[0] == "env contract: 2 problem(s)"


def test_empty_contract_flags_every_candidate_key_as_undocumented():
    report = check_env_contract(EnvContract(), {"A": "1"})
    assert names_of(report) == [("extra-undocumented", "A")]


def test_report_is_frozen_dataclass():
    import dataclasses

    report = check_env_contract(EnvContract(), {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.findings = ()  # type: ignore[misc]
