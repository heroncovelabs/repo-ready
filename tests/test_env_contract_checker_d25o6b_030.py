import pytest

from repo_ready.env_contract_checker_d25o6b_030 import (
    MASK,
    EnvContractError,
    EnvSpec,
    is_sensitive_name,
    mask_value,
    parse_env_example,
    validate_env_contract,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo  # display name
PORT=8080 # type: int
DEBUG=false # type: bool
HOMEPAGE_URL= # type: url
DATABASE_PASSWORD= # type: secret
export LOG_LEVEL="info"
GREETING='hello # not a comment'
OPTIONAL_HOST= # optional
"""


def spec_by_name(specs):
    return {s.name: s for s in specs}


def valid_candidate():
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "HOMEPAGE_URL": "https://example.com/home",
        "DATABASE_PASSWORD": "hunter2-very-secret",
        "LOG_LEVEL": "debug",
        "GREETING": "hi",
    }


# ---- C1: parsing ---------------------------------------------------------

def test_parse_skips_blank_and_full_line_comments():
    names = [s.name for s in parse_env_example(EXAMPLE)]
    assert names == [
        "APP_NAME", "PORT", "DEBUG", "HOMEPAGE_URL", "DATABASE_PASSWORD",
        "LOG_LEVEL", "GREETING", "OPTIONAL_HOST",
    ]


def test_parse_inline_comment_after_unquoted_value_is_dropped():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert spec["APP_NAME"].required is False  # has a non-empty example value
    assert spec["APP_NAME"].type_name is None


def test_parse_quoted_value_keeps_hash_inside_quotes():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert spec["GREETING"].line == 8
    assert spec["GREETING"].required is False


def test_parse_export_prefix_is_accepted():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert "LOG_LEVEL" in spec


def test_parse_inline_type_annotations_are_read():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert spec["PORT"].type_name == "int"
    assert spec["DEBUG"].type_name == "bool"
    assert spec["HOMEPAGE_URL"].type_name == "url"
    assert spec["DATABASE_PASSWORD"].type_name == "secret"


def test_parse_empty_value_is_required_unless_optional():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert spec["HOMEPAGE_URL"].required is True
    assert spec["OPTIONAL_HOST"].required is False


def test_parse_secret_annotation_marks_secret_and_sensitive_name_too():
    spec = spec_by_name(parse_env_example("API_KEY=\nPLAIN=\n"))
    assert spec["API_KEY"].secret is True
    assert spec["PLAIN"].secret is False


def test_parse_records_line_numbers():
    spec = spec_by_name(parse_env_example(EXAMPLE))
    assert spec["APP_NAME"].line == 2
    assert spec["OPTIONAL_HOST"].line == 9


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvContractError, match="unknown type"):
        parse_env_example("PORT= # type: float\n")


def test_parse_rejects_duplicate_key():
    with pytest.raises(EnvContractError, match="duplicate key PORT"):
        parse_env_example("PORT=1\nPORT=2\n")


def test_parse_rejects_line_without_equals():
    with pytest.raises(EnvContractError, match="line 1"):
        parse_env_example("JUST_A_WORD\n")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(EnvContractError, match="unterminated"):
        parse_env_example('NAME="oops\n')


def test_parse_error_does_not_echo_secret_value():
    with pytest.raises(EnvContractError) as info:
        parse_env_example('TOKEN="s3cr3t-value\n')
    assert "s3cr3t-value" not in str(info.value)


def test_parse_is_deterministic():
    assert parse_env_example(EXAMPLE) == parse_env_example(EXAMPLE)


# ---- C2: validation ------------------------------------------------------

def test_valid_config_is_ok():
    report = validate_env_contract(parse_env_example(EXAMPLE), valid_candidate())
    assert report.ok
    assert report.render() == "env contract: ok"


def test_missing_required_key_is_reported():
    candidate = valid_candidate()
    del candidate["HOMEPAGE_URL"]
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.missing_required == ("HOMEPAGE_URL",)
    assert not report.ok


def test_empty_required_value_counts_as_missing():
    candidate = valid_candidate()
    candidate["DATABASE_PASSWORD"] = ""
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.missing_required == ("DATABASE_PASSWORD",)


def test_missing_optional_key_is_not_reported():
    candidate = valid_candidate()
    assert "OPTIONAL_HOST" not in candidate
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.missing_required == ()
    assert report.ok


def test_extra_undocumented_key_is_reported():
    candidate = valid_candidate()
    candidate["SURPRISE_FLAG"] = "1"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.extra_undocumented == ("SURPRISE_FLAG",)
    assert not report.ok


def test_extra_undocumented_sensitive_key_name_only_is_reported():
    candidate = valid_candidate()
    candidate["LEGACY_API_KEY"] = "abc-raw-value-123"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.extra_undocumented == ("LEGACY_API_KEY",)
    assert "abc-raw-value-123" not in report.render()


def test_int_type_mismatch_is_reported():
    candidate = valid_candidate()
    candidate["PORT"] = "80x"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert [(m.name, m.expected) for m in report.type_mismatches] == [("PORT", "int")]


def test_bool_type_mismatch_is_reported():
    candidate = valid_candidate()
    candidate["DEBUG"] = "maybe"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert [(m.name, m.expected) for m in report.type_mismatches] == [("DEBUG", "bool")]


def test_url_type_mismatch_is_reported():
    candidate = valid_candidate()
    candidate["HOMEPAGE_URL"] = "not a url"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert [(m.name, m.expected) for m in report.type_mismatches] == [("HOMEPAGE_URL", "url")]


def test_empty_optional_value_is_not_type_checked():
    candidate = valid_candidate()
    candidate["PORT"] = ""
    spec = parse_env_example("PORT= # type: int optional\n")
    report = validate_env_contract(spec, {"PORT": ""})
    assert report.type_mismatches == ()


def test_all_violation_kinds_reported_together_in_sorted_order():
    candidate = valid_candidate()
    del candidate["HOMEPAGE_URL"]
    candidate["ZETA"] = "1"
    candidate["ALPHA"] = "1"
    candidate["PORT"] = "x"
    report = validate_env_contract(parse_env_example(EXAMPLE), candidate)
    assert report.missing_required == ("HOMEPAGE_URL",)
    assert report.extra_undocumented == ("ALPHA", "ZETA")
    assert [m.name for m in report.type_mismatches] == ["PORT"]


def test_render_lists_each_violation_once():
    candidate = valid_candidate()
    del candidate["HOMEPAGE_URL"]
    candidate["EXTRA"] = "1"
    text = validate_env_contract(parse_env_example(EXAMPLE), candidate).render()
    assert text.count("missing required: HOMEPAGE_URL") == 1
    assert text.count("extra undocumented: EXTRA") == 1


def test_validation_with_manual_spec():
    spec = [EnvSpec(name="N", line=1, type_name="int")]
    assert validate_env_contract(spec, {"N": "12"}).ok
    assert not validate_env_contract(spec, {"N": "1.5"}).ok


# ---- C3: masking ---------------------------------------------------------

SECRET = "hunter2-very-secret"


def test_secret_type_mismatch_never_shows_raw_value():
    # Secrets are type "secret" (non-empty); a sensitive-named int-typed key
    # with a bad value must still be masked in the mismatch.
    spec = parse_env_example("DB_PASSWORD= # type: int\n")
    report = validate_env_contract(spec, {"DB_PASSWORD": SECRET})
    assert report.type_mismatches[0].shown == MASK
    assert SECRET not in report.render()


def test_secret_annotated_value_is_masked_in_mismatch_output():
    spec = parse_env_example("LABEL= # type: secret\nPORT= # type: int\n")
    report = validate_env_contract(spec, {"LABEL": SECRET, "PORT": SECRET})
    assert [m.shown for m in report.type_mismatches] == [MASK]
    assert SECRET not in report.render()


def test_secret_value_copied_into_plain_key_is_masked():
    spec = parse_env_example("LABEL= # type: secret\nPORT= # type: int\n")
    report = validate_env_contract(spec, {"LABEL": SECRET, "PORT": SECRET})
    assert report.type_mismatches[0].shown == MASK
    assert SECRET not in report.render()


def test_sensitive_named_value_is_masked_in_type_error():
    spec = parse_env_example("AUTH_TOKEN_PORT= # type: int\n")
    report = validate_env_contract(spec, {"AUTH_TOKEN_PORT": SECRET})
    assert "AUTH_TOKEN_PORT" in report.render()
    assert SECRET not in report.render()


def test_non_sensitive_value_is_shown_for_type_error():
    spec = parse_env_example("PORT= # type: int\n")
    report = validate_env_contract(spec, {"PORT": "abc"})
    assert report.type_mismatches[0].shown == "'abc'"


def test_no_raw_secret_in_full_report_including_extra_keys():
    spec = parse_env_example("DB_PASSWORD=\nPORT= # type: int\n")
    candidate = {"DB_PASSWORD": SECRET, "PORT": "x", "OTHER_SECRET": SECRET}
    report = validate_env_contract(spec, candidate)
    rendered = report.render()
    assert SECRET not in rendered
    assert "OTHER_SECRET" in rendered


@pytest.mark.parametrize(
    "name",
    ["API_KEY", "db_password", "CLIENT_SECRET", "ACCESS_TOKEN", "PRIVATE_KEY", "AUTH_HEADER", "SESSION_ID"],
)
def test_sensitive_names_are_detected(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "APP_NAME", "LOG_LEVEL", "HOMEPAGE_URL"])
def test_plain_names_are_not_sensitive(name):
    assert not is_sensitive_name(name)


def test_mask_value_masks_secret_annotation_even_for_plain_name():
    assert mask_value("PLAIN", "value", secret=True) == MASK


def test_mask_value_masks_sensitive_name():
    assert mask_value("API_KEY", "value") == MASK


def test_mask_value_shows_plain_value_quoted():
    assert mask_value("PLAIN", "value") == "'value'"


# ---- C4: end-to-end coverage of a valid config --------------------------

def test_end_to_end_valid_and_invalid_configs():
    spec = parse_env_example(EXAMPLE)
    assert validate_env_contract(spec, valid_candidate()).ok

    bad = dict(valid_candidate())
    bad.pop("DATABASE_PASSWORD")
    bad["PORT"] = "eighty"
    bad["NEW_VAR"] = "x"
    report = validate_env_contract(spec, bad)
    assert report.missing_required == ("DATABASE_PASSWORD",)
    assert report.extra_undocumented == ("NEW_VAR",)
    assert [m.name for m in report.type_mismatches] == ["PORT"]
    assert not report.ok
