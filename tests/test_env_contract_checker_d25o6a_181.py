from __future__ import annotations

import pytest

from repo_ready.env_contract_checker_d25o6a_181 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
API_BASE=https://api.example.com # type: url
DATABASE_URL="postgres://localhost/db"
GREETING='hello world'
export FEATURE_X=on
DB_PASSWORD= # type: secret
"""


def _good_env() -> dict[str, str]:
    return {
        "APP_NAME": "demo",
        "PORT": "9000",
        "DEBUG": "yes",
        "API_BASE": "https://svc.internal/v1",
        "DATABASE_URL": "postgres://db/prod",
        "GREETING": "hi",
        "FEATURE_X": "off",
        "DB_PASSWORD": "hunter2-secret-value",
    }


# C1: parsing ----------------------------------------------------------------


def test_parse_skips_blank_and_comment_lines() -> None:
    specs = parse_env_example("# header\n\n   \nA=1\n# trailing\n")
    assert list(specs) == ["A"]


def test_parse_inline_comment_is_not_part_of_unquoted_value() -> None:
    specs = parse_env_example("PORT=8080 # type: int\n")
    assert specs["PORT"].default == "8080"
    assert specs["PORT"].type_name == "int"


def test_parse_quoted_values_keep_hash_and_spaces() -> None:
    specs = parse_env_example('A="x # not a comment"\nB=\'y z\'\n')
    assert specs["A"].default == "x # not a comment"
    assert specs["B"].default == "y z"
    assert specs["A"].type_name is None


def test_parse_quoted_value_with_trailing_type_annotation() -> None:
    specs = parse_env_example('ENABLED="true" # type: bool\n')
    assert specs["ENABLED"].default == "true"
    assert specs["ENABLED"].type_name == "bool"


def test_parse_escaped_quote_inside_double_quotes() -> None:
    specs = parse_env_example('A="say \\"hi\\""\n')
    assert specs["A"].default == 'say "hi"'


def test_parse_export_prefix_is_stripped() -> None:
    specs = parse_env_example("export TOKEN_TTL=3600\n")
    assert specs["TOKEN_TTL"].default == "3600"


def test_parse_all_supported_type_annotations() -> None:
    specs = parse_env_example(
        "A=1 # type: int\nB=x # type: bool\nC=http://a.b # type: url\nD=z # type: secret\n"
    )
    assert {k: v.type_name for k, v in specs.items()} == {"A": "int", "B": "bool", "C": "url", "D": "secret"}


def test_parse_type_annotation_is_case_insensitive() -> None:
    specs = parse_env_example("A=1 # TYPE: INT\n")
    assert specs["A"].type_name == "int"


def test_parse_unknown_type_annotation_is_rejected() -> None:
    with pytest.raises(EnvExampleError, match="unknown type annotation float"):
        parse_env_example("A=1 # type: float\n")


def test_parse_duplicate_key_is_rejected() -> None:
    with pytest.raises(EnvExampleError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_parse_line_without_equals_is_rejected() -> None:
    with pytest.raises(EnvExampleError, match="line 2"):
        parse_env_example("A=1\nnot a pair\n")


def test_parse_invalid_key_name_is_rejected() -> None:
    with pytest.raises(EnvExampleError, match="invalid variable name"):
        parse_env_example("1BAD=x\n")


def test_parse_unterminated_quote_is_rejected() -> None:
    with pytest.raises(EnvExampleError, match="unterminated"):
        parse_env_example('A="oops\n')


def test_parse_required_is_derived_from_empty_default() -> None:
    specs = parse_env_example("A=\nB=x\n")
    assert specs["A"].required is True
    assert specs["B"].required is False


def test_parse_records_line_numbers() -> None:
    specs = parse_env_example("# c\n\nA=1\n")
    assert specs["A"].line == 3


# C3 (sensitivity detection feeds masking) -----------------------------------


@pytest.mark.parametrize(
    "name",
    ["API_KEY", "client_secret", "DB_PASSWORD", "ACCESS_TOKEN", "passwd", "PRIVATE_KEY", "AWS_ACCESS_KEY_ID", "SMTP_PWD"],
)
def test_sensitive_names_are_detected(name: str) -> None:
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "APP_NAME", "DEBUG", "KEYBOARD_LAYOUT"])
def test_plain_names_are_not_sensitive(name: str) -> None:
    assert not is_sensitive_name(name)


def test_secret_annotation_marks_spec_sensitive_even_without_sensitive_name() -> None:
    specs = parse_env_example("FEATURE_BLOB= # type: secret\n")
    assert specs["FEATURE_BLOB"].sensitive is True


def test_sensitive_name_marks_spec_sensitive() -> None:
    specs = parse_env_example("SERVICE_TOKEN=\n")
    assert specs["SERVICE_TOKEN"].sensitive is True


# C2: validation -------------------------------------------------------------


def test_valid_config_passes() -> None:
    report = check_env_contract(EXAMPLE, _good_env())
    assert report.ok
    assert report.findings == ()
    assert report.render() == "env contract: OK"


def test_missing_required_key_is_reported() -> None:
    env = _good_env()
    del env["DB_PASSWORD"]
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("missing", "DB_PASSWORD")]


def test_empty_required_value_counts_as_missing() -> None:
    env = _good_env()
    env["DB_PASSWORD"] = ""
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("missing", "DB_PASSWORD")]


def test_optional_key_may_be_absent() -> None:
    env = _good_env()
    del env["APP_NAME"]
    report = check_env_contract(EXAMPLE, env)
    assert report.ok


def test_extra_undocumented_key_is_reported() -> None:
    env = _good_env()
    env["SURPRISE"] = "1"
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("extra", "SURPRISE")]


def test_extra_sensitive_named_key_does_not_leak_its_value() -> None:
    env = _good_env()
    env["LEFTOVER_API_KEY"] = "raw-extra-secret-998877"
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("extra", "LEFTOVER_API_KEY")]
    assert "raw-extra-secret-998877" not in report.render()


def test_findings_are_sorted_deterministically() -> None:
    env = _good_env()
    del env["DB_PASSWORD"]
    del env["APP_NAME"]
    env["ZZZ"] = "1"
    env["AAA"] = "1"
    env["PORT"] = "abc"
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [
        ("missing", "DB_PASSWORD"),
        ("extra", "AAA"),
        ("extra", "ZZZ"),
        ("type", "PORT"),
    ]


def test_accepts_prebuilt_spec_mapping() -> None:
    specs = parse_env_example(EXAMPLE)
    assert check_env_contract(specs, _good_env()).ok


# Type errors ----------------------------------------------------------------


def test_int_type_mismatch_is_reported() -> None:
    env = _good_env()
    env["PORT"] = "eighty"
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("type", "PORT")]
    assert "expected int" in report.findings[0].message


def test_int_accepts_signed_integers() -> None:
    env = _good_env()
    env["PORT"] = "-1"
    assert check_env_contract(EXAMPLE, env).ok


def test_float_is_not_an_int() -> None:
    env = _good_env()
    env["PORT"] = "80.5"
    assert [f.kind for f in check_env_contract(EXAMPLE, env).findings] == ["type"]


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "Yes", "off"])
def test_bool_accepts_common_spellings(value: str) -> None:
    env = _good_env()
    env["DEBUG"] = value
    assert check_env_contract(EXAMPLE, env).ok


def test_bool_rejects_other_words() -> None:
    env = _good_env()
    env["DEBUG"] = "maybe"
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("type", "DEBUG")]


@pytest.mark.parametrize("value", ["https://a.example", "http://localhost:8000/x", "postgres://u@h/db"])
def test_url_accepts_scheme_and_host(value: str) -> None:
    env = _good_env()
    env["API_BASE"] = value
    assert check_env_contract(EXAMPLE, env).ok


@pytest.mark.parametrize("value", ["api.example.com", "https://", "not a url"])
def test_url_rejects_malformed_values(value: str) -> None:
    env = _good_env()
    env["API_BASE"] = value
    report = check_env_contract(EXAMPLE, env)
    assert [(f.kind, f.key) for f in report.findings] == [("type", "API_BASE")]


def test_optional_empty_typed_value_is_not_a_type_error() -> None:
    env = _good_env()
    env["PORT"] = ""
    assert check_env_contract(EXAMPLE, env).ok


def test_untyped_keys_are_not_type_checked() -> None:
    env = _good_env()
    env["APP_NAME"] = "anything at all !!"
    assert check_env_contract(EXAMPLE, env).ok


def test_type_mismatch_on_plain_key_shows_value() -> None:
    env = _good_env()
    env["PORT"] = "oops"
    report = check_env_contract(EXAMPLE, env)
    assert "'oops'" in report.findings[0].message


# C3: masking ----------------------------------------------------------------


def test_secret_annotated_value_is_masked_in_type_error() -> None:
    specs = parse_env_example("SIGNING= # type: secret\nPORT=1 # type: int\n")
    report = check_env_contract(specs, {"SIGNING": "raw-signing-material", "PORT": "x"})
    rendered = report.render()
    assert [(f.kind, f.key) for f in report.findings] == [("type", "PORT")]
    assert "raw-signing-material" not in rendered


def test_sensitive_named_value_never_appears_in_diagnostics() -> None:
    # Sensitive-named key with a type that cannot match is still masked.
    specs = parse_env_example("DB_PASSWORD=\nFLAG=1 # type: int\n")
    raw = "p4ss-w0rd-very-raw"
    report = check_env_contract(specs, {"DB_PASSWORD": raw, "FLAG": "no"})
    assert raw not in report.render()
    assert all(raw not in f.message for f in report.findings)


def test_secret_type_value_in_type_mismatch_is_masked() -> None:
    # A url-typed sensitive key must have its value masked when rejected.
    specs = parse_env_example("CONN_TOKEN=https://ok.example # type: url\n")
    raw = "not-a-url-but-sensitive-123"
    report = check_env_contract(specs, {"CONN_TOKEN": raw})
    assert [(f.kind, f.key) for f in report.findings] == [("type", "CONN_TOKEN")]
    assert raw not in report.render()
    assert MASK in report.findings[0].message


def test_secret_value_masked_regardless_of_length_or_content() -> None:
    specs = parse_env_example("API_KEY= # type: secret\n")
    for raw in ["a", "x" * 200, "contains spaces and # hash"]:
        report = check_env_contract(specs, {"API_KEY": raw})
        assert report.ok
    specs2 = parse_env_example("PORT=1 # type: int\nAPI_KEY=\n")
    report = check_env_contract(specs2, {"PORT": "1", "API_KEY": "", "EXTRA_SECRET": "zzz-sensitive"})
    assert "zzz-sensitive" not in report.render()


def test_plain_value_is_not_masked_in_type_error() -> None:
    specs = parse_env_example("PORT=1 # type: int\n")
    report = check_env_contract(specs, {"PORT": "visible-text"})
    assert "visible-text" in report.render()


def test_render_lists_each_finding_with_kind_and_key() -> None:
    env = _good_env()
    del env["DB_PASSWORD"]
    env["NEW_VAR"] = "1"
    text = check_env_contract(EXAMPLE, env).render()
    assert text.splitlines()[0] == "env contract: 2 problem(s)"
    assert "- [missing] DB_PASSWORD:" in text
    assert "- [extra] NEW_VAR:" in text
