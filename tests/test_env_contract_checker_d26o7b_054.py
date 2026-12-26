import pytest

from repo_ready.env_contract_checker_d26o7b_054 import (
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
DATABASE_URL= # type: url
API_TOKEN= # type: secret
"""


def kinds(report):
    return [(f.kind, f.key) for f in report.findings]


# --- C1: parsing -----------------------------------------------------------

def test_parse_skips_comments_and_blank_lines():
    specs = parse_env_example("# header\n\n   # indented comment\nFOO=bar\n")
    assert list(specs) == ["FOO"]
    assert specs["FOO"].line == 4


def test_parse_accepts_export_prefix():
    specs = parse_env_example("export FOO=bar\n")
    assert specs["FOO"].required is False


def test_parse_double_quoted_value_keeps_hash_literal():
    specs = parse_env_example('GREETING="hello # not a comment"  # type: secret\n')
    assert specs["GREETING"].required is False
    assert specs["GREETING"].type == "secret"


def test_parse_single_quoted_value_with_annotation():
    specs = parse_env_example("PORT='9000' # type: int\n")
    assert specs["PORT"].type == "int"
    assert specs["PORT"].required is False


def test_parse_inline_comment_does_not_become_value():
    specs = parse_env_example("LEVEL=info # plain note\n")
    assert specs["LEVEL"].required is False
    assert specs["LEVEL"].type is None


def test_parse_type_annotation_recognised_for_each_type():
    specs = parse_env_example(
        "A= # type: int\nB= # type: bool\nC= # type: url\nD= # type: secret\n"
    )
    assert [specs[k].type for k in "ABCD"] == ["int", "bool", "url", "secret"]


def test_parse_empty_value_is_required_and_value_is_optional():
    specs = parse_env_example("NEEDED=\nOPTIONAL=x\n")
    assert specs["NEEDED"].required is True
    assert specs["OPTIONAL"].required is False


def test_parse_unknown_type_annotation_rejected():
    with pytest.raises(EnvExampleError, match="unknown type 'float'"):
        parse_env_example("RATE=1.5 # type: float\n")


def test_parse_duplicate_key_rejected():
    with pytest.raises(EnvExampleError, match="duplicate key 'A'"):
        parse_env_example("A=1\nA=2\n")


def test_parse_malformed_line_rejected():
    with pytest.raises(EnvExampleError, match="line 1"):
        parse_env_example("NOT A VALID LINE\n")


def test_parse_unterminated_quote_rejected():
    with pytest.raises(EnvExampleError, match="unterminated"):
        parse_env_example('A="oops\n')


# --- C2: validation --------------------------------------------------------

def test_valid_config_has_no_findings():
    candidate = {
        "APP_NAME": "svc",
        "PORT": "8080",
        "DEBUG": "yes",
        "DATABASE_URL": "postgres://db.internal/app",
        "API_TOKEN": "abc123",
    }
    report = check_env_contract(EXAMPLE, candidate)
    assert report.ok
    assert report.render() == "env contract: ok"


def test_missing_required_key_reported():
    candidate = {"PORT": "1", "DEBUG": "0", "APP_NAME": "svc", "API_TOKEN": "t"}
    report = check_env_contract(EXAMPLE, candidate)
    assert kinds(report) == [("missing", "DATABASE_URL")]
    assert not report.ok


def test_required_key_present_but_empty_is_missing():
    report = check_env_contract("TOKEN_X=\n", {"TOKEN_X": ""})
    assert kinds(report) == [("missing", "TOKEN_X")]


def test_missing_optional_key_is_not_a_finding():
    report = check_env_contract("LEVEL=info\n", {})
    assert report.ok


def test_extra_undocumented_key_reported():
    report = check_env_contract("A=1\n", {"A": "1", "ROGUE": "x"})
    assert kinds(report) == [("undocumented", "ROGUE")]


def test_all_three_kinds_reported_sorted_by_key():
    example = "B_NUM= # type: int\nA_REQ=\n"
    report = check_env_contract(example, {"B_NUM": "x", "C_EXTRA": "1"})
    assert kinds(report) == [("missing", "A_REQ"), ("type_mismatch", "B_NUM"), ("undocumented", "C_EXTRA")]


def test_int_type_mismatch_reported():
    report = check_env_contract("PORT= # type: int\n", {"PORT": "80a"})
    assert kinds(report) == [("type_mismatch", "PORT")]
    assert "expected int" in report.findings[0].detail


def test_int_accepts_sign():
    assert check_env_contract("N= # type: int\n", {"N": "-5"}).ok
    assert check_env_contract("N= # type: int\n", {"N": "+5"}).ok


def test_bool_accepts_known_spellings_only():
    for good in ("true", "FALSE", "1", "0", "yes", "no", "On", "off"):
        assert check_env_contract("F= # type: bool\n", {"F": good}).ok, good
    assert kinds(check_env_contract("F= # type: bool\n", {"F": "maybe"})) == [("type_mismatch", "F")]


def test_url_requires_scheme_and_host():
    assert check_env_contract("U= # type: url\n", {"U": "https://example.com/x"}).ok
    assert kinds(check_env_contract("U= # type: url\n", {"U": "example.com"})) == [("type_mismatch", "U")]
    assert kinds(check_env_contract("U= # type: url\n", {"U": "https://"})) == [("type_mismatch", "U")]


def test_type_mismatch_on_plain_value_shows_raw_value():
    report = check_env_contract("LEVEL= # type: int\n", {"LEVEL": "warn"})
    assert "'warn'" in report.findings[0].detail


def test_untyped_key_accepts_any_value():
    assert check_env_contract("NAME=x\n", {"NAME": "anything at all"}).ok


def test_optional_typed_key_empty_is_not_a_type_error():
    assert check_env_contract("PORT=80 # type: int\n", {"PORT": ""}).ok


def test_render_lists_each_problem_once_per_line():
    report = check_env_contract("A_REQ=\nP= # type: int\n", {"P": "x", "Z": "1"})
    lines = report.render().splitlines()
    assert lines[0] == "env contract: 3 problem(s)"
    assert len(lines) == 4


# --- C3: masking -----------------------------------------------------------

def test_sensitive_name_detection():
    for name in ("DB_PASSWORD", "api-key", "CLIENT_SECRET", "AUTH_TOKEN", "AWS_ACCESS_KEY_ID", "PRIVATE_KEY"):
        assert is_sensitive_name(name), name
    for name in ("PORT", "APP_NAME", "LOG_LEVEL"):
        assert not is_sensitive_name(name), name


def test_sensitive_named_url_value_masked_on_type_error():
    # 'secret' accepts any non-empty value, so a type error needs a typed sensitive key.
    report = check_env_contract("PASSWORD_URL= # type: url\n", {"PASSWORD_URL": "not-a-url-hunter2"})
    assert kinds(report) == [("type_mismatch", "PASSWORD_URL")]
    assert "hunter2" not in report.render()
    assert MASK in report.render()


def test_sensitive_named_int_value_masked_on_type_error():
    report = check_env_contract("API_TOKEN= # type: int\n", {"API_TOKEN": "s3cr3t-value"})
    assert "s3cr3t-value" not in report.render()
    assert MASK in report.findings[0].detail


def test_secret_annotated_key_never_echoes_example_default():
    example = "LEGACY_KEY=literal-default # type: secret\nDB=x # type: int\n"
    report = check_env_contract(example, {"DB": "bad-int-value"})
    assert "literal-default" not in report.render()


def test_undocumented_sensitive_key_value_never_rendered():
    report = check_env_contract("A=1\n", {"A": "1", "ROGUE_PASSWORD": "leak-me-please"})
    assert kinds(report) == [("undocumented", "ROGUE_PASSWORD")]
    assert "leak-me-please" not in report.render()


def test_no_secret_value_leaks_across_all_findings():
    example = "DB_PASSWORD= # type: int\nSERVICE_TOKEN=\nPORT= # type: int\n"
    candidate = {
        "DB_PASSWORD": "pw-raw-111",
        "SERVICE_TOKEN": "",
        "PORT": "port-raw-222",
        "EXTRA_SECRET": "extra-raw-333",
    }
    rendered = check_env_contract(example, candidate).render()
    assert "pw-raw-111" not in rendered
    assert "extra-raw-333" not in rendered
    assert "port-raw-222" in rendered  # non-sensitive values may be shown
    assert MASK in rendered


def test_secret_annotated_blank_value_masked_with_innocent_name():
    # 'secret' values must not be blank; the blank value must never be echoed,
    # and the same innocently named key with a non-secret type is shown as-is.
    report = check_env_contract("NOTE= # type: secret\nPORT= # type: int\n", {"NOTE": "   ", "PORT": "nope-value"})
    assert kinds(report) == [("type_mismatch", "NOTE"), ("type_mismatch", "PORT")]
    rendered = report.render()
    assert "'   '" not in rendered
    assert "'nope-value'" in rendered  # PORT is not secret
    assert MASK in rendered


def test_secret_blank_value_is_a_type_error_not_missing():
    report = check_env_contract("NOTE= # type: secret\n", {"NOTE": "  "})
    assert kinds(report) == [("type_mismatch", "NOTE")]
    assert "expected secret" in report.render()


# --- C4: broader coverage --------------------------------------------------

def test_output_is_deterministic():
    example = "Z= # type: int\nA=\n"
    candidate = {"Z": "bad", "Q": "1", "M": "2"}
    first = check_env_contract(example, candidate).render()
    for _ in range(3):
        assert check_env_contract(example, dict(reversed(list(candidate.items())))).render() == first


def test_empty_example_accepts_empty_candidate():
    assert check_env_contract("", {}).ok


def test_empty_example_flags_every_candidate_key():
    report = check_env_contract("# nothing documented\n", {"X": "1", "Y": "2"})
    assert kinds(report) == [("undocumented", "X"), ("undocumented", "Y")]


def test_findings_are_frozen_and_report_is_hashable():
    report = check_env_contract("A=\n", {})
    with pytest.raises(AttributeError):
        report.findings[0].key = "other"  # type: ignore[misc]
    assert hash(report) == hash(check_env_contract("A=\n", {}))
