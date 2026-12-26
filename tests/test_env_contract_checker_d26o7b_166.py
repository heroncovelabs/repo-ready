import pytest

from repo_ready.env_contract_checker_d26o7b_166 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive,
    mask_value,
    parse_env_example,
    render_report,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
DATABASE_URL= # type: url
API_TOKEN= # type: secret
"""


def kinds(report):
    return [(f.kind, f.key) for f in report.findings]


# ---- C1: parsing ----------------------------------------------------------

def test_parse_skips_blank_lines_and_full_line_comments():
    specs = parse_env_example("\n# only a comment\n\nA=1\n")
    assert list(specs) == ["A"]


def test_parse_export_prefix():
    assert parse_env_example("export FOO=bar")["FOO"].default == "bar"


def test_parse_double_quoted_value_keeps_hash_and_spaces():
    spec = parse_env_example('GREETING="hello # world  "')["GREETING"]
    assert spec.default == "hello # world  "


def test_parse_double_quoted_escape():
    assert parse_env_example(r'Q="say \"hi\""')["Q"].default == 'say "hi"'


def test_parse_single_quoted_value_is_literal():
    assert parse_env_example(r"RAW='a\nb'")["RAW"].default == r"a\nb"


def test_parse_unquoted_inline_comment_is_stripped():
    assert parse_env_example("HOST=localhost # the host")["HOST"].default == "localhost"


def test_parse_hash_without_leading_space_is_part_of_value():
    assert parse_env_example("PATH_FRAG=a#b")["PATH_FRAG"].default == "a#b"


def test_parse_hash_right_after_equals_starts_a_comment():
    spec = parse_env_example("COLOR=#fff")["COLOR"]
    assert spec.default == ""
    assert spec.required is True


def test_parse_inline_type_annotations():
    specs = parse_env_example(TEMPLATE)
    assert specs["PORT"].type == "int"
    assert specs["DEBUG"].type == "bool"
    assert specs["DATABASE_URL"].type == "url"
    assert specs["API_TOKEN"].type == "secret"
    assert specs["APP_NAME"].type == "string"


def test_parse_type_annotation_on_quoted_value():
    assert parse_env_example('PORT="8080" # type: int')["PORT"].type == "int"


def test_parse_required_is_empty_value_and_default_otherwise():
    specs = parse_env_example(TEMPLATE)
    assert specs["APP_NAME"].required is False
    assert specs["APP_NAME"].default == "demo"
    assert specs["DATABASE_URL"].required is True


def test_parse_records_line_numbers():
    assert parse_env_example("\n# c\nA=1\n")["A"].line == 3


def test_parse_rejects_unknown_type_annotation():
    with pytest.raises(EnvExampleError, match="line 1"):
        parse_env_example("A=1 # type: float")


def test_parse_rejects_duplicate_key():
    with pytest.raises(EnvExampleError, match="duplicate key A"):
        parse_env_example("A=1\nA=2")


def test_parse_rejects_unterminated_quote():
    with pytest.raises(EnvExampleError, match="unterminated"):
        parse_env_example('A="oops')


def test_parse_rejects_line_without_equals_without_echoing_it():
    with pytest.raises(EnvExampleError) as exc:
        parse_env_example("supersecretvalue")
    assert "supersecretvalue" not in str(exc.value)


# ---- C2: validation -------------------------------------------------------

def test_valid_config_has_no_findings():
    report = check_env_contract(TEMPLATE, {
        "DATABASE_URL": "postgres://db/app",
        "API_TOKEN": "tok-123",
        "PORT": "9000",
        "DEBUG": "yes",
    })
    assert report.ok
    assert render_report(report).startswith("OK")


def test_optional_keys_may_be_omitted():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t"})
    assert report.ok


def test_missing_required_key_is_reported():
    report = check_env_contract(TEMPLATE, {"API_TOKEN": "t"})
    assert kinds(report) == [("missing", "DATABASE_URL")]


def test_empty_required_value_counts_as_missing():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": ""})
    assert kinds(report) == [("missing", "API_TOKEN")]


def test_none_value_counts_as_missing():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": None, "API_TOKEN": "t"})
    assert kinds(report) == [("missing", "DATABASE_URL")]


def test_extra_undocumented_key_is_reported():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t", "NEW_FLAG": "1"})
    assert kinds(report) == [("extra", "NEW_FLAG")]


def test_extra_key_alone_is_reported_without_missing_when_all_required_present():
    report = check_env_contract("A=\nB=ok", {"A": "1", "ZZ": "x"})
    assert kinds(report) == [("extra", "ZZ")]


def test_int_type_mismatch_is_reported():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "tok-abc", "PORT": "eighty"})
    assert kinds(report) == [("type", "PORT")]
    assert "expected int" in report.findings[0].message


def test_int_accepts_signed_digits():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t", "PORT": "-5"})
    assert report.ok


def test_bool_type_mismatch_is_reported():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t", "DEBUG": "maybe"})
    assert kinds(report) == [("type", "DEBUG")]


def test_bool_accepts_documented_spellings_case_insensitively():
    for spelling in ("TRUE", "off", "0", "No"):
        report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t", "DEBUG": spelling})
        assert report.ok, spelling


def test_url_type_mismatch_is_reported():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "not a url", "API_TOKEN": "t"})
    assert kinds(report) == [("type", "DATABASE_URL")]


def test_bool_candidate_value_is_normalised_before_type_check():
    report = check_env_contract(TEMPLATE, {"DATABASE_URL": "https://x", "API_TOKEN": "t", "DEBUG": False})
    assert report.ok


def test_findings_are_sorted_and_deterministic():
    candidate = {"PORT": "x", "ZED": "1", "ALPHA": "2"}
    first = check_env_contract(TEMPLATE, candidate)
    second = check_env_contract(TEMPLATE, dict(reversed(list(candidate.items()))))
    assert first == second
    assert kinds(first) == [
        ("extra", "ALPHA"),
        ("missing", "API_TOKEN"),
        ("missing", "DATABASE_URL"),
        ("type", "PORT"),
        ("extra", "ZED"),
    ]


def test_accepts_prebuilt_spec_mapping():
    specs = parse_env_example("PORT=1 # type: int")
    assert kinds(check_env_contract(specs, {"PORT": "abc"})) == [("type", "PORT")]


# ---- C3: masking ----------------------------------------------------------

def test_secret_annotated_value_is_masked_in_type_error_and_never_printed():
    report = check_env_contract("CRED= # type: secret\nPORT=1 # type: int", {"CRED": "sk-LEAKme", "PORT": "sk-LEAKme"})
    text = render_report(report)
    assert "sk-LEAKme" not in text
    assert "sk-LEAKme" not in repr(report)
    assert kinds(report) == [("type", "PORT")]


def test_secret_annotated_key_masks_type_mismatch_value():
    report = check_env_contract("CERT= # type: secret\nPORT=1 # type: int", {"CERT": "hunter2hunter2", "PORT": "x"})
    assert "hunter2" not in render_report(report)


def test_sensitive_named_value_is_masked_in_type_error():
    report = check_env_contract("DB_PASSWORD=x # type: int", {"DB_PASSWORD": "pw-raw-9981"})
    assert kinds(report) == [("type", "DB_PASSWORD")]
    assert "pw-raw-9981" not in render_report(report)
    assert MASK in render_report(report)


@pytest.mark.parametrize(
    "name",
    ["API_KEY", "GITHUB_TOKEN", "CLIENT_SECRET", "DB_PASSWORD", "AWS_ACCESS_KEY_ID", "PRIVATE_KEY", "api-key"],
)
def test_sensitive_names_are_detected(name):
    assert is_sensitive(name)


def test_ordinary_names_are_not_sensitive():
    assert not is_sensitive("PORT")
    assert not is_sensitive("APP_NAME")
    assert not is_sensitive("AUTHOR")


def test_mask_value_hides_sensitive_and_passes_ordinary():
    assert mask_value("API_KEY", "abc") == MASK
    assert mask_value("PORT", "8080") == "8080"
    assert mask_value("ANY_NAME", "abc", "secret") == MASK


def test_raw_secret_is_scrubbed_even_when_it_recurs_in_other_messages():
    report = check_env_contract("API_TOKEN= # type: secret\nPORT=1 # type: int",
                                {"API_TOKEN": "tok-LEAK-1", "PORT": "tok-LEAK-1"})
    assert "tok-LEAK-1" not in render_report(report)


def test_ordinary_value_containing_a_secret_is_masked():
    report = check_env_contract("API_TOKEN= # type: secret\nPORT=1 # type: int",
                                {"API_TOKEN": "tok-LEAK-1", "PORT": "x-tok-LEAK-1-x"})
    assert "tok-LEAK-1" not in render_report(report)
    assert all("tok-LEAK-1" not in f.message for f in report.findings)


def test_secret_masked_in_missing_and_extra_diagnostics():
    report = check_env_contract("API_TOKEN=", {"EXTRA_SECRET": "zzz-raw"})
    text = render_report(report)
    assert "zzz-raw" not in text
    assert [f.kind for f in report.findings] == ["missing", "extra"]


def test_render_report_lists_each_finding_once_per_line():
    report = check_env_contract(TEMPLATE, {"PORT": "x"})
    lines = render_report(report).splitlines()
    assert lines[0].startswith("3 problem")
    assert len(lines) == 1 + len(report.findings)
