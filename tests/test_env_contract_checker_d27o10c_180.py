import pytest

from repo_ready.env_contract_checker_d27o10c_180 import (
    MASK,
    EnvCheckReport,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

TEMPLATE = """\
# Application settings
APP_NAME=demo
PORT=8080  # type: int
DEBUG="false" # type: bool
DATABASE_URL='https://db.example.com/app' # type: url
API_KEY=replace-me # type: secret
export REGION=eu-west-1
"""

GOOD = {
    "APP_NAME": "demo",
    "PORT": "8080",
    "DEBUG": "true",
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "API_KEY": "s3cr3t-value",
    "REGION": "us-east-1",
}


def test_parse_comments_quotes_exports_and_types():
    entries = parse_env_example(TEMPLATE)
    assert set(entries) == {"APP_NAME", "PORT", "DEBUG", "DATABASE_URL", "API_KEY", "REGION"}
    assert entries["APP_NAME"].value == "demo"
    assert entries["APP_NAME"].type is None
    assert entries["PORT"].value == "8080"
    assert entries["PORT"].type == "int"
    assert entries["DEBUG"].value == "false"
    assert entries["DEBUG"].type == "bool"
    assert entries["DATABASE_URL"].value == "https://db.example.com/app"
    assert entries["DATABASE_URL"].type == "url"
    assert entries["API_KEY"].type == "secret"
    assert entries["REGION"].value == "eu-west-1"
    assert entries["PORT"].line == 3


def test_parse_quoted_value_keeps_hash_and_spaces():
    entries = parse_env_example('A="x # not a comment"\nB=\'  spaced  \'\n')
    assert entries["A"].value == "x # not a comment"
    assert entries["B"].value == "  spaced  "


def test_parse_empty_and_hash_only_values():
    entries = parse_env_example("EMPTY=\nHASH=#note\n")
    assert entries["EMPTY"].value == ""
    assert entries["HASH"].value == ""


def test_parse_first_definition_wins():
    entries = parse_env_example("A=1\nA=2\n")
    assert entries["A"].value == "1"
    assert entries["A"].line == 1


def test_parse_ignores_unknown_type_annotation():
    entries = parse_env_example("A=1 # type: float\n")
    assert entries["A"].type is None


@pytest.mark.parametrize("text", [
    "just words\n",
    "1BAD=x\n",
    "A='unterminated\n",
    "A='quoted' trailing\n",
])
def test_parse_rejects_malformed_lines_without_echoing_values(text):
    with pytest.raises(ValueError) as exc:
        parse_env_example(text)
    assert "line 1" in str(exc.value)


def test_valid_config_has_no_findings():
    report = check_env_contract(TEMPLATE, GOOD)
    assert report.ok
    assert report.findings == ()
    assert report.render() == "ok"


def test_missing_required_key():
    candidate = dict(GOOD)
    del candidate["PORT"]
    report = check_env_contract(TEMPLATE, candidate)
    assert not report.ok
    missing = report.by_kind("missing")
    assert [f.variable for f in missing] == ["PORT"]
    assert "required" in missing[0].message


def test_none_value_counts_as_missing():
    candidate = dict(GOOD, PORT=None)
    assert [f.variable for f in check_env_contract(TEMPLATE, candidate).by_kind("missing")] == ["PORT"]


def test_extra_undocumented_key():
    candidate = dict(GOOD, UNDOCUMENTED="x")
    report = check_env_contract(TEMPLATE, candidate)
    extra = report.by_kind("extra")
    assert [f.variable for f in extra] == ["UNDOCUMENTED"]
    assert report.by_kind("missing") == ()


def test_none_extra_value_is_ignored():
    assert check_env_contract(TEMPLATE, dict(GOOD, OPTIONAL=None)).ok


@pytest.mark.parametrize("name,value", [
    ("PORT", "eighty"),
    ("PORT", "80.5"),
    ("PORT", ""),
    ("DEBUG", "maybe"),
    ("DATABASE_URL", "not a url"),
    ("DATABASE_URL", "db.example.com"),
    ("DATABASE_URL", "://missing-scheme"),
    ("DATABASE_URL", "postgres://"),
])
def test_type_mismatch(name, value):
    report = check_env_contract(TEMPLATE, dict(GOOD, **{name: value}))
    assert [f.variable for f in report.by_kind("type_mismatch")] == [name]
    assert report.by_kind("missing") == ()


@pytest.mark.parametrize("value", ["7", "-3", "+12"])
def test_int_accepts_signed_digits(value):
    assert check_env_contract(TEMPLATE, dict(GOOD, PORT=value)).ok


@pytest.mark.parametrize("value", ["TRUE", "0", "off", "Yes"])
def test_bool_accepts_common_words(value):
    assert check_env_contract(TEMPLATE, dict(GOOD, DEBUG=value)).ok


def test_non_string_candidate_values_are_converted():
    assert check_env_contract(TEMPLATE, dict(GOOD, PORT=8080, DEBUG=True)).ok


def test_type_mismatch_shows_non_secret_value():
    report = check_env_contract(TEMPLATE, dict(GOOD, PORT="eighty"))
    assert "eighty" in report.findings[0].message


def test_findings_are_sorted_by_kind_then_name():
    candidate = dict(GOOD, PORT="x", ZED="1", ALPHA="2")
    candidate.pop("APP_NAME")
    report = check_env_contract(TEMPLATE, candidate)
    assert [(f.kind, f.variable) for f in report.findings] == [
        ("missing", "APP_NAME"),
        ("extra", "ALPHA"),
        ("extra", "ZED"),
        ("type_mismatch", "PORT"),
    ]


def test_secret_type_mismatch_is_masked_everywhere():
    # Secret annotated values have no type check, so they never mismatch;
    # sensitive-named int values do and must be masked.
    template = "DB_PASSWORD=x # type: int\n"
    report = check_env_contract(template, {"DB_PASSWORD": "hunter2-raw"})
    assert [f.variable for f in report.by_kind("type_mismatch")] == ["DB_PASSWORD"]
    rendered = report.render()
    assert "hunter2-raw" not in rendered
    assert MASK in rendered
    assert "hunter2-raw" not in repr(report)


def test_secret_values_never_appear_in_output():
    secret = "super-secret-token-value"
    candidate = dict(GOOD, API_KEY=secret, PORT="bad")
    report = check_env_contract(TEMPLATE, candidate)
    rendered = report.render()
    assert secret not in rendered
    assert "bad" in rendered


def test_sensitive_named_value_masked_without_secret_annotation():
    template = "STRIPE_TOKEN=x # type: url\n"
    report = check_env_contract(template, {"STRIPE_TOKEN": "raw-not-a-url"})
    assert "raw-not-a-url" not in report.render()
    assert MASK in report.render()


def test_secret_annotation_with_missing_key_does_not_leak():
    report = check_env_contract("API_KEY=x # type: secret\n", {})
    assert report.render().startswith("missing:")
    assert "x" not in report.render().split("API_KEY")[0]


@pytest.mark.parametrize("name", [
    "API_KEY", "DB_PASSWORD", "auth_header", "PRIVATE_KEY", "github_token", "CLIENT_SECRET",
])
def test_sensitive_names(name):
    assert is_sensitive_name(name)
    assert mask_value(name, "value") == MASK


@pytest.mark.parametrize("name", ["PORT", "KEYBOARD_LAYOUT", "TOKENIZER_MODE", "APP_NAME"])
def test_non_sensitive_names(name):
    assert not is_sensitive_name(name)
    assert mask_value(name, "value") == "value"


def test_mask_value_with_explicit_secret_flag():
    assert mask_value("PLAIN", "value", secret=True) == MASK


def test_entry_secret_property():
    entries = parse_env_example("A=1 # type: secret\nB=2\nC_TOKEN=3\n")
    assert entries["A"].secret
    assert not entries["B"].secret
    assert entries["C_TOKEN"].secret


def test_empty_template_and_candidate():
    assert check_env_contract("", {}).ok


def test_empty_template_reports_extra_keys():
    report = check_env_contract("", {"ONLY": "1"})
    assert [f.kind for f in report.findings] == ["extra"]


def test_report_by_kind_and_render_multiline():
    report = check_env_contract("A=1\nB=2\n", {"C": "x"})
    assert isinstance(report, EnvCheckReport)
    assert len(report.by_kind("missing")) == 2
    assert report.render().count("\n") == 2
