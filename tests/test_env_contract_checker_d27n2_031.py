import pytest

from repo_ready.env_contract_checker_d27n2_031 import (
    MASK,
    EnvCheckReport,
    check_env,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo
PORT=8080 # type: int
DEBUG=false # type: bool
HOMEPAGE="https://example.com" # type: url
DB_PASSWORD=changeme
API_TOKEN=abc123 # type: secret
export GREETING='hello world'
"""


def test_parse_skips_comments_and_blank_lines():
    entries = parse_env_example(EXAMPLE)
    assert sorted(entries) == [
        "API_TOKEN",
        "APP_NAME",
        "DB_PASSWORD",
        "DEBUG",
        "GREETING",
        "HOMEPAGE",
        "PORT",
    ]


def test_parse_reads_type_annotations_and_lines():
    entries = parse_env_example(EXAMPLE)
    assert entries["PORT"].type == "int"
    assert entries["DEBUG"].type == "bool"
    assert entries["HOMEPAGE"].type == "url"
    assert entries["API_TOKEN"].type == "secret"
    assert entries["APP_NAME"].type == "string"
    assert entries["PORT"].line == 3


def test_parse_quoted_values_and_escapes():
    entries = parse_env_example('A="x # not comment"\nB=\'y\'\nC="say \\"hi\\""\n')
    assert set(entries) == {"A", "B", "C"}
    assert entries["A"].type == "string"


def test_parse_quoted_value_with_type_comment():
    entries = parse_env_example('PORT="80" # type: int\n')
    assert entries["PORT"].type == "int"


def test_parse_marks_sensitive_names_as_secret():
    entries = parse_env_example(EXAMPLE)
    assert entries["DB_PASSWORD"].secret is True
    assert entries["API_TOKEN"].secret is True
    assert entries["APP_NAME"].secret is False


def test_parse_empty_text_gives_no_entries():
    assert parse_env_example("") == {}
    assert parse_env_example("# only a comment\n\n") == {}


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_env_example(None)


@pytest.mark.parametrize(
    "text",
    [
        "just words\n",
        "1BAD=x\n",
        'A="unterminated\n',
        'A="x" trailing\n',
        "A=x # type: float\n",
    ],
)
def test_parse_rejects_malformed_lines(text):
    with pytest.raises(ValueError):
        parse_env_example(text)


def test_parse_rejects_duplicate_key():
    with pytest.raises(ValueError, match="duplicate key A"):
        parse_env_example("A=1\nA=2\n")


def test_valid_config_is_ok():
    report = check_env(
        EXAMPLE,
        {
            "APP_NAME": "demo",
            "PORT": "8080",
            "DEBUG": "yes",
            "HOMEPAGE": "https://example.org/x",
            "DB_PASSWORD": "s3cret",
            "API_TOKEN": "tok",
            "GREETING": "hi",
        },
    )
    assert isinstance(report, EnvCheckReport)
    assert report.ok
    assert report.format() == "ok"
    assert report.findings == ()


def test_missing_required_keys_reported_sorted():
    report = check_env(EXAMPLE, {"APP_NAME": "demo"})
    assert not report.ok
    assert [f.variable for f in report.missing] == [
        "API_TOKEN",
        "DB_PASSWORD",
        "DEBUG",
        "GREETING",
        "HOMEPAGE",
        "PORT",
    ]
    assert all(f.kind == "missing" for f in report.missing)


def test_empty_and_none_values_count_as_missing():
    report = check_env("A=x\nB=y\n", {"A": "", "B": None})
    assert [f.variable for f in report.missing] == ["A", "B"]


def test_extra_undocumented_keys_reported():
    report = check_env("A=x\n", {"A": "1", "ZED": "2", "BETA": "3"})
    assert [f.variable for f in report.extra] == ["BETA", "ZED"]
    assert report.missing == []
    assert report.type_errors == []


def test_type_errors_int_bool_url():
    report = check_env(
        EXAMPLE,
        {
            "APP_NAME": "demo",
            "PORT": "eighty",
            "DEBUG": "maybe",
            "HOMEPAGE": "not a url",
            "DB_PASSWORD": "x",
            "API_TOKEN": "y",
            "GREETING": "z",
        },
    )
    assert [f.variable for f in report.type_errors] == ["DEBUG", "HOMEPAGE", "PORT"]
    assert report.missing == []
    assert "expected int" in report.type_errors[2].message


@pytest.mark.parametrize(
    "value", ["0", "-12", "+7", "42"]
)
def test_int_accepts_integers(value):
    assert check_env("PORT=1 # type: int\n", {"PORT": value}).ok


@pytest.mark.parametrize("value", ["1.5", "1e3", "12a", " 3"])
def test_int_rejects_non_integers(value):
    report = check_env("PORT=1 # type: int\n", {"PORT": value})
    assert [f.kind for f in report.findings] == ["type"]


@pytest.mark.parametrize("value", ["true", "FALSE", "1", "0", "Yes", "off"])
def test_bool_accepts_common_spellings(value):
    assert check_env("F=x # type: bool\n", {"F": value}).ok


def test_bool_rejects_other_values():
    report = check_env("F=x # type: bool\n", {"F": "perhaps"})
    assert len(report.type_errors) == 1


@pytest.mark.parametrize("value", ["https://a.b/c", "postgres://u@h/db"])
def test_url_accepts_absolute_urls(value):
    assert check_env("U=x # type: url\n", {"U": value}).ok


@pytest.mark.parametrize("value", ["example.com", "http://", "ht tp://x", "://x"])
def test_url_rejects_invalid_urls(value):
    report = check_env("U=x # type: url\n", {"U": value})
    assert len(report.type_errors) == 1


def test_non_string_candidate_values_are_coerced():
    report = check_env("PORT=1 # type: int\nON=x # type: bool\n", {"PORT": 8080, "ON": True})
    assert report.ok


def test_bool_candidate_fails_int_type():
    report = check_env("PORT=1 # type: int\n", {"PORT": False})
    assert [f.kind for f in report.findings] == ["type"]


def test_secret_value_never_appears_in_diagnostics():
    raw = "hunter2-SUPER-SECRET"
    report = check_env(
        "DB_PASSWORD=x\nAPI_KEY=y # type: secret\nPORT=1 # type: int\nDB_TOKEN=z # type: int\n",
        {"DB_PASSWORD": "", "API_KEY": raw, "PORT": "eighty", "DB_TOKEN": raw},
    )
    text = report.format()
    assert raw not in text
    assert MASK in text
    assert [f.kind for f in report.findings] == ["missing", "type", "type"]
    assert raw not in report.findings[0].message


def test_sensitive_name_value_masked_on_type_error():
    raw = "not-an-int-secret-value"
    report = check_env("DB_TOKEN=x # type: int\n", {"DB_TOKEN": raw})
    assert raw not in report.format()
    assert report.type_errors[0].message == f"DB_TOKEN: expected int, got {MASK}"


def test_plain_value_shown_on_type_error():
    report = check_env("PORT=1 # type: int\n", {"PORT": "abc"})
    assert report.type_errors[0].message == "PORT: expected int, got 'abc'"


def test_extra_secret_key_name_only_in_diagnostics():
    raw = "leaked-value-123"
    report = check_env("A=x\n", {"A": "1", "MY_SECRET": raw})
    assert raw not in report.format()
    assert "MY_SECRET" in report.format()


@pytest.mark.parametrize(
    "name",
    ["DB_PASSWORD", "api_token", "AWS_SECRET_ACCESS", "PRIVATE_KEY", "GH_CREDENTIAL", "AUTH_HEADER", "API_KEY", "KEY"],
)
def test_is_sensitive_name_true(name):
    assert is_sensitive_name(name)


@pytest.mark.parametrize("name", ["PORT", "APP_NAME", "MONKEY", "DEBUG"])
def test_is_sensitive_name_false(name):
    assert not is_sensitive_name(name)


def test_check_env_rejects_non_mapping_candidate():
    with pytest.raises(TypeError):
        check_env("A=x\n", ["A", "1"])


def test_check_env_rejects_non_string_example():
    with pytest.raises(TypeError):
        check_env(None, {})


def test_check_env_propagates_parse_errors():
    with pytest.raises(ValueError):
        check_env("A=x # type: float\n", {"A": "1"})


def test_findings_sorted_by_kind_then_name():
    report = check_env("B=x\nA=x # type: int\n", {"A": "z", "Z": "1", "Y": "2"})
    assert [(f.kind, f.variable) for f in report.findings] == [
        ("missing", "B"),
        ("extra", "Y"),
        ("extra", "Z"),
        ("type", "A"),
    ]
