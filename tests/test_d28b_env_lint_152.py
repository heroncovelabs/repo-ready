import dataclasses

import pytest

from repo_ready.d28b_env_lint_152 import (
    DUPLICATE_KEY,
    MALFORMED,
    SECRET_VALUE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    lint_env_file,
    parse_env,
)

# Credential-shaped values are assembled from parts so no literal appears here.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"


def codes(report: EnvLintReport) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in report.issues]


# --- happy paths -----------------------------------------------------------


def test_clean_file_has_entries_and_no_issues():
    text = "# settings\n\nHOST=localhost\nexport PORT=8080\nNAME='my app'\nGREETING=\"hi there\"\n"
    report = lint_env(text)
    assert report.ok
    assert report.issues == ()
    assert report.entries == (
        EnvEntry(3, "HOST", "localhost", False),
        EnvEntry(4, "PORT", "8080", False),
        EnvEntry(5, "NAME", "my app", True),
        EnvEntry(6, "GREETING", "hi there", True),
    )


def test_parse_env_matches_lint_entries():
    text = "A=1\nB='2'\n"
    assert parse_env(text) == lint_env(text).entries


def test_inline_comments_are_stripped():
    entries = parse_env("A=value # note\nB='quoted' # note\nC=x#y\n")
    assert [entry.value for entry in entries] == ["value", "quoted", "x#y"]


def test_double_quote_escapes_and_literal_single_quotes():
    entries = parse_env('A="line\\nnext\\t\\"q\\" \\\\ \\x"\nB=\'raw\\n\'\n')
    assert entries[0].value == 'line\nnext\t"q" \\ \\x'
    assert entries[1].value == "raw\\n"


def test_empty_values_are_allowed():
    report = lint_env("A=\nB=''\nC=\"\"\nPASSWORD=\n")
    assert report.ok
    assert [entry.value for entry in report.entries] == ["", "", "", ""]


def test_crlf_cr_and_bom_are_handled():
    report = lint_env("\ufeffA=1\r\nB=2\rC=3")
    assert report.ok
    assert [(entry.line, entry.key) for entry in report.entries] == [(1, "A"), (2, "B"), (3, "C")]


def test_indented_assignment_and_comment():
    report = lint_env("   A=1\n\t# comment\n")
    assert report.ok
    assert report.entries == (EnvEntry(1, "A", "1", False),)


def test_lint_env_file_reads_utf8(tmp_path):
    path = tmp_path / ".env"
    path.write_text("A=1\nA=2\n", encoding="utf-8")
    assert codes(lint_env_file(path)) == [(2, DUPLICATE_KEY)]
    assert lint_env_file(str(path)) == lint_env_file(path)


# --- empty inputs ----------------------------------------------------------


@pytest.mark.parametrize("text", ["", "\n", "   \n\t\n", "# only comments\n#\n", "\ufeff"])
def test_empty_or_comment_only_input(text):
    assert lint_env(text) == EnvLintReport((), ())
    assert parse_env(text) == ()


# --- duplicate keys ----------------------------------------------------------


def test_duplicate_keys_flag_each_repeat_with_first_line():
    report = lint_env("A=1\nB=2\nA=3\nA=4\n")
    assert codes(report) == [(3, DUPLICATE_KEY), (4, DUPLICATE_KEY)]
    assert all("first defined on line 1" in issue.message for issue in report.issues)
    assert len(report.entries) == 4


def test_duplicate_detection_is_case_sensitive_and_ignores_export():
    report = lint_env("a=1\nA=2\nexport a=3\n")
    assert codes(report) == [(3, DUPLICATE_KEY)]
    assert report.issues[0].key == "a"


# --- unquoted whitespace -----------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["A=hello world", "A= value", "A=value ", "A =value", "A=\tvalue", "A = 'v'"],
)
def test_unquoted_whitespace_is_flagged(line):
    report = lint_env(line)
    assert {issue.code for issue in report.issues} == {UNQUOTED_WHITESPACE}
    assert report.entries[0].key == "A"


def test_whitespace_inside_quotes_is_fine():
    assert lint_env("A='hello world'\nB=\" padded \"\n").ok


def test_multiple_whitespace_problems_on_one_line_are_all_reported():
    report = lint_env("A = a b ")
    messages = [issue.message for issue in report.issues]
    assert messages == sorted(messages)
    assert len(messages) == 3


# --- secret-like values ------------------------------------------------------


@pytest.mark.parametrize("value", [AWS_KEY, GITHUB_TOKEN, "'" + PEM_HEADER + "'"])
def test_secret_shaped_values_are_flagged_under_any_key(value):
    report = lint_env(f"HARMLESS_NAME={value}")
    assert codes(report) == [(1, SECRET_VALUE)]


def test_secret_messages_never_echo_the_value():
    report = lint_env(f"X={AWS_KEY}\nDB_PASSWORD=hunter2\n")
    assert codes(report) == [(1, SECRET_VALUE), (2, SECRET_VALUE)]
    for issue in report.issues:
        assert AWS_KEY not in issue.message
        assert "hunter2" not in issue.message


@pytest.mark.parametrize(
    "key", ["API_KEY", "github_token", "AppSecret", "DB_PASSWD", "PRIVATEKEY"]
)
def test_secret_named_keys_with_values_are_flagged(key):
    assert codes(lint_env(f"{key}=hunter2")) == [(1, SECRET_VALUE)]


@pytest.mark.parametrize("value", ["${DB_PASSWORD}", "<set-me>", "", "''"])
def test_placeholders_for_secret_named_keys_are_allowed(value):
    assert lint_env(f"DB_PASSWORD={value}").ok


def test_non_secret_keys_with_plain_values_are_allowed():
    assert lint_env("TOKEN_COUNT_LABEL_X=\nDEBUG=true\nAKIA_SHORT=AKIA123\n").ok


# --- malformed input ---------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        ("JUSTTEXT", "missing '='"),
        ("=value", "invalid key name"),
        ("1ABC=x", "invalid key name"),
        ("MY-KEY=x", "invalid key name"),
        ("A='unterminated", "unterminated ' quote"),
        ('A="unterminated', 'unterminated " quote'),
        ('A="trailing\\"', 'unterminated " quote'),
        ("A='v' extra", "unexpected text after closing quote"),
        ("export", "missing '='"),
    ],
)
def test_malformed_lines(line, fragment):
    report = lint_env(f"OK=1\n{line}\n")
    assert codes(report) == [(2, MALFORMED)]
    assert fragment in report.issues[0].message
    assert report.entries == (EnvEntry(1, "OK", "1", False),)
    with pytest.raises(EnvLintError) as excinfo:
        parse_env(f"OK=1\n{line}\n")
    assert excinfo.value.line == 2
    assert str(excinfo.value).startswith("line 2: ")
    assert isinstance(excinfo.value, ValueError)


def test_parse_env_raises_on_first_malformed_line():
    with pytest.raises(EnvLintError) as excinfo:
        parse_env("BAD\nALSO BAD\n")
    assert excinfo.value.line == 1


@pytest.mark.parametrize("bad", [None, 42, b"A=1", ["A=1"]])
def test_non_string_text_is_rejected(bad):
    with pytest.raises(TypeError, match="text must be str"):
        lint_env(bad)
    with pytest.raises(TypeError, match="text must be str"):
        parse_env(bad)


@pytest.mark.parametrize("bad", [None, 3, b".env"])
def test_lint_env_file_rejects_non_path(bad):
    with pytest.raises(TypeError, match="path must be"):
        lint_env_file(bad)


# --- ordering and immutability -----------------------------------------------


def test_issues_are_sorted_by_line_then_code():
    text = f"A=1\nBAD\nA= {AWS_KEY}\n"
    report = lint_env(text)
    assert codes(report) == [
        (2, MALFORMED),
        (3, DUPLICATE_KEY),
        (3, SECRET_VALUE),
        (3, UNQUOTED_WHITESPACE),
    ]
    assert list(report.issues) == sorted(report.issues)
    assert lint_env(text) == report


def test_results_are_frozen():
    report = lint_env("A=1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.issues = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.entries[0].value = "2"  # type: ignore[misc]
    issue = EnvIssue(1, MALFORMED, "", "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        issue.line = 2  # type: ignore[misc]
