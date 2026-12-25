import pytest

from repo_ready.env_contract_checker_d25o5_093 import (
    MASK,
    EnvExampleError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# Service settings

PORT=8000  # type: int
DEBUG=false # type: bool
export SITE_URL="https://example.com/#home"  # type: url
SESSION='abc # not a comment'  # type: secret
NAME=demo
"""

VALID = {
    "PORT": "-12",
    "DEBUG": "YES",
    "SITE_URL": "http://localhost:8080/path",
    "SESSION": "anything",
    "NAME": "",
}


def test_parses_comments_quotes_and_annotations():
    entries = parse_env_example(TEMPLATE)
    assert [(e.key, e.type, e.default, e.line) for e in entries.values()] == [
        ("PORT", "int", "8000", 3),
        ("DEBUG", "bool", "false", 4),
        ("SITE_URL", "url", "https://example.com/#home", 5),
        ("SESSION", "secret", "abc # not a comment", 6),
        ("NAME", "str", "demo", 7),
    ]


def test_parses_edge_values():
    text = '\ufeffA= # type: int\r\nB=x#y\r\nC="q\\"\\n"#c\r\nD=\r\n'
    entries = parse_env_example(text)
    assert [(e.default, e.type) for e in entries.values()] == [
        ("", "int"),
        ("x#y", "str"),
        ('q"\n', "str"),
        ("", "str"),
    ]


def test_repeated_key_stays_secret():
    entries = parse_env_example("A=1 # type: secret\nA=2 # type: int\n")
    assert entries["A"].type == "secret"
    assert entries["A"].default == "2"


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', 'A="x" hunter2', "A=1 # type: hunter2"],
)
def test_malformed_template_raises_without_echoing_content(line):
    with pytest.raises(EnvExampleError, match="line 1") as info:
        parse_env_example(line)
    assert "hunter2" not in str(info.value)


def test_valid_config():
    report = check_env_contract(TEMPLATE, VALID)
    assert report.ok
    assert report.diagnostics == ()
    assert report.render() == "ok"


def test_missing_and_extra_keys_are_sorted():
    report = check_env_contract("B=\nA=\n", {"Z": "1", "Y": "2"})
    assert report.missing == ("A", "B")
    assert report.extra == ("Y", "Z")
    assert report.render() == (
        "missing_key: required key 'A' is not set\n"
        "missing_key: required key 'B' is not set\n"
        "extra_key: key 'Y' is not documented\n"
        "extra_key: key 'Z' is not documented"
    )


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", "maybe"),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:port"),
        ("url", "http://ho st"),
        ("url", "http://[bad"),
    ],
)
def test_type_errors(kind, value):
    report = check_env_contract(f"A= # type: {kind}", {"A": value})
    assert report.mismatched == ("A",)
    assert report.render() == f"type_mismatch: key 'A' expects type {kind}, got {value!r}"


@pytest.mark.parametrize(
    ("template", "key"),
    [
        ("API_TOKEN= # type: int", "API_TOKEN"),
        ("DB_PASSWORD= # type: bool", "DB_PASSWORD"),
        ("SIGNING_KEY= # type: url", "SIGNING_KEY"),
        ("PLAIN= # type: secret\nPLAIN= # type: int", "PLAIN_MISSING"),
    ],
)
def test_sensitive_values_never_appear(template, key):
    report = check_env_contract(template, {key: "hunter2"})
    assert not report.ok
    assert "hunter2" not in report.render()
    assert "hunter2" not in repr(report)


def test_sensitive_mismatch_is_masked():
    report = check_env_contract("API_TOKEN= # type: int", {"API_TOKEN": "hunter2"})
    assert report.render() == f"type_mismatch: key 'API_TOKEN' expects type int, got '{MASK}'"


def test_secret_copied_into_plain_key_is_masked():
    report = check_env_contract(
        "S= # type: secret\nPORT= # type: int", {"S": "hunter2", "PORT": "x-hunter2"}
    )
    assert report.mismatched == ("PORT",)
    assert "hunter2" not in repr(report)


def test_credentials_in_bad_url_are_masked():
    report = check_env_contract("U= # type: url", {"U": "user:hunter2@host"})
    assert report.mismatched == ("U",)
    assert "hunter2" not in repr(report)


def test_entry_repr_masks_defaults():
    entries = parse_env_example("A=hunter2 # type: secret\nAPI_KEY=hunter3\nB=shown")
    text = repr(entries)
    assert "hunter" not in text
    assert "shown" in text


@pytest.mark.parametrize(
    ("name", "expected"),
    [("API_KEY", True), ("apiKey", True), ("DB_PWD", True), ("MONKEY", False), ("PORT", False)],
)
def test_sensitive_names(name, expected):
    assert is_sensitive_name(name) is expected


@pytest.mark.parametrize("candidate", [None, [("A", "1")], {1: "x"}, {"A": 1}])
def test_invalid_candidate_raises_type_error(candidate):
    with pytest.raises(TypeError):
        check_env_contract("A=", candidate)


def test_non_string_template_raises_type_error():
    with pytest.raises(TypeError):
        parse_env_example(b"A=1")
