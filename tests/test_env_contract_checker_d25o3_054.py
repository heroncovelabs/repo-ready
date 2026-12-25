import pytest

from repo_ready.env_contract_checker_d25o3_054 import (
    MASK,
    EnvExampleParseError,
    TypeMismatch,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# Service settings

PORT=8080  # type: int
export DEBUG=false # type: bool
SITE="https://example.com/#top" # type: url
SIGNING=changeme # type: secret
NAME='my # app'
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SITE": "http://localhost:3000",
    "SIGNING": "s3cr3t-value",
    "NAME": "",
}


def test_parses_comments_quotes_and_annotations():
    specs = parse_env_example(TEMPLATE)
    assert {name: (spec.type, spec.value) for name, spec in specs.items()} == {
        "PORT": ("int", "8080"),
        "DEBUG": ("bool", "false"),
        "SITE": ("url", "https://example.com/#top"),
        "SIGNING": ("secret", "changeme"),
        "NAME": (None, "my # app"),
    }
    assert specs["PORT"].line == 3


def test_parses_edge_values_and_bom():
    text = '\N{ZERO WIDTH NO-BREAK SPACE}A="x\\"y\\\\z"\nB=a#b\nC= # type:int\nD=\n'
    specs = parse_env_example(text)
    assert [specs[n].value for n in "ABCD"] == ['x"y\\z', "a#b", "", ""]
    assert specs["C"].type == "int"


def test_repeated_key_keeps_secret_annotation():
    specs = parse_env_example("A=1 # type: secret\nA=2 # type: int\n")
    assert specs["A"].type == "secret"
    assert specs["A"].value == "2"


def test_spec_repr_hides_value():
    assert "changeme" not in repr(parse_env_example(TEMPLATE))


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='hunter2", 'A="x" hunter2', "A=x # type: hunter2", "A=x # type:"],
)
def test_parse_errors_report_line_without_content(line):
    with pytest.raises(EnvExampleParseError) as caught:
        parse_env_example("OK=1\n" + line)
    assert caught.value.line == 2
    assert "hunter2" not in str(caught.value)


def test_valid_config():
    report = check_env_contract(TEMPLATE, VALID)
    assert report.ok
    assert report.format() == "environment matches contract"
    assert report.to_dict() == {"ok": True, "missing": (), "extra": (), "mismatches": ()}


def test_missing_and_extra_keys_are_sorted_and_value_free():
    report = check_env_contract("B=\nA=\n", {"Z": "zzz-value", "Y": "yyy-value"})
    assert report.missing == ("A", "B")
    assert report.extra == ("Y", "Z")
    assert not report.ok
    assert report.format() == (
        "missing required key: A\nmissing required key: B\n"
        "undocumented key: Y\nundocumented key: Z"
    )


def test_type_mismatches_show_harmless_values():
    report = check_env_contract(TEMPLATE, {**VALID, "PORT": "eighty", "DEBUG": "maybe", "SITE": "nope"})
    assert report.mismatches == (
        TypeMismatch("DEBUG", "bool", "'maybe'"),
        TypeMismatch("PORT", "int", "'eighty'"),
        TypeMismatch("SITE", "url", "'nope'"),
    )
    assert "type mismatch: PORT expected int, got 'eighty'" in report.format()


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("int", ""),
        ("int", "1.5"),
        ("int", " 1"),
        ("bool", ""),
        ("url", "example.com"),
        ("url", "http://"),
        ("url", "http://host:abc"),
        ("url", "http://a b"),
        ("url", "http://[bad"),
    ],
)
def test_invalid_typed_values(kind, value):
    report = check_env_contract(f"V= # type: {kind}", {"V": value})
    assert [m.name for m in report.mismatches] == ["V"]


def test_file_url_is_valid():
    assert check_env_contract("V= # type: url", {"V": "file:///tmp/x"}).ok


def test_sensitive_names():
    assert is_sensitive_name("api_key")
    assert is_sensitive_name("DB_PASSWORD")
    assert not is_sensitive_name("PORT")


@pytest.mark.parametrize("name", ["DB_PASS", "SMTP_PASS", "smtp_pass", "PASS"])
def test_pass_names_are_masked(name):
    assert is_sensitive_name(name)
    report = check_env_contract(f"{name}= # type: int", {name: "hunter2"})
    assert report.mismatches == (TypeMismatch(name, "int", MASK),)
    assert "hunter2" not in report.format()


def test_pass_value_is_hidden_in_other_mismatches():
    report = check_env_contract("N= # type: int", {"N": "x-hunter2", "DB_PASS": "hunter2"})
    assert report.mismatches == (TypeMismatch("N", "int", MASK),)
    assert "hunter2" not in report.format() + repr(report)


@pytest.mark.parametrize(
    ("template", "candidate", "raw"),
    [
        ("API_TOKEN= # type: int", {"API_TOKEN": "tok-123"}, "tok-123"),
        ("A= # type: secret\nA= # type: int", {"A": "abc"}, ""),
        ("SITE= # type: url", {"SITE": "user:pw9@host"}, "pw9"),
        ("N= # type: int\nS= # type: secret", {"N": "x-zzz9", "S": "zzz9"}, "zzz9"),
        ("N= # type: int", {"N": "x-zzz9", "OTHER_TOKEN": "zzz9"}, "zzz9"),
        ("N= # type: int\nS=zzz9 # type: secret", {"N": "zzz9"}, "zzz9"),
    ],
)
def test_secrets_never_appear(template, candidate, raw):
    report = check_env_contract(template, candidate)
    output = report.format() + repr(report) + repr(report.to_dict())
    if raw:
        assert raw not in output
    else:
        # A secret annotation is sticky, so any string is accepted.
        assert not report.mismatches


def test_masked_mismatch_uses_mask():
    report = check_env_contract("API_TOKEN= # type: int", {"API_TOKEN": "tok-123"})
    assert report.mismatches == (TypeMismatch("API_TOKEN", "int", MASK),)


@pytest.mark.parametrize(
    ("template", "candidate"),
    [(None, {}), ("", []), ("", {1: "x"}), ("", {"A": 12345})],
)
def test_wrong_input_types(template, candidate):
    with pytest.raises(TypeError) as caught:
        check_env_contract(template, candidate)
    assert "12345" not in str(caught.value)
