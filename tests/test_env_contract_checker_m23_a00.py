import pytest

from repo_ready.env_contract_checker_m23_a00 import (
    EXTRA,
    MASK,
    MISSING,
    TYPE_MISMATCH,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

TEMPLATE = """\
# Service settings

PORT=8080  # type: int
export DEBUG="false" # type: bool
API_URL='https://example.com/#frag'  # type: url
SESSION=changeme # type: secret
NAME="my \\"app\\"" # display name
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "API_URL": "http://localhost:80/x",
    "SESSION": "anything",
    "NAME": "",
}


def test_parses_comments_quotes_and_annotations():
    entries = {e.name: e for e in parse_env_example(TEMPLATE).entries}
    assert list(entries) == ["API_URL", "DEBUG", "NAME", "PORT", "SESSION"]
    assert (entries["PORT"].type, entries["PORT"].value, entries["PORT"].line) == ("int", "8080", 3)
    assert (entries["DEBUG"].type, entries["DEBUG"].value) == ("bool", "false")
    assert (entries["API_URL"].type, entries["API_URL"].value) == ("url", "https://example.com/#frag")
    assert (entries["NAME"].type, entries["NAME"].value) == ("str", 'my "app"')
    assert entries["SESSION"].sensitive
    assert entries["SESSION"].value == MASK


def test_parse_edge_cases():
    text = "\N{ZERO WIDTH NO-BREAK SPACE}A=a#b\r\nB= # type: int\r\nC=#x\r\nA=last"
    entries = {e.name: e for e in parse_env_example(text).entries}
    assert entries["A"].value == "last"
    assert (entries["B"].type, entries["B"].value) == ("int", "")
    assert entries["C"].value == "#x"
    assert parse_env_example("").entries == ()


@pytest.mark.parametrize(
    "line",
    ["hunter2", 'A="hunter2', "A='hunter2' tail", "A=hunter2 # type: float", "A=hunter2 # type:"],
)
def test_parse_errors_name_the_line_without_content(line):
    with pytest.raises(ValueError, match="line 2") as info:
        parse_env_example(f"# ok\n{line}\n")
    assert "hunter2" not in str(info.value)


def test_valid_config():
    report = check_env_contract(parse_env_example(TEMPLATE), VALID)
    assert report.ok
    assert report.findings == ()
    assert report.render() == "environment contract satisfied"
    assert report.to_dict() == {"ok": True, "findings": []}


def test_missing_and_extra_keys_are_ordered():
    report = check_env_contract("B=\nA= # type: int\n", {"Z": "1", "Y": "2"})
    assert [(f.kind, f.key) for f in report.findings] == [
        (MISSING, "A"),
        (MISSING, "B"),
        (EXTRA, "Y"),
        (EXTRA, "Z"),
    ]
    assert not report.ok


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
        ("url", "http://[bad"),
        ("url", "http://a b"),
    ],
)
def test_type_mismatches(kind, value):
    report = check_env_contract(f"X= # type: {kind}", {"X": value})
    (finding,) = report.findings
    assert (finding.kind, finding.key, finding.expected, finding.value) == (
        TYPE_MISMATCH,
        "X",
        kind,
        value,
    )
    assert report.render() == f"type_mismatch: key 'X' expects {kind}, got {value!r}"


@pytest.mark.parametrize(
    "name", ["API_KEY", "DB_PASSWORD", "github_token", "apiKey", "CLIENT_SECRET", "SENTRY_DSN"]
)
def test_sensitive_names_are_masked(name):
    assert is_sensitive_name(name)
    report = check_env_contract(f"{name}=example-raw # type: int", {name: "hunter2"})
    assert report.findings[0].value == MASK
    output = repr(report) + report.render() + str(report.to_dict())
    assert "hunter2" not in output
    assert "example-raw" not in repr(parse_env_example(f"{name}=example-raw"))


def test_ordinary_names_are_not_sensitive():
    assert not is_sensitive_name("PORT")
    assert not is_sensitive_name("MONKEY_COUNT")


def test_secret_copied_into_other_values_is_masked():
    template = "S=tmpl-raw # type: secret\nA= # type: int\nB= # type: int\nC= # type: int\n"
    candidate = {
        "S": "hunter2",
        "A": "x-hunter2",
        "B": "tmpl-raw",
        "C": "postgres://u:pw@host",
    }
    report = check_env_contract(template, candidate)
    assert [f.value for f in report.findings] == [MASK, MASK, MASK]
    output = repr(report) + report.render()
    for raw in ("hunter2", "tmpl-raw", "u:pw"):
        assert raw not in output


def test_secret_annotation_is_sticky_across_duplicates():
    contract = parse_env_example("A=raw-one # type: secret\nA=2 # type: int\n")
    assert contract.entries[0].sensitive
    assert "raw-one" not in repr(contract)
    assert check_env_contract(contract, {"A": "nope"}).findings[0].value == MASK


@pytest.mark.parametrize("candidate", [None, [("A", "1")], {1: "x"}, {"A": 5}])
def test_bad_candidate_raises_type_error(candidate):
    with pytest.raises(TypeError):
        check_env_contract("A=1", candidate)


@pytest.mark.parametrize("contract", [None, b"A=1"])
def test_bad_contract_raises_type_error(contract):
    with pytest.raises(TypeError):
        check_env_contract(contract, {})
