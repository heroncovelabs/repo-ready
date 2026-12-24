import pytest

from repo_ready.env_contract_checker_m23_b00 import (
    MASK,
    check_env,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
# type: url
API_URL="https://example.com/a b"
DB_PASSWORD=
NOTE='hello # not a comment'
OPT=  # optional
SESSION_KEY=x # type: secret
"""


def test_parse():
    s = parse_env_example(EXAMPLE)
    assert list(s) == ["PORT", "DEBUG", "API_URL", "DB_PASSWORD", "NOTE", "OPT", "SESSION_KEY"]
    assert s["PORT"].type == "int" and s["PORT"].default == "8080"
    assert s["DEBUG"].type == "bool"
    assert s["API_URL"].type == "url" and s["API_URL"].default == "https://example.com/a b"
    assert s["DB_PASSWORD"].secret
    assert s["NOTE"].default == "hello # not a comment"
    assert not s["OPT"].required
    assert s["SESSION_KEY"].secret and s["SESSION_KEY"].type == "secret"


def test_parse_errors():
    with pytest.raises(ValueError):
        parse_env_example("garbage line")
    with pytest.raises(ValueError):
        parse_env_example("A=1 # type: float")


def valid_env():
    return {
        "PORT": "1",
        "DEBUG": "true",
        "API_URL": "https://x.io",
        "DB_PASSWORD": "pw",
        "NOTE": "n",
        "SESSION_KEY": "k",
    }


def test_valid():
    specs = parse_env_example(EXAMPLE)
    assert check_env(specs, valid_env()) == []
    assert format_report([]) == "env contract: OK"


def test_missing_and_extra():
    specs = parse_env_example(EXAMPLE)
    env = valid_env()
    del env["PORT"]
    env["ZED"] = "1"
    env["ALPHA"] = "1"
    issues = check_env(specs, env)
    assert [(i.kind, i.name) for i in issues] == [
        ("missing", "PORT"),
        ("extra", "ALPHA"),
        ("extra", "ZED"),
    ]


def test_type_errors():
    specs = parse_env_example(EXAMPLE)
    env = valid_env() | {"PORT": "abc", "DEBUG": "maybe", "API_URL": "nope"}
    issues = check_env(specs, env)
    assert [i.name for i in issues] == ["API_URL", "DEBUG", "PORT"]
    assert all(i.kind == "type" for i in issues)
    assert "'abc'" in issues[2].message


def test_secret_masking():
    specs = parse_env_example("DB_PASSWORD=\nTOK=x # type: secret\nN=1 # type: int\n")
    env = {"DB_PASSWORD": "   ", "TOK": " ", "N": "1", "MY_API_KEY": "rawvalue123"}
    issues = check_env(specs, env)
    report = format_report(issues)
    assert "rawvalue123" not in report
    assert len(issues) == 3  # two secrets empty + one extra
    env2 = {"DB_PASSWORD": "ok", "TOK": "ok", "N": "1"}
    assert check_env(specs, env2) == []


def test_masked_type_error():
    specs = parse_env_example("AUTH_TOKEN=1 # type: int\n")
    issues = check_env(specs, {"AUTH_TOKEN": "supersecret"})
    assert MASK in issues[0].message
    assert "supersecret" not in format_report(issues)


def test_sensitive_name_and_determinism():
    assert is_sensitive_name("aws_secret_access_key")
    assert not is_sensitive_name("PORT")
    specs = parse_env_example(EXAMPLE)
    env = {"B": "1", "A": "2"}
    assert format_report(check_env(specs, env)) == format_report(check_env(specs, env))
