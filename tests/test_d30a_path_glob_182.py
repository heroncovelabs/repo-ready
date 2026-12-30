import dataclasses

import pytest

from repo_ready.d30a_path_glob_182 import (
    GlobRule,
    PathGlobError,
    match_path,
    match_paths,
    parse_rule,
)


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("a.py", "*.py"),
        ("src/a.py", "src/?.py"),
        ("a.py", "**/*.py"),
        ("x/y/a.py", "**/*.py"),
        ("src", "src/**"),
        ("src/x/y", "src/**"),
        ("a/b", "a/**/b"),
        ("a/x/y/b", "a/**/**/b"),
        (".env", ".*"),
        (".env", "\\.env"),
        (".git/config", "**/.git/*"),
        ("b", "[a-c]"),
        ("d", "[!a-c]"),
        ("]", "[]]"),
        ("-", "[a-]"),
        ("-", "[[:digit:]-]"),
        ("7", "[[:digit:]]"),
        ("*", "\\*"),
        ("!x", "\\!x"),
        ("a\nb", "a?b"),
    ],
)
def test_matches(path: str, pattern: str) -> None:
    assert match_path(path, pattern)


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("src/a.py", "*.py"),
        ("a/b", "a?b"),
        ("srcx/a", "src/**"),
        ("A.py", "a.py"),
        (".env", "*"),
        (".env", "?env"),
        (".env", "[.]env"),
        (".env", "**"),
        ("a/.git/b", "a/**/b"),
        ("b", "[!a-c]"),
        ("x", "[[:digit:]]"),
        ("x", "\\*"),
    ],
)
def test_near_misses(path: str, pattern: str) -> None:
    assert not match_path(path, pattern)


def test_many_stars_do_not_backtrack_exponentially() -> None:
    assert not match_path("a" * 200, "*a" * 30 + "b")


def test_results_are_sorted_and_deduplicated() -> None:
    paths = ["b.py", "a.py", "B.py", "a.py"]
    expected = ("B.py", "a.py", "b.py")
    assert match_paths(paths, ["*.py"]) == expected
    assert match_paths(iter(reversed(paths)), ["*.py"]) == expected


def test_last_matching_rule_wins() -> None:
    paths = ["src/a.py", "src/test_a.py", "src/test_keep.py"]
    rules = ["src/*.py", "!src/test_*", "src/test_keep.py"]
    assert match_paths(paths, rules) == ("src/a.py", "src/test_keep.py")
    assert match_paths(paths, ["src/*", "!src/*"]) == ()
    assert match_paths(paths, ["!src/*", "src/a.py"]) == ("src/a.py",)


@pytest.mark.parametrize(
    ("paths", "rules"),
    [([], ["*"]), (["a"], []), ([], []), (["a"], ["!a"])],
)
def test_empty_inputs(paths: list, rules: list) -> None:
    assert match_paths(paths, rules) == ()


def test_parse_rule_and_frozen_dataclass() -> None:
    rule = parse_rule("!a/*")
    assert rule == GlobRule("a/*", negated=True)
    assert match_paths(["a/b"], [GlobRule("**"), rule]) == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        rule.negated = False  # type: ignore[misc]


BAD_TEXT = ["", "/a", "a/", "a//b", ".", "..", "../a", "a/../b", "./a", "a\0b"]


@pytest.mark.parametrize("path", BAD_TEXT + [None, 1, b"a"])
def test_invalid_paths(path: object) -> None:
    with pytest.raises(PathGlobError):
        match_path(path, "*")  # type: ignore[arg-type]
    with pytest.raises(PathGlobError):
        match_paths([path], [])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "pattern",
    BAD_TEXT
    + [
        "\\.\\.",
        "\\./a",
        "!a",
        "a**",
        "***",
        "a\\",
        "a\\/b",
        "[",
        "[]",
        "[!]",
        "[a/b]",
        "[^a]",
        "[z-a]",
        "[a-c-e]",
        "[[:nope:]]",
        "[[:digit]",
        "[[:digit:]-z]",
        "[a-[:digit:]]",
        "[[.a.]]",
        "[[=a=]]",
    ],
)
def test_invalid_patterns(pattern: str) -> None:
    with pytest.raises(PathGlobError):
        match_path("a", pattern)
    with pytest.raises(PathGlobError):
        GlobRule(pattern)


@pytest.mark.parametrize(
    ("paths", "rules"),
    [
        ("a", ["*"]),
        (None, ["*"]),
        (["a"], "*"),
        (["a"], {"*"}),
        (["a"], None),
        (["a"], [None]),
        (["a"], ["!"]),
        (["a"], ["!!a"]),
        ([], ["["]),
    ],
)
def test_invalid_collections_and_rules(paths: object, rules: object) -> None:
    with pytest.raises(PathGlobError):
        match_paths(paths, rules)  # type: ignore[arg-type]


def test_negated_must_be_bool() -> None:
    with pytest.raises(PathGlobError):
        GlobRule("a", negated=1)  # type: ignore[arg-type]
