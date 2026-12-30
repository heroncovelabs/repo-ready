"""Unit tests for repo_ready.d30b_path_glob_212."""

from __future__ import annotations

import pytest

from repo_ready.d30b_path_glob_212 import (
    GlobError,
    GlobRule,
    glob_match,
    match_paths,
    parse_rule,
)


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("a.py", "a.py"),
        ("*.py", "mod.py"),
        ("src/*.py", "src/x.py"),
        ("?.txt", "a.txt"),
        ("[ab].md", "b.md"),
        ("**/*.py", "a.py"),
        ("**/*.py", "a/b/c.py"),
        ("src/**", "src/a/b"),
        ("src/**/x", "src/x"),
        ("src/**/x", "src/a/b/x"),
        ("**", "anything/at/all"),
    ],
)
def test_glob_match_true(pattern: str, path: str) -> None:
    assert glob_match(pattern, path) is True


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "a/b.py"),  # '*' does not cross '/'
        ("?.txt", "ab.txt"),
        ("src/*.py", "src/a/b.py"),
        ("src/**/x", "src/xy"),
        ("a.py", "b.py"),
        ("src", "src/a"),
        ("src/a", "src"),
        ("[ab].md", "c.md"),
    ],
)
def test_glob_match_false(pattern: str, path: str) -> None:
    assert glob_match(pattern, path) is False


def test_recursive_zero_segments_and_literal_star_segment() -> None:
    assert glob_match("**/x", "x") is True
    assert glob_match("a/**/**/b", "a/b") is True
    assert glob_match("a/**", "a") is True


@pytest.mark.parametrize(
    "bad",
    ["", "/abs", "../up", "a/../b", "a//b", "a/", "./a", "a/./b", "a\x00b"],
)
def test_invalid_pattern_and_path_raise(bad: str) -> None:
    with pytest.raises(GlobError):
        glob_match(bad, "a.py")
    with pytest.raises(GlobError):
        glob_match("*.py", bad)


@pytest.mark.parametrize("value", [None, 1, b"a.py", ["a"]])
def test_non_str_raises(value: object) -> None:
    with pytest.raises(GlobError):
        glob_match(value, "a.py")  # type: ignore[arg-type]
    with pytest.raises(GlobError):
        glob_match("*.py", value)  # type: ignore[arg-type]


def test_glob_error_is_value_error() -> None:
    assert issubclass(GlobError, ValueError)


def test_parse_rule_positive_and_negated() -> None:
    assert parse_rule("src/**") == GlobRule(pattern="src/**", negated=False)
    assert parse_rule("!src/**") == GlobRule(pattern="src/**", negated=True)
    assert parse_rule("!!x") == GlobRule(pattern="!x", negated=True)


@pytest.mark.parametrize("bad", ["", "!", "!/abs", "!../x", None, 3])
def test_parse_rule_rejects_malformed(bad: object) -> None:
    with pytest.raises(GlobError):
        parse_rule(bad)  # type: ignore[arg-type]


def test_glob_rule_direct_construction_validates() -> None:
    with pytest.raises(GlobError):
        GlobRule(pattern="a/../b")
    with pytest.raises(GlobError):
        GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]


def test_glob_rule_matches_delegates() -> None:
    assert GlobRule("src/**/*.py").matches("src/a/b.py") is True
    assert GlobRule("src/**/*.py", negated=True).matches("docs/a.py") is False


def test_match_paths_basic_sorted_unique() -> None:
    paths = ["src/b.py", "docs/a.md", "src/a.py", "src/a.py"]
    assert match_paths(["src/**/*.py"], paths) == ("src/a.py", "src/b.py")


def test_match_paths_negation_last_rule_wins() -> None:
    paths = ["src/a.py", "src/gen/b.py", "src/gen/keep.py", "README.md"]
    rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
    assert match_paths(rules, paths) == ("src/a.py", "src/gen/keep.py")


def test_match_paths_negation_only_selects_nothing() -> None:
    assert match_paths(["!*.py"], ["a.py", "b.md"]) == ()


def test_match_paths_accepts_glob_rule_objects() -> None:
    rules = [GlobRule("**/*.md"), GlobRule("docs/x.md", negated=True)]
    assert match_paths(rules, ["a.md", "docs/x.md", "docs/y.md"]) == (
        "a.md",
        "docs/y.md",
    )


def test_match_paths_mixed_rule_types() -> None:
    rules = ["*.py", GlobRule("b.py", negated=True)]
    assert match_paths(rules, ["a.py", "b.py"]) == ("a.py",)


def test_match_paths_deterministic_order_independent_of_input() -> None:
    first = match_paths(["**"], ["z", "a/b", "a", "m/n/o"])
    second = match_paths(["**"], ["m/n/o", "a", "a/b", "z"])
    assert first == second == ("a", "a/b", "m/n/o", "z")


def test_match_paths_empty_inputs() -> None:
    assert match_paths([], ["a.py"]) == ()
    assert match_paths(["*"], []) == ()
    assert match_paths([], []) == ()


def test_match_paths_accepts_generators() -> None:
    rules = (r for r in ["*.py"])
    paths = (p for p in ["b.py", "a.py"])
    assert match_paths(rules, paths) == ("a.py", "b.py")


def test_match_paths_rejects_bare_strings_as_iterables() -> None:
    with pytest.raises(GlobError):
        match_paths("*.py", ["a.py"])  # type: ignore[arg-type]
    with pytest.raises(GlobError):
        match_paths(["*.py"], "a.py")  # type: ignore[arg-type]


def test_match_paths_validates_every_path() -> None:
    with pytest.raises(GlobError):
        match_paths(["*"], ["a.py", "../escape"])


def test_match_paths_validates_rules() -> None:
    with pytest.raises(GlobError):
        match_paths(["/abs/*"], ["a.py"])
    with pytest.raises(GlobError):
        match_paths([None], ["a.py"])  # type: ignore[list-item]
