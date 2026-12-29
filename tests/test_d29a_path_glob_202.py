"""Deterministic unit tests for repo_ready.d29a_path_glob_202."""

from __future__ import annotations

import pytest

from repo_ready.d29a_path_glob_202 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_rule,
    select_paths,
    validate_path,
    validate_pattern,
)


# --- validate_pattern / validate_path -------------------------------------


@pytest.mark.parametrize("pattern", ["a", "src/*.py", "**", "a/**/b", "[ab]?/x"])
def test_validate_pattern_accepts_well_formed(pattern: str) -> None:
    assert validate_pattern(pattern) == pattern


@pytest.mark.parametrize(
    "bad",
    ["", "/abs", "a//b", "a/", "a/./b", "a/../b", "../x", "a**b", "x/**y", "a\x00b"],
)
def test_validate_pattern_rejects_malformed(bad: str) -> None:
    with pytest.raises(PathGlobError):
        validate_pattern(bad)


@pytest.mark.parametrize("bad", [None, 3, b"a", ["a"]])
def test_validate_pattern_rejects_non_strings(bad: object) -> None:
    with pytest.raises(PathGlobError, match="must be a string"):
        validate_pattern(bad)


def test_validate_path_accepts_clean_path() -> None:
    assert validate_path("src/pkg/mod.py") == "src/pkg/mod.py"


@pytest.mark.parametrize("bad", ["", "/etc/passwd", "a/../b", "a/./b", "a//b", "a/", "\x00"])
def test_validate_path_rejects_malformed_and_traversal(bad: str) -> None:
    with pytest.raises(PathGlobError):
        validate_path(bad)


def test_validate_path_rejects_non_string() -> None:
    with pytest.raises(PathGlobError):
        validate_path(None)


# --- GlobRule / parse_rule -------------------------------------------------


def test_glob_rule_defaults_to_not_negated() -> None:
    assert GlobRule("a/*") == GlobRule("a/*", negated=False)


def test_glob_rule_validates_pattern() -> None:
    with pytest.raises(PathGlobError):
        GlobRule("../escape")


def test_glob_rule_rejects_non_bool_negated() -> None:
    with pytest.raises(PathGlobError, match="negated"):
        GlobRule("a", negated="yes")  # type: ignore[arg-type]


def test_parse_rule_positive() -> None:
    assert parse_rule("src/*.py") == GlobRule("src/*.py", negated=False)


def test_parse_rule_negated() -> None:
    assert parse_rule("!src/gen/**") == GlobRule("src/gen/**", negated=True)


def test_parse_rule_escaped_bang_is_literal() -> None:
    assert parse_rule("\\!important") == GlobRule("!important", negated=False)


@pytest.mark.parametrize("bad", ["", "!", "!/abs", "!../x", "!a//b"])
def test_parse_rule_rejects_malformed(bad: str) -> None:
    with pytest.raises(PathGlobError):
        parse_rule(bad)


def test_parse_rule_rejects_non_string() -> None:
    with pytest.raises(PathGlobError, match="rule must be a string"):
        parse_rule(None)


# --- match_path -------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("a.py", "a.py"),
        ("*.py", "a.py"),
        ("src/*.py", "src/a.py"),
        ("?.txt", "x.txt"),
        ("[ab].txt", "b.txt"),
        ("[!ab].txt", "c.txt"),
        ("**", "a"),
        ("**", "a/b/c"),
        ("**/*.py", "a.py"),
        ("**/*.py", "src/x/a.py"),
        ("src/**/*.py", "src/a.py"),
        ("src/**/*.py", "src/x/y/a.py"),
        ("src/**", "src/x/y"),
        ("a/**/b", "a/b"),
        ("a/**/b", "a/x/y/b"),
    ],
)
def test_match_path_happy(pattern: str, path: str) -> None:
    assert match_path(pattern, path) is True


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "src/a.py"),  # * does not cross '/'
        ("src/*.py", "src/x/a.py"),
        ("?.txt", "ab.txt"),
        ("[ab].txt", "c.txt"),
        ("[!ab].txt", "a.txt"),
        ("src/*.py", "other/a.py"),
        ("a.py", "a.pyc"),
        ("a/**/b", "a/c"),
        ("src/**/*.py", "src/a.txt"),
        ("a", "a/b"),
        ("a/b", "a"),
    ],
)
def test_match_path_negative(pattern: str, path: str) -> None:
    assert match_path(pattern, path) is False


def test_match_path_validates_inputs() -> None:
    with pytest.raises(PathGlobError):
        match_path("../x", "x")
    with pytest.raises(PathGlobError):
        match_path("x", "../x")
    with pytest.raises(PathGlobError):
        match_path("x", "")


def test_match_path_is_case_sensitive() -> None:
    assert match_path("README.md", "readme.md") is False


def test_match_path_many_recursive_segments_is_fast() -> None:
    pattern = "/".join(["**"] * 12) + "/z"
    assert match_path(pattern, "/".join(["d"] * 40) + "/z") is True


# --- select_paths -----------------------------------------------------------


def test_select_paths_returns_sorted_unique_matches() -> None:
    paths = ["src/b.py", "src/a.py", "src/a.py", "docs/x.md"]
    assert select_paths(paths, ["src/*.py"]) == ("src/a.py", "src/b.py")


def test_select_paths_negation_last_match_wins() -> None:
    paths = ["src/a.py", "src/gen/b.py", "src/gen/keep.py"]
    rules = ["src/**/*.py", "!src/gen/**", "src/gen/keep.py"]
    assert select_paths(paths, rules) == ("src/a.py", "src/gen/keep.py")


def test_select_paths_negation_without_prior_include_keeps_nothing() -> None:
    assert select_paths(["a.py"], ["!*.py"]) == ()


def test_select_paths_escaped_bang_matches_literal_file() -> None:
    assert select_paths(["!important", "other"], ["\\!important"]) == ("!important",)


def test_select_paths_no_rules_returns_empty() -> None:
    assert select_paths(["a", "b"], []) == ()


def test_select_paths_no_candidates_returns_empty() -> None:
    assert select_paths([], ["**"]) == ()


def test_select_paths_order_independent_of_input_order() -> None:
    first = select_paths(["b", "a", "c"], ["*"])
    second = select_paths(["c", "a", "b"], ["*"])
    assert first == second == ("a", "b", "c")


def test_select_paths_accepts_generators() -> None:
    assert select_paths((p for p in ["x.py", "y.txt"]), (r for r in ["*.py"])) == ("x.py",)


def test_select_paths_rejects_single_string_arguments() -> None:
    with pytest.raises(PathGlobError):
        select_paths("a.py", ["*.py"])
    with pytest.raises(PathGlobError):
        select_paths(["a.py"], "*.py")


def test_select_paths_rejects_traversal_candidate() -> None:
    with pytest.raises(PathGlobError):
        select_paths(["ok.py", "../secret.py"], ["**"])


def test_select_paths_rejects_malformed_rule() -> None:
    with pytest.raises(PathGlobError):
        select_paths(["a"], ["**/../x"])
    with pytest.raises(PathGlobError):
        select_paths(["a"], [None])  # type: ignore[list-item]


def test_select_paths_rejects_non_string_candidate() -> None:
    with pytest.raises(PathGlobError):
        select_paths([1], ["*"])  # type: ignore[list-item]


def test_errors_are_value_errors() -> None:
    assert issubclass(PathGlobError, ValueError)
