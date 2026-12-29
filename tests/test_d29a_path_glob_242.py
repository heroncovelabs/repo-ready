"""Deterministic unit tests for repo_ready.d29a_path_glob_242."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_path_glob_242 import (
    GlobRule,
    PathGlobError,
    match_path,
    parse_pattern,
    parse_rules,
    select_paths,
)


# --- match_path: happy paths -------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("a.py", "a.py"),
        ("*.py", "a.py"),
        ("src/*.py", "src/mod.py"),
        ("file?.txt", "file1.txt"),
        ("[ab].md", "a.md"),
        ("src/**/*.py", "src/x.py"),
        ("src/**/*.py", "src/a/b/c.py"),
        ("**/conftest.py", "conftest.py"),
        ("**/conftest.py", "tests/unit/conftest.py"),
        ("**", "any/thing/here"),
        ("a/**/b", "a/b"),
        ("a/**/b", "a/x/y/b"),
    ],
)
def test_match_path_matches(pattern: str, path: str) -> None:
    assert match_path(pattern, path) is True


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "a/b.py"),
        ("src/*.py", "src/a/b.py"),
        ("file?.txt", "file10.txt"),
        ("[ab].md", "c.md"),
        ("src/**/*.py", "lib/x.py"),
        ("src/**/*.py", "src/x.txt"),
        ("a/b", "a"),
        ("a", "a/b"),
        ("a/**/b", "a/bc"),
    ],
)
def test_match_path_rejects(pattern: str, path: str) -> None:
    assert match_path(pattern, path) is False


def test_star_does_not_cross_separator() -> None:
    assert match_path("*", "x/y") is False
    assert match_path("x/*", "x/y") is True


def test_double_star_zero_segments_at_start_and_end() -> None:
    assert match_path("**/a", "a") is True
    assert match_path("a/**", "a") is True


# --- match_path: invalid input -----------------------------------------------


@pytest.mark.parametrize("bad", [None, 1, b"a.py", ["a"]])
def test_match_path_rejects_non_str_pattern(bad: object) -> None:
    with pytest.raises(PathGlobError):
        match_path(bad, "a.py")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 1, b"a.py"])
def test_match_path_rejects_non_str_path(bad: object) -> None:
    with pytest.raises(PathGlobError):
        match_path("a.py", bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    ["", "/abs", "a//b", "a/", "../x", "a/../b", "./a", "a/./b", "a\x00b", ".."],
)
def test_match_path_rejects_malformed_pattern(text: str) -> None:
    with pytest.raises(PathGlobError):
        match_path(text, "a")


@pytest.mark.parametrize(
    "text",
    ["", "/abs", "a//b", "a/", "../x", "a/../b", "./a", "a\x00b", ".."],
)
def test_match_path_rejects_malformed_path(text: str) -> None:
    with pytest.raises(PathGlobError):
        match_path("*", text)


# --- parse_pattern / GlobRule ------------------------------------------------


def test_parse_pattern_plain() -> None:
    assert parse_pattern("src/*.py") == GlobRule(pattern="src/*.py", negated=False)


def test_parse_pattern_negated() -> None:
    rule = parse_pattern("!build/**")
    assert rule == GlobRule(pattern="build/**", negated=True)


def test_parse_pattern_bang_only_is_rejected() -> None:
    with pytest.raises(PathGlobError):
        parse_pattern("!")


def test_parse_pattern_only_leading_bang_is_negation() -> None:
    # The body "!x" is a valid segment, so only leading "!" is special.
    assert parse_pattern("!!x") == GlobRule(pattern="!x", negated=True)


@pytest.mark.parametrize("bad", [None, 3, b"x"])
def test_parse_pattern_rejects_non_str(bad: object) -> None:
    with pytest.raises(PathGlobError):
        parse_pattern(bad)  # type: ignore[arg-type]


def test_glob_rule_is_frozen() -> None:
    rule = GlobRule(pattern="a")
    with pytest.raises(dataclasses.FrozenInstanceError):
        rule.pattern = "b"  # type: ignore[misc]


def test_glob_rule_default_not_negated() -> None:
    assert GlobRule(pattern="a").negated is False


def test_glob_rule_validates_pattern() -> None:
    with pytest.raises(PathGlobError):
        GlobRule(pattern="../x")
    with pytest.raises(PathGlobError):
        GlobRule(pattern="")
    with pytest.raises(PathGlobError):
        GlobRule(pattern=5)  # type: ignore[arg-type]


def test_glob_rule_validates_negated_type() -> None:
    with pytest.raises(PathGlobError):
        GlobRule(pattern="a", negated=1)  # type: ignore[arg-type]


# --- parse_rules -------------------------------------------------------------


def test_parse_rules_preserves_order() -> None:
    rules = parse_rules(["src/**", "!src/gen/**", "src/gen/keep.py"])
    assert [r.negated for r in rules] == [False, True, False]
    assert [r.pattern for r in rules] == ["src/**", "src/gen/**", "src/gen/keep.py"]


def test_parse_rules_empty_iterable() -> None:
    assert parse_rules([]) == ()


def test_parse_rules_rejects_single_string() -> None:
    with pytest.raises(PathGlobError):
        parse_rules("src/**")  # type: ignore[arg-type]


def test_parse_rules_rejects_malformed_item() -> None:
    with pytest.raises(PathGlobError):
        parse_rules(["ok", "!"])


# --- select_paths: happy paths and ordering ----------------------------------


def test_select_paths_basic_sorted_unique() -> None:
    paths = ["b.py", "a.py", "a.py", "c.txt"]
    assert select_paths(paths, ["*.py"]) == ("a.py", "b.py")


def test_select_paths_output_independent_of_input_order() -> None:
    rules = ["**/*.py"]
    first = select_paths(["z/q.py", "a.py", "m/n.py"], rules)
    second = select_paths(["m/n.py", "z/q.py", "a.py"], rules)
    assert first == second == ("a.py", "m/n.py", "z/q.py")


def test_select_paths_negation_last_match_wins() -> None:
    paths = ["src/a.py", "src/gen/x.py", "src/gen/keep.py", "docs/readme.md"]
    rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
    assert select_paths(paths, rules) == ("src/a.py", "src/gen/keep.py")


def test_select_paths_negation_without_prior_positive_selects_nothing() -> None:
    assert select_paths(["a.py"], ["!*.py"]) == ()


def test_select_paths_positive_after_negation_reselects() -> None:
    assert select_paths(["a.py"], ["*.py", "!a.py", "a.py"]) == ("a.py",)


def test_select_paths_no_rules_selects_nothing() -> None:
    assert select_paths(["a.py", "b.py"], []) == ()


def test_select_paths_no_paths_returns_empty_tuple() -> None:
    assert select_paths([], ["**"]) == ()


def test_select_paths_accepts_glob_rule_instances() -> None:
    rules = [GlobRule(pattern="**"), GlobRule(pattern="x/**", negated=True)]
    assert select_paths(["a", "x/y"], rules) == ("a",)


def test_select_paths_returns_tuple_of_str() -> None:
    result = select_paths(["a.py"], ["*.py"])
    assert isinstance(result, tuple)
    assert all(isinstance(item, str) for item in result)


def test_select_paths_double_star_only_matches_everything() -> None:
    paths = ["a", "b/c", "d/e/f"]
    assert select_paths(paths, ["**"]) == ("a", "b/c", "d/e/f")


# --- select_paths: invalid input ---------------------------------------------


def test_select_paths_rejects_single_string_paths() -> None:
    with pytest.raises(PathGlobError):
        select_paths("a.py", ["*.py"])  # type: ignore[arg-type]


def test_select_paths_rejects_non_str_path() -> None:
    with pytest.raises(PathGlobError):
        select_paths(["a.py", 3], ["*.py"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "bad_path",
    ["../escape.py", "src/../../x", "/etc/passwd", "a//b", "", "./a", "a\x00"],
)
def test_select_paths_rejects_malformed_paths(bad_path: str) -> None:
    with pytest.raises(PathGlobError):
        select_paths([bad_path], ["**"])


def test_select_paths_rejects_malformed_rule_string() -> None:
    with pytest.raises(PathGlobError):
        select_paths(["a"], ["../x"])


def test_select_paths_rejects_non_str_rule() -> None:
    with pytest.raises(PathGlobError):
        select_paths(["a"], [None])  # type: ignore[list-item]


def test_path_glob_error_is_value_error() -> None:
    assert issubclass(PathGlobError, ValueError)
