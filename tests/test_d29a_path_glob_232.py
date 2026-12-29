from __future__ import annotations

import pytest

from repo_ready.d29a_path_glob_232 import (
    GlobRule,
    PathGlobError,
    glob_match,
    is_included,
    match_paths,
    parse_rule,
)


# --- glob_match: happy paths -------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("a.py", "a.py"),
        ("*.py", "a.py"),
        ("src/*.py", "src/app.py"),
        ("?.txt", "a.txt"),
        ("[ab].txt", "b.txt"),
        ("[!ab].txt", "c.txt"),
        ("src/**/x.py", "src/x.py"),
        ("src/**/x.py", "src/a/b/x.py"),
        ("**/x.py", "x.py"),
        ("**/x.py", "a/b/x.py"),
        ("src/**", "src/a/b"),
        ("**", "any/thing/here"),
        ("a/**/b/**/c", "a/b/c"),
        ("a/**/b/**/c", "a/1/2/b/3/c"),
    ],
)
def test_glob_match_true(pattern: str, path: str) -> None:
    assert glob_match(pattern, path) is True


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "a/b.py"),  # '*' does not cross '/'
        ("src/*.py", "src/a/app.py"),
        ("?.txt", "ab.txt"),
        ("[ab].txt", "c.txt"),
        ("src/**/x.py", "other/x.py"),
        ("src/**/x.py", "src/x.pyc"),
        ("a.py", "a.pyc"),
        ("a/b", "a"),
        ("a", "a/b"),
        ("A.py", "a.py"),  # case-sensitive
    ],
)
def test_glob_match_false(pattern: str, path: str) -> None:
    assert glob_match(pattern, path) is False


def test_double_star_matches_zero_segments() -> None:
    assert glob_match("src/**/x.py", "src/x.py")


def test_partial_segment_double_star_acts_like_star() -> None:
    assert glob_match("a**.py", "abc.py")
    assert not glob_match("a**.py", "b/c.py")


# --- validation errors -------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    ["", "/abs", "a//b", "a/./b", "a/../b", "../x", "x/..", "a\x00b", "."],
)
def test_invalid_pattern_rejected(bad: str) -> None:
    with pytest.raises(PathGlobError):
        glob_match(bad, "a")


@pytest.mark.parametrize("bad", ["", "/abs", "../escape", "a/../b", "a\x00"])
def test_invalid_path_rejected(bad: str) -> None:
    with pytest.raises(PathGlobError):
        glob_match("*", bad)


def test_non_str_pattern_or_path_raises_type_error() -> None:
    with pytest.raises(TypeError):
        glob_match(None, "a")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        glob_match("a", 3)  # type: ignore[arg-type]


def test_path_glob_error_is_value_error() -> None:
    assert issubclass(PathGlobError, ValueError)


# --- parse_rule / GlobRule ---------------------------------------------------


def test_parse_rule_positive() -> None:
    assert parse_rule("src/**") == GlobRule(pattern="src/**", negated=False)


def test_parse_rule_negated() -> None:
    assert parse_rule("!src/gen/**") == GlobRule(pattern="src/gen/**", negated=True)


def test_parse_rule_bare_bang_is_empty_pattern() -> None:
    with pytest.raises(PathGlobError):
        parse_rule("!")


def test_parse_rule_non_str() -> None:
    with pytest.raises(TypeError):
        parse_rule(None)  # type: ignore[arg-type]


def test_parse_rule_rejects_traversal() -> None:
    with pytest.raises(PathGlobError):
        parse_rule("!../secret")


def test_glob_rule_is_frozen_and_validated() -> None:
    rule = GlobRule("a/*")
    with pytest.raises(AttributeError):
        rule.pattern = "b"  # type: ignore[misc]
    with pytest.raises(TypeError):
        GlobRule(pattern=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GlobRule(pattern="a", negated="yes")  # type: ignore[arg-type]
    with pytest.raises(PathGlobError):
        GlobRule(pattern="/abs")


# --- is_included / negation -------------------------------------------------


def test_no_rules_keeps_nothing() -> None:
    assert is_included("a.py", []) is False


def test_unmatched_path_is_dropped() -> None:
    assert is_included("a.txt", ["*.py"]) is False


def test_negation_last_match_wins() -> None:
    rules = ["src/**", "!src/gen/**"]
    assert is_included("src/app.py", rules) is True
    assert is_included("src/gen/x.py", rules) is False


def test_reinclusion_after_negation() -> None:
    rules = ["src/**", "!src/gen/**", "src/gen/keep.py"]
    assert is_included("src/gen/keep.py", rules) is True
    assert is_included("src/gen/other.py", rules) is False


def test_only_negation_keeps_nothing() -> None:
    assert is_included("a.py", ["!*.py"]) is False


def test_is_included_accepts_glob_rule_objects() -> None:
    assert is_included("a.py", [GlobRule("*.py")]) is True


def test_is_included_rejects_bad_rule_type() -> None:
    with pytest.raises(TypeError):
        is_included("a.py", [42])  # type: ignore[list-item]


def test_is_included_validates_path() -> None:
    with pytest.raises(PathGlobError):
        is_included("../a.py", ["*.py"])


# --- match_paths -------------------------------------------------------------


def test_match_paths_sorted_and_deduplicated() -> None:
    paths = ["src/b.py", "src/a.py", "src/b.py", "README.md"]
    assert match_paths(paths, ["src/*.py"]) == ["src/a.py", "src/b.py"]


def test_match_paths_is_deterministic_regardless_of_input_order() -> None:
    first = match_paths(["z.py", "a.py", "m/q.py"], ["**/*.py"])
    second = match_paths(["m/q.py", "a.py", "z.py"], ["**/*.py"])
    assert first == second == ["a.py", "m/q.py", "z.py"]


def test_match_paths_with_negation() -> None:
    paths = ["src/app.py", "src/gen/x.py", "docs/a.md"]
    assert match_paths(paths, ["src/**", "!src/gen/**"]) == ["src/app.py"]


def test_match_paths_empty_inputs() -> None:
    assert match_paths([], ["*"]) == []
    assert match_paths(["a.py"], []) == []


def test_match_paths_accepts_tuple_and_generator() -> None:
    assert match_paths(("a.py",), ("*.py",)) == ["a.py"]
    assert match_paths((p for p in ["a.py", "b.md"]), ["*.py"]) == ["a.py"]


def test_match_paths_rejects_single_string() -> None:
    with pytest.raises(TypeError):
        match_paths("a.py", ["*.py"])  # type: ignore[arg-type]


def test_match_paths_malformed_entry_raises_not_skipped() -> None:
    with pytest.raises(PathGlobError):
        match_paths(["a.py", "../b.py"], ["*.py"])


def test_match_paths_non_str_entry_raises_type_error() -> None:
    with pytest.raises(TypeError):
        match_paths(["a.py", None], ["*.py"])  # type: ignore[list-item]


def test_match_paths_bad_rule_raises() -> None:
    with pytest.raises(TypeError):
        match_paths(["a.py"], [1])  # type: ignore[list-item]
    with pytest.raises(PathGlobError):
        match_paths(["a.py"], ["/abs"])
