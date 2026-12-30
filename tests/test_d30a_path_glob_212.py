import pytest

from repo_ready.d30a_path_glob_212 import (
    GlobRule,
    MatchResult,
    PathGlobError,
    match_paths,
    path_matches,
)


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "a.py"),
        ("a?c", "abc"),
        ("src/**/*.py", "src/a.py"),
        ("src/**/*.py", "src/x/y/a.py"),
        ("**", "a/b"),
        ("src/**", "src"),
        ("**/**/a", "a"),
        ("[a-c]x", "bx"),
        ("[!a-c]x", "dx"),
        ("[]a]", "]"),
        ("[a-]", "-"),
        ("[-a]", "-"),
        ("[[:digit:]_]", "7"),
        (r"\*.py", "*.py"),
        (r"\!keep", "!keep"),
        (".*", ".env"),
        (".github/**", ".github/a.yml"),
        ("*a*b", "xaayab"),
    ],
)
def test_matches(pattern, path):
    assert path_matches(path, [pattern])


@pytest.mark.parametrize(
    ("pattern", "path"),
    [
        ("*.py", "src/a.py"),
        ("*.py", "a.PY"),
        ("a?c", "ac"),
        ("src/*", "src/a/b"),
        ("src/**", "srcs/a"),
        ("[!a-c]x", "bx"),
        ("[[:digit:]]", "a"),
        (r"\*.py", "a.py"),
        ("*", ".env"),
        ("?env", ".env"),
        ("[.]env", ".env"),
        ("**/a", ".git/a"),
        ("**", "a/.env"),
        ("*a*a*a*a*a*a*a*a*b", "a" * 200),
    ],
)
def test_does_not_match(pattern, path):
    assert not path_matches(path, [pattern])


def test_last_matching_rule_wins():
    patterns = ["**/*.py", "!tests/**", "tests/keep.py"]
    result = match_paths(["tests/keep.py", "tests/drop.py", "b.py", "a.md"], patterns)
    assert result == MatchResult(("b.py", "tests/keep.py"), ("tests/drop.py",))


def test_negation_alone_selects_and_excludes_nothing():
    assert match_paths(["a"], ["!a"]) == MatchResult()
    assert match_paths(["a"], ["!a", "a"]) == MatchResult(("a",))


def test_sorted_deduplicated_and_order_independent():
    paths = ["b", "a/z", "a-b", "B", "b"]
    expected = ("B", "a-b", "a/z", "b")
    assert match_paths(paths, ["**"]).matched == expected
    assert match_paths(iter(reversed(paths)), ("**",)).matched == expected


def test_empty_inputs():
    assert match_paths([], ["*"]) == MatchResult()
    assert match_paths(["a"], []) == MatchResult()
    assert not path_matches("a", [])


def test_rule_exposes_negation():
    assert GlobRule("!a/*").negated
    assert not GlobRule(r"\!a").negated
    assert GlobRule("!a/*").matches("a/b")


@pytest.mark.parametrize(
    "pattern",
    [
        "", "!", "/a", "a/", "a//b", "./a", "../a", "a/../b", "!../a", "a\x00", "a\n",
        "a**", "**a", "***", "[", "[]", "[!]", "[a", "[^a]", "[z-a]", "[a-c-e]",
        "[[:nope:]]", "[[:digit:]", "[[.a.]]", "[[=a=]]", "[[:digit:]-z]",
        "[a-[:digit:]]", "a[/]b", "a\\", r"\a", r"\.\./a",
    ],
)
def test_invalid_patterns(pattern):
    with pytest.raises(PathGlobError):
        match_paths([], [pattern])


@pytest.mark.parametrize(
    "path", ["", "/etc/passwd", "../a", "a/..", "a/./b", "a//b", "a/", "a\\b", "a\x7f", 1, None]
)
def test_invalid_paths(path):
    with pytest.raises(PathGlobError):
        match_paths([path], [])
    with pytest.raises(PathGlobError):
        path_matches(path, ["**"])


@pytest.mark.parametrize("patterns", ["*", None, {"*"}, [1]])
def test_invalid_pattern_containers(patterns):
    with pytest.raises(PathGlobError):
        match_paths(["a"], patterns)


@pytest.mark.parametrize("paths", ["a", b"a", None, {"a": 1}])
def test_invalid_path_containers(paths):
    with pytest.raises(PathGlobError):
        match_paths(paths, ["*"])
