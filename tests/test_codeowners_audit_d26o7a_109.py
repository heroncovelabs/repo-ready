import pytest

from repo_ready.codeowners_audit_d26o7a_109 import (
    audit_codeowners,
    is_valid_owner,
    match_pattern,
    normalize_path,
    parse_codeowners,
    resolve_owners,
)


def owners_for(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


# --- C1: parsing -----------------------------------------------------------

def test_parse_skips_blank_and_full_line_comments():
    rules = parse_codeowners("# header\n\n   \n*.py @py\n")
    assert [(r.line, r.pattern, r.owners) for r in rules] == [(4, "*.py", ("@py",))]


def test_inline_comment_is_not_an_owner():
    rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
    assert rules[0].owners == ("@js-owner",)
    assert rules[0].invalid_owners == ()


def test_inline_comment_tokens_are_not_reported_as_invalid_owners():
    audit = audit_codeowners("*.js @js-owner #not an @owner, really\n", ["a.js"])
    assert audit.issues == ()
    assert audit.owned == ("a.js",)


def test_escaped_hash_pattern_is_literal():
    rules = parse_codeowners("\\#notes @docs\n")
    assert rules[0].pattern == "\\#notes"
    assert match_pattern(rules[0].pattern, "#notes")


def test_pattern_without_owners_unowns_its_files():
    assert owners_for("*.md\n", "README.md") == ()
    audit = audit_codeowners("* @all\n*.md\n", ["README.md", "a.py"])
    assert audit.unowned == ("README.md",)
    assert audit.owned == ("a.py",)


# --- C1/C4: precedence -----------------------------------------------------

def test_last_matching_rule_wins():
    content = "* @everyone\n*.py @py\nsrc/*.py @src\n"
    assert owners_for(content, "src/app.py") == ("@src",)
    assert owners_for(content, "tools/x.py") == ("@py",)
    assert owners_for(content, "README") == ("@everyone",)


def test_later_broader_rule_overrides_earlier_specific_rule():
    content = "/src/app.py @specific\n* @broad\n"
    assert owners_for(content, "src/app.py") == ("@broad",)


def test_directory_rule_is_overridden_by_later_file_rule():
    content = "/docs/ @docs\n/docs/private.md @sec\n"
    assert owners_for(content, "docs/private.md") == ("@sec",)
    assert owners_for(content, "docs/public.md") == ("@docs",)


def test_invalid_owner_rule_is_ignored_for_resolution():
    content = "* @team\n*.py @bad-handle!\n"
    assert owners_for(content, "a.py") == ("@team",)


# --- C4: anchored vs unanchored --------------------------------------------

@pytest.mark.parametrize(
    "pattern, path, expected",
    [
        ("*.js", "app.js", True),
        ("*.js", "web/src/app.js", True),
        ("docs", "docs/index.md", True),
        ("docs", "a/docs/index.md", True),
        ("/docs", "docs/index.md", True),
        ("/docs", "a/docs/index.md", False),
        ("docs/api", "docs/api/v1.md", True),
        ("docs/api", "x/docs/api/v1.md", False),
        ("/src/*.py", "src/a.py", True),
        ("/src/*.py", "src/deep/a.py", False),
        ("src/*.py", "x/src/a.py", False),
        ("apps/", "apps/web/index.ts", True),
        ("apps/", "x/apps/web/index.ts", True),
        ("/apps/", "x/apps/web/index.ts", False),
        ("docs/*", "docs/guide.md", True),
        ("docs/*", "docs/build/troubleshooting.md", False),
        ("**/logs", "a/b/logs/out.txt", True),
        ("a/**/b", "a/b", True),
        ("a/**/b", "a/x/y/b", True),
        ("a/**", "a/x/y.txt", True),
        ("file?.txt", "file1.txt", True),
        ("file?.txt", "file12.txt", False),
        ("*", "any/where/file.bin", True),
    ],
)
def test_anchored_and_unanchored_patterns(pattern, path, expected):
    assert match_pattern(pattern, path) is expected


def test_directory_pattern_does_not_match_a_file_with_its_name():
    assert not match_pattern("docs/", "docs")
    assert match_pattern("docs", "docs")


# --- C2/C4: dead (shadowed / unmatched) rules ------------------------------

def test_shadowed_rule_is_reported_as_dead():
    audit = audit_codeowners("*.py @early\n* @late\n", ["a.py", "b.py"])
    shadowed = [i for i in audit.issues if i.kind == "shadowed"]
    assert [i.line for i in shadowed] == [1]
    assert [r.line for r in audit.dead_rules] == [1]
    assert "overridden by line(s) 2" in shadowed[0].message


def test_partly_shadowed_rule_is_not_dead():
    audit = audit_codeowners("*.py @early\n/a.py @late\n", ["a.py", "b.py"])
    assert audit.issues == ()
    assert audit.owner_counts == {"@early": 1, "@late": 1}


def test_rule_matching_no_tracked_file_is_unmatched_dead_rule():
    audit = audit_codeowners("*.rs @rust\n* @all\n", ["a.py"])
    assert [(i.line, i.kind) for i in audit.issues] == [(1, "unmatched")]
    assert [r.line for r in audit.dead_rules] == [1]


def test_rule_with_invalid_owner_is_reported_not_dead():
    audit = audit_codeowners("*.py @bad!\n", ["a.py"])
    assert [(i.line, i.kind) for i in audit.issues] == [(1, "invalid-owner")]
    assert audit.dead_rules == ()


# --- C2/C4: unowned files --------------------------------------------------

def test_unowned_files_are_detected():
    audit = audit_codeowners("/src/ @src\n", ["src/a.py", "README.md", "docs/x.md"])
    assert audit.owned == ("src/a.py",)
    assert audit.unowned == ("README.md", "docs/x.md")
    assert not audit.ok


def test_no_rules_leaves_everything_unowned():
    audit = audit_codeowners("# nothing here\n", ["a"])
    assert audit.unowned == ("a",)
    assert audit.coverage_percent == 0.0


# --- C2: invalid owner handles ---------------------------------------------

@pytest.mark.parametrize(
    "token, valid",
    [
        ("@octocat", True),
        ("@my-org/team_one", True),
        ("dev@example.com", True),
        ("octocat", False),
        ("@-bad", False),
        ("@bad-", False),
        ("@org/", False),
        ("@" + "b" * 39, True),
        ("@" + "b" * 40, False),
        ("@", False),
    ],
)
def test_owner_handle_validation(token, valid):
    assert is_valid_owner(token) is valid


def test_invalid_owner_is_reported_with_line():
    audit = audit_codeowners("* @ok\n*.md @docs notahandle\n", ["a.md"])
    assert [(i.line, i.kind) for i in audit.issues] == [(2, "invalid-owner")]
    assert "notahandle" in audit.issues[0].message


# --- C3: deterministic counts and coverage ---------------------------------

def test_owner_counts_are_per_owner_and_sorted():
    content = "* @zed @amy\n*.md @amy\n"
    audit = audit_codeowners(content, ["b.py", "a.md", "c.txt", "d/e.py"])
    assert audit.owner_counts == {"@amy": 4, "@zed": 3}
    assert list(audit.owner_counts) == ["@amy", "@zed"]


def test_coverage_percentage_is_exact_and_rounded():
    audit = audit_codeowners("/src/ @src\n", ["src/a", "src/b", "x", "y", "z", "w"])
    assert audit.total == 6
    assert len(audit.owned) == 2
    assert audit.coverage_percent == 33.33


def test_coverage_is_100_for_empty_file_list():
    audit = audit_codeowners("* @all\n", [])
    assert audit.coverage_percent == 100.0
    assert audit.unowned == ()


def test_duplicate_and_unnormalized_files_are_counted_once():
    audit = audit_codeowners("* @all\n", ["./a.py", "a.py", "dir\\b.py"])
    assert audit.owned == ("a.py", "dir/b.py")
    assert audit.owner_counts == {"@all": 2}


def test_audit_is_deterministic_regardless_of_input_order():
    content = "* @a\n*.py @b\n"
    files = ["z.py", "a.txt", "m.py"]
    assert audit_codeowners(content, files) == audit_codeowners(content, reversed(files))


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x", "a/../../x", ""])
def test_normalize_path_rejects_unsafe_paths(bad):
    with pytest.raises(ValueError):
        normalize_path(bad)
