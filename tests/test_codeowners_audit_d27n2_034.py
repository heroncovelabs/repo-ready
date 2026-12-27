import unittest

from repo_ready.codeowners_audit_d27n2_034 import (
    audit_repository,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParsingAndComments(unittest.TestCase):
    def test_inline_comment_after_owner_is_not_an_owner(self) -> None:
        rules = parse_codeowners("*.js @js-owner #This is an inline comment.\n")
        self.assertEqual(rules[0].owners, ("@js-owner",))
        self.assertEqual(rules[0].invalid_owners, ())

    def test_inline_comment_words_are_not_reported_as_invalid(self) -> None:
        report = audit_repository("*.js @js-owner #not an owner @@bad\n", ["a.js"])
        self.assertEqual(report.invalid_owners, ())
        self.assertEqual(report.owners["a.js"], ("@js-owner",))

    def test_rule_with_only_inline_comment_has_no_owner(self) -> None:
        report = audit_repository("* @default\n*.js #no owner here\n", ["a.js"])
        self.assertEqual(report.owners["a.js"], ())
        self.assertEqual(report.unowned, ("a.js",))
        self.assertEqual(report.invalid_owners, ())

    def test_full_line_comment_is_ignored(self) -> None:
        self.assertEqual(len(parse_codeowners("# only a comment\n")), 0)

    def test_escaped_hash_is_a_pattern_not_a_comment(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        self.assertEqual(owners_of("/web/ @web\n* @default\n", "web/app.js"), ("@default",))

    def test_empty_owner_rule_clears_earlier_owner(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))


class TestPatterns(unittest.TestCase):
    def test_anchored_pattern_matches_only_at_root(self) -> None:
        content = "/docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "sub/docs/a.md"), ())

    def test_unanchored_directory_matches_at_any_depth(self) -> None:
        content = "docs/ @docs\n"
        self.assertEqual(owners_of(content, "docs/a.md"), ("@docs",))
        self.assertEqual(owners_of(content, "sub/docs/a.md"), ("@docs",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "src/*.py @py\n"
        self.assertEqual(owners_of(content, "src/a.py"), ("@py",))
        self.assertEqual(owners_of(content, "pkg/src/a.py"), ())

    def test_glob_star_does_not_cross_directories(self) -> None:
        content = "*.js @js\n"
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "app.jsx"), ())

    def test_double_star_spans_directories(self) -> None:
        content = "docs/**/*.md @docs\n"
        self.assertEqual(owners_of(content, "docs/a/b/c.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/c.md"), ("@docs",))


class TestDeadRulesAndUnowned(unittest.TestCase):
    def test_fully_overridden_rule_is_reported_shadowed(self) -> None:
        report = audit_repository("*.py @a\n*.py @b\n", ["x.py"])
        self.assertEqual([i.line for i in report.shadowed_rules], [1])
        self.assertEqual(report.owners["x.py"], ("@b",))

    def test_rule_winning_some_file_is_not_shadowed(self) -> None:
        report = audit_repository("* @a\n*.py @b\n", ["x.py", "y.md"])
        self.assertEqual(report.shadowed_rules, ())

    def test_invalid_owner_rule_is_reported_and_grants_nothing(self) -> None:
        report = audit_repository("* @default\n*.md @docs not-an-owner\n", ["README.md"])
        self.assertEqual(report.owners["README.md"], ("@default",))
        self.assertEqual([i.line for i in report.invalid_owners], [2])

    def test_unowned_files_are_detected(self) -> None:
        report = audit_repository("/src/ @src\n", ["src/a.py", "README.md"])
        self.assertEqual(report.owned, ("src/a.py",))
        self.assertEqual(report.unowned, ("README.md",))
        self.assertFalse(report.ok)


class TestCountsAndCoverage(unittest.TestCase):
    def test_per_owner_counts_are_sorted_and_exact(self) -> None:
        content = "* @zed\n*.py @alpha @beta\n*.md @alpha\n"
        files = ["a.py", "b.py", "c.md", "d.txt", "e.md"]
        report = audit_repository(content, files)
        self.assertEqual(
            list(report.owner_counts.items()),
            [("@alpha", 4), ("@beta", 2), ("@zed", 1)],
        )

    def test_coverage_percent_is_owned_share(self) -> None:
        report = audit_repository("/src/ @src\n", ["src/a", "src/b", "c", "d"])
        self.assertEqual(report.coverage_percent, 50.0)

    def test_coverage_percent_rounds_to_two_decimals(self) -> None:
        report = audit_repository("/a @x\n", ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_full_coverage_and_no_files(self) -> None:
        self.assertEqual(audit_repository("* @x\n", ["a", "b"]).coverage_percent, 100.0)
        empty = audit_repository("* @x\n", [])
        self.assertEqual(empty.coverage_percent, 100.0)
        self.assertEqual(empty.owner_counts, {})

    def test_input_order_and_duplicates_do_not_change_result(self) -> None:
        content = "* @x\n/a @y\n"
        first = audit_repository(content, ["a", "b", "a"])
        second = audit_repository(content, ["b", "a"])
        self.assertEqual(first, second)
        self.assertEqual(first.owner_counts, {"@x": 1, "@y": 1})

    def test_paths_escaping_repository_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_repository("* @x\n", ["../outside"])
