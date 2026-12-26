import unittest

from repo_ready.codeowners_audit_d26o7c_184 import (
    DeadRule,
    InvalidOwner,
    audit_coverage,
    effective_rule,
    is_valid_owner,
    parse_codeowners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    rule = effective_rule(parse_codeowners(text), path)
    return rule.owners if rule else ()


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        rules = parse_codeowners(
            "# global owners\n\n*  @core  # fallback\n/docs/ @docs\n"
        )
        self.assertEqual([(r.line, r.pattern, r.owners) for r in rules], [
            (3, "*", ("@core",)),
            (4, "/docs/", ("@docs",)),
        ])

    def test_escaped_hash_is_part_of_pattern(self) -> None:
        (rule,) = parse_codeowners("\\#notes.md @scribe\n")
        self.assertEqual(rule.pattern, "#notes.md")
        self.assertTrue(rule.matches("#notes.md"))


class TestPrecedence(unittest.TestCase):
    def test_last_matching_rule_wins(self) -> None:
        text = "*.py @python\n/src/ @src\n"
        self.assertEqual(owners_of(text, "src/app.py"), ("@src",))
        self.assertEqual(owners_of(text, "tools/run.py"), ("@python",))

    def test_order_reversed_changes_owner(self) -> None:
        text = "/src/ @src\n*.py @python\n"
        self.assertEqual(owners_of(text, "src/app.py"), ("@python",))

    def test_later_rule_without_owners_unassigns(self) -> None:
        text = "* @core\n/vendor/\n"
        self.assertEqual(owners_of(text, "vendor/lib.c"), ())
        self.assertEqual(owners_of(text, "main.c"), ("@core",))

    def test_rule_with_invalid_owner_is_skipped(self) -> None:
        text = "* @core\n/src/ not-a-handle\n"
        self.assertEqual(owners_of(text, "src/app.py"), ("@core",))


class TestPatterns(unittest.TestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        (rule,) = parse_codeowners("build/ @ops\n")
        self.assertFalse(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertTrue(rule.matches("pkg/build/out.o"))

    def test_anchored_pattern_matches_only_from_root(self) -> None:
        (rule,) = parse_codeowners("/build/ @ops\n")
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("build/out.o"))
        self.assertFalse(rule.matches("pkg/build/out.o"))

    def test_inner_slash_anchors_pattern(self) -> None:
        (rule,) = parse_codeowners("docs/api @docs\n")
        self.assertTrue(rule.anchored)
        self.assertTrue(rule.matches("docs/api/index.md"))
        self.assertFalse(rule.matches("site/docs/api/index.md"))

    def test_extension_glob_does_not_cross_directories_in_name(self) -> None:
        (rule,) = parse_codeowners("*.js @web\n")
        self.assertTrue(rule.matches("app.js"))
        self.assertTrue(rule.matches("web/static/app.js"))
        self.assertFalse(rule.matches("app.jsx"))

    def test_trailing_star_matches_direct_children_only(self) -> None:
        (rule,) = parse_codeowners("docs/* @docs\n")
        self.assertTrue(rule.matches("docs/intro.md"))
        self.assertFalse(rule.matches("docs/guide/setup.md"))

    def test_double_star_spans_directories(self) -> None:
        (rule,) = parse_codeowners("/src/**/test_*.py @qa\n")
        self.assertTrue(rule.matches("src/test_a.py"))
        self.assertTrue(rule.matches("src/pkg/sub/test_b.py"))
        self.assertFalse(rule.matches("src/pkg/helper.py"))

    def test_question_mark_matches_single_character(self) -> None:
        (rule,) = parse_codeowners("/v?.txt @ops\n")
        self.assertTrue(rule.matches("v1.txt"))
        self.assertFalse(rule.matches("v10.txt"))

    def test_directory_without_trailing_slash_owns_contents(self) -> None:
        (rule,) = parse_codeowners("/apps @apps\n")
        self.assertTrue(rule.matches("apps"))
        self.assertTrue(rule.matches("apps/web/main.ts"))
        self.assertFalse(rule.matches("apps2/main.ts"))


class TestOwnerHandles(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for handle in ("@octocat", "@acme/platform-team", "dev@example.com"):
            self.assertTrue(is_valid_owner(handle), handle)

    def test_invalid_handles(self) -> None:
        for handle in ("octocat", "@-bad", "@bad-", "@a--b", "@" + "x" * 40, "@org/"):
            self.assertFalse(is_valid_owner(handle), handle)


class TestAudit(unittest.TestCase):
    FILES = [
        "README.md",
        "src/app.py",
        "src/util.py",
        "docs/intro.md",
        "scripts/deploy.sh",
    ]

    def test_unowned_files_and_coverage(self) -> None:
        rules = parse_codeowners("/src/ @src\n*.md @docs @core\n")
        report = audit_coverage(rules, self.FILES)
        self.assertEqual(report.unowned, ("scripts/deploy.sh",))
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.owners_by_path["docs/intro.md"], ("@docs", "@core"))

    def test_owner_counts_are_sorted_and_deterministic(self) -> None:
        rules = parse_codeowners("* @core\n/src/ @src @core\n")
        first = audit_coverage(rules, self.FILES)
        second = audit_coverage(rules, reversed(self.FILES))
        self.assertEqual(list(first.owner_file_counts.items()), [("@core", 5), ("@src", 2)])
        self.assertEqual(first, second)

    def test_shadowed_and_unmatched_dead_rules(self) -> None:
        rules = parse_codeowners("/src/app.py @alice\n/legacy/ @bob\n/src/ @src\n* @core\n")
        report = audit_coverage(rules, self.FILES)
        self.assertEqual(report.dead_rules, (
            DeadRule(rule=rules[0], reason="shadowed", shadowed_by=(4,)),
            DeadRule(rule=rules[1], reason="unmatched"),
            DeadRule(rule=rules[2], reason="shadowed", shadowed_by=(4,)),
        ))
        self.assertEqual(report.unowned, ())
        self.assertEqual(report.coverage_percent, 100.0)

    def test_invalid_owner_handles_reported(self) -> None:
        rules = parse_codeowners("* @core\n/docs/ docs-team @docs\n")
        report = audit_coverage(rules, self.FILES)
        self.assertEqual(report.invalid_owners, (InvalidOwner(line=2, handle="docs-team"),))
        self.assertEqual(report.owners_by_path["docs/intro.md"], ("@core",))
        self.assertEqual(report.dead_rules, ())

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        rules = parse_codeowners("/src/ @src\n")
        report = audit_coverage(rules, ["./src/app.py", "src\\app.py", "/src/app.py"])
        self.assertEqual(list(report.owners_by_path), ["src/app.py"])
        self.assertEqual(report.owner_file_counts, {"@src": 1})

    def test_coverage_rounds_to_two_decimals(self) -> None:
        rules = parse_codeowners("/a @a\n")
        report = audit_coverage(rules, ["a", "b", "c"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_empty_file_list(self) -> None:
        report = audit_coverage(parse_codeowners("* @core\n"), [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_file_counts, {})


if __name__ == "__main__":
    unittest.main()
