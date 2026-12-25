import unittest

from repo_ready.codeowners_audit_d25o5_157 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)


def owners_of(content: str, path: str) -> tuple[str, ...]:
    return resolve_owners(parse_codeowners(content), path)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        rules = parse_codeowners(
            "# header\n\n*.py @py-team  # trailing\n  \ndocs/ @org/docs dev@example.com\n"
        )
        self.assertEqual([r.line for r in rules], [3, 5])
        self.assertEqual(rules[0].pattern, "*.py")
        self.assertEqual(rules[0].owners, ("@py-team",))
        self.assertEqual(rules[1].owners, ("@org/docs", "dev@example.com"))

    def test_pattern_without_owners_is_kept(self) -> None:
        rules = parse_codeowners("/vendor/\n")
        self.assertEqual(rules[0].owners, ())

    def test_escaped_hash_pattern(self) -> None:
        self.assertEqual(owners_of("\\#notes @me\n", "a/#notes"), ("@me",))

    def test_empty_content_has_no_rules(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# only comments\n"), ())

    def test_bare_slash_pattern_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners("/ @me\n")

    def test_non_string_content_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]


class TestOwnerValidation(unittest.TestCase):
    def test_valid_handles(self) -> None:
        for token in ("@user", "@my-user", "@org/team", "@org/team.x", "a.b@example.com"):
            with self.subTest(token=token):
                self.assertTrue(is_valid_owner(token))

    def test_invalid_handles(self) -> None:
        for token in ("user", "@-bad", "@bad-", "@", "@org/", "not-an-owner", "a@b"):
            with self.subTest(token=token):
                self.assertFalse(is_valid_owner(token))

    def test_login_length_boundary(self) -> None:
        self.assertTrue(is_valid_owner("@" + "a" * 39))
        self.assertFalse(is_valid_owner("@" + "a" * 40))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        content = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))
        self.assertEqual(owners_of(content, "lib/app.js"), ("@js",))
        self.assertEqual(owners_of(content, "web/app.js"), ("@web",))

    def test_earlier_rule_does_not_override_later_rule(self) -> None:
        content = "/web/ @web\n* @default\n"
        self.assertEqual(owners_of(content, "web/app.js"), ("@default",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        content = "* @default\n/vendor/\n"
        self.assertEqual(owners_of(content, "vendor/lib.c"), ())
        self.assertEqual(owners_of(content, "src/main.c"), ("@default",))

    def test_invalid_owner_rule_is_skipped(self) -> None:
        content = "* @default\n*.md @docs not-an-owner\n"
        self.assertEqual(owners_of(content, "README.md"), ("@default",))

    def test_no_matching_rule_returns_empty(self) -> None:
        self.assertEqual(owners_of("*.py @py\n", "main.go"), ())


class TestAnchoring(unittest.TestCase):
    def test_pattern_without_slash_matches_at_any_depth(self) -> None:
        self.assertEqual(owners_of("*.log @ops\n", "a/b/c/run.log"), ("@ops",))

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        content = "docs/guide.md @docs\n"
        self.assertEqual(owners_of(content, "docs/guide.md"), ("@docs",))
        self.assertEqual(owners_of(content, "src/docs/guide.md"), ())

    def test_leading_slash_anchors_pattern(self) -> None:
        content = "/build.sh @ops\n"
        self.assertEqual(owners_of(content, "build.sh"), ("@ops",))
        self.assertEqual(owners_of(content, "tools/build.sh"), ())

    def test_bare_name_matches_directory_and_its_files(self) -> None:
        self.assertEqual(owners_of("docs @d\n", "docs/a/b.md"), ("@d",))

    def test_directory_pattern_owns_nested_files(self) -> None:
        self.assertEqual(owners_of("/src/ @src\n", "src/x/y.py"), ("@src",))

    def test_trailing_star_matches_direct_children_only(self) -> None:
        content = "/docs/* @docs\n"
        self.assertEqual(owners_of(content, "docs/index.md"), ("@docs",))
        self.assertEqual(owners_of(content, "docs/api/index.md"), ())

    def test_star_and_question_do_not_cross_slash(self) -> None:
        self.assertEqual(owners_of("/a*.py @x\n", "a/b.py"), ())
        self.assertEqual(owners_of("/f?o.py @x\n", "f/o.py"), ())
        self.assertEqual(owners_of("/f?o.py @x\n", "fxo.py"), ("@x",))

    def test_double_star_spans_directories(self) -> None:
        self.assertEqual(owners_of("/**/logs/* @ops\n", "a/b/logs/x.txt"), ("@ops",))
        self.assertEqual(owners_of("apps/** @app\n", "apps/a/b/c.py"), ("@app",))


class TestAudit(unittest.TestCase):
    def test_counts_coverage_and_unowned(self) -> None:
        content = "* @default\n/docs/ @docs\n/vendor/\n"
        report = audit_codeowners(
            content,
            ["src/a.py", "src/b.py", "docs/i.md", "vendor/x.c", "README.md"],
        )
        self.assertEqual(report.unowned, ("vendor/x.c",))
        self.assertEqual(report.owner_counts, {"@default": 3, "@docs": 1})
        self.assertEqual(report.coverage_percent, 80.0)
        self.assertEqual(report.shadowed_rules, ())
        self.assertEqual(report.invalid_owners, ())
        self.assertFalse(report.ok)

    def test_owners_by_file_sorted(self) -> None:
        report = audit_codeowners("* @a\n", ["z.txt", "a.txt"])
        self.assertEqual(
            report.owners_by_file,
            (("a.txt", ("@a",)), ("z.txt", ("@a",))),
        )

    def test_duplicate_paths_counted_once(self) -> None:
        report = audit_codeowners("* @a\n", ["x.py", "./x.py", "/x.py"])
        self.assertEqual(report.owners_by_file, (("x.py", ("@a",)),))
        self.assertEqual(report.owner_counts, {"@a": 1})

    def test_empty_file_list_is_full_coverage(self) -> None:
        report = audit_codeowners("* @a\n", [])
        self.assertEqual(report.coverage_percent, 100.0)
        self.assertEqual(report.owner_counts, {})
        self.assertEqual(report.owners_by_file, ())
        self.assertTrue(report.ok)

    def test_shadowed_rule_is_reported(self) -> None:
        content = "/src/ @early\n* @late\n"
        report = audit_codeowners(content, ["src/a.py"])
        self.assertEqual(report.shadowed_rules, ((1, "/src/"),))
        self.assertEqual(report.owners_by_file, (("src/a.py", ("@late",)),))

    def test_rule_matching_nothing_is_not_shadowed(self) -> None:
        report = audit_codeowners("/nowhere/ @x\n* @y\n", ["a.py"])
        self.assertEqual(report.shadowed_rules, ())

    def test_invalid_owner_reported_and_rule_skipped(self) -> None:
        content = "* @default\n*.md @docs bad-owner\n"
        report = audit_codeowners(content, ["README.md"])
        self.assertEqual(report.invalid_owners, ((2, "bad-owner"),))
        self.assertEqual(report.owners_by_file, (("README.md", ("@default",)),))
        self.assertEqual(report.shadowed_rules, ())
        self.assertFalse(report.ok)

    def test_all_owned_and_clean_is_ok(self) -> None:
        report = audit_codeowners("* @a\n", ["one.py", "dir/two.py"])
        self.assertTrue(report.ok)
        self.assertEqual(report.coverage_percent, 100.0)

    def test_coverage_is_rounded_to_two_decimals(self) -> None:
        report = audit_codeowners("/a.py @x\n", ["a.py", "b.py", "c.py"])
        self.assertEqual(report.coverage_percent, 33.33)

    def test_path_validation(self) -> None:
        for bad in ("", "dir/", "a/../b", "a//b"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_codeowners("* @a\n", [bad])


if __name__ == "__main__":
    unittest.main()
