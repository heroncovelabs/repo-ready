import json
import unittest

import pytest

from repo_ready.codeowners_audit_d26o8b_057 import (
    CodeownersAudit,
    DeadRule,
    FileOwnership,
    OwnerCount,
    OwnerRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_matches,
    resolve_owners,
)


def owners_of(text: str, path: str) -> tuple[str, ...]:
    (ownership,) = resolve_owners(parse_codeowners(text), [path])
    return ownership.owners


class PatternTestCase(unittest.TestCase):
    def check(self, pattern: str, matching: list[str], other: list[str]) -> None:
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(pattern_matches(pattern, path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(pattern_matches(pattern, path))


class TestParse(unittest.TestCase):
    def test_comments_blank_lines_and_line_numbers(self) -> None:
        text = "# header\n\n  \t\n*.py @py  # trailing @not-owner\n  # indented\ndocs/\t@org/docs dev@example.com\n/none\n"
        self.assertEqual(
            parse_codeowners(text),
            (
                OwnerRule(4, "*.py", ("@py",)),
                OwnerRule(6, "docs/", ("@org/docs", "dev@example.com")),
                OwnerRule(7, "/none", ()),
            ),
        )

    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("# nothing"), ())

    def test_bom_and_crlf_are_ignored(self) -> None:
        self.assertEqual(
            parse_codeowners("\ufeff* @a\r\n\r\n*.py @b\r\n"),
            (OwnerRule(1, "*", ("@a",)), OwnerRule(3, "*.py", ("@b",))),
        )

    def test_hash_inside_a_token_is_not_a_comment(self) -> None:
        self.assertEqual(parse_codeowners("c#/ @a"), (OwnerRule(1, "c#/", ("@a",)),))

    def test_escaped_space_stays_in_the_pattern(self) -> None:
        self.assertEqual(parse_codeowners("my\\ docs/ @a"), (OwnerRule(1, "my\\ docs/", ("@a",)),))
        self.assertEqual(owners_of("my\\ docs/ @a", "my docs/x.md"), ("@a",))

    def test_repeated_owner_is_collapsed(self) -> None:
        self.assertEqual(parse_codeowners("* @b @a @b")[0].owners, ("@b", "@a"))

    def test_non_string_text_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="text must be a string"):
            parse_codeowners(b"* @a")  # type: ignore[arg-type]


class TestAnchoring(PatternTestCase):
    def test_unanchored_name_matches_at_any_depth(self) -> None:
        self.check("setup.py", ["setup.py", "a/b/setup.py"], ["setup.pyc", "my-setup.py"])

    def test_leading_slash_anchors_at_the_root(self) -> None:
        self.check("/setup.py", ["setup.py"], ["a/setup.py"])

    def test_inner_slash_anchors_at_the_root(self) -> None:
        self.check("build/logs", ["build/logs", "build/logs/a.log"], ["src/build/logs/a.log"])

    def test_unanchored_directory(self) -> None:
        self.check("apps/", ["apps/a", "x/apps/b/c"], ["apps", "x/apps", "myapps/a"])

    def test_anchored_directory(self) -> None:
        self.check("/docs/", ["docs/a", "docs/b/c"], ["docs", "x/docs/a", "docs2/a"])

    def test_directory_name_without_trailing_slash_owns_its_contents(self) -> None:
        self.check("/doc", ["doc", "doc/a/b"], ["docs/a", "x/doc"])


class TestWildcards(PatternTestCase):
    def test_star_alone_matches_everything(self) -> None:
        self.check("*", ["a", "a/b/c", ".github/x"], [])
        self.check("**", ["a", "a/b/c"], [])

    def test_anchored_star_matches_root_files_only(self) -> None:
        self.check("/*", ["a"], ["a/b"])

    def test_extension(self) -> None:
        self.check("*.js", ["a.js", "x/y/a.js", ".js"], ["a.jsx", "a_js"])
        self.check("/src/*.js", ["src/a.js"], ["src/x/a.js", "x/src/a.js"])

    def test_final_star_segment_matches_direct_children_only(self) -> None:
        self.check("docs/*", ["docs/a.md"], ["docs/x/a.md", "docs"])

    def test_star_directory(self) -> None:
        self.check("/pkg/*/", ["pkg/a/x", "pkg/a/b/x"], ["pkg/a"])

    def test_star_in_the_middle_spans_one_segment(self) -> None:
        self.check("/pkg/*/test", ["pkg/a/test", "pkg/a/test/x"], ["pkg/test", "pkg/a/b/test"])

    def test_question_mark_matches_one_character(self) -> None:
        self.check("/v?.txt", ["v1.txt", "vé.txt"], ["v.txt", "v10.txt", "v/.txt"])

    def test_double_star_positions(self) -> None:
        self.check("**/logs", ["logs", "logs/a", "x/y/logs/a"], ["catalogs/a"])
        self.check("/src/**", ["src/a", "src/a/b"], ["src", "x/src/a"])
        self.check("a/**/b", ["a/b", "a/x/b", "a/x/y/b/c"], ["ab", "x/a/b"])
        self.check("a/**/**/b", ["a/b", "a/x/y/b"], ["a/xb"])
        self.check("a/**/", ["a/x/f"], ["a/f"])

    def test_double_star_inside_a_segment_acts_as_star(self) -> None:
        self.check("/a**c", ["abbc"], ["a/c"])

    def test_escaped_wildcards_and_regex_characters_are_literal(self) -> None:
        self.check("/a\\*b", ["a*b"], ["axb"])
        self.check("/\\[id\\].ts", ["[id].ts"], ["i.ts"])
        self.check("/a+(b).c", ["a+(b).c"], ["aa(b).c", "a+(b)xc"])

    def test_matching_is_case_sensitive_and_supports_unicode(self) -> None:
        self.check("/Дока/", ["Дока/файл.md"], ["дока/файл.md"])

    def test_paths_are_normalized(self) -> None:
        self.check("/src/a.py", ["./src/a.py", "src\\a.py", "src//a.py"], [])

    def test_invalid_patterns_are_rejected(self) -> None:
        for pattern, message in (
            ("!a", "negation"),
            ("\\#a", "leading #"),
            ("a[0-9]", "ranges"),
            ("a]", "ranges"),
            ("a***", "consecutive"),
            ("a\\", "backslash"),
            ("a\\/b", "backslash"),
            ("/", "segments"),
            ("a//b", "segments"),
            ("./a", "segments"),
            ("../a", "segments"),
            ("", "segments"),
        ):
            with self.subTest(pattern=pattern), pytest.raises(ValueError, match=message):
                pattern_matches(pattern, "a")

    def test_invalid_path_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="repository-relative"):
            pattern_matches("*", "/etc/passwd")
        with pytest.raises(TypeError, match="path must be a string"):
            pattern_matches("*", None)  # type: ignore[arg-type]


class TestOwnerSyntax(unittest.TestCase):
    def test_valid_owners(self) -> None:
        for owner in (
            "@octocat",
            "@a-b1",
            "@mona_corp",
            "@org/team-name",
            "@org/team_x.y",
            "dev+ci@example.co.uk",
            "@" + "a" * 39,
        ):
            with self.subTest(owner=owner):
                self.assertTrue(is_valid_owner(owner))

    def test_invalid_owners(self) -> None:
        for owner in (
            "",
            "octocat",
            "@",
            "@-a",
            "@a-",
            "@a--b",
            "@org/",
            "@org/team/x",
            "@" + "a" * 40,
            "@" + "a" * 40 + "/team",
            "@юзер",
            "@a\n",
            "user@",
            "user@host",
            "@user@example.com",
        ):
            with self.subTest(owner=owner):
                self.assertFalse(is_valid_owner(owner))


class TestPrecedence(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.js @js\n/web/ @web\n"
        self.assertEqual(
            resolve_owners(parse_codeowners(text), ["web/app.js", "lib/app.js", "README.md"]),
            (
                FileOwnership("README.md", ("@default",), 1),
                FileOwnership("lib/app.js", ("@js",), 2),
                FileOwnership("web/app.js", ("@web",), 3),
            ),
        )

    def test_order_beats_specificity(self) -> None:
        self.assertEqual(owners_of("/web/app.js @web\n* @default\n", "web/app.js"), ("@default",))

    def test_owners_are_replaced_not_merged(self) -> None:
        self.assertEqual(owners_of("* @a @b\n*.py @c\n", "x.py"), ("@c",))

    def test_rule_without_owners_clears_ownership(self) -> None:
        rules = parse_codeowners("* @default\n/vendor/\n")
        self.assertEqual(resolve_owners(rules, ["vendor/a.c"]), (FileOwnership("vendor/a.c", (), 2),))

    def test_invalid_line_is_skipped_entirely(self) -> None:
        self.assertEqual(owners_of("* @default\n*.md @docs nobody\n", "a.md"), ("@default",))
        self.assertEqual(owners_of("* @default\n!*.md @docs\n", "a.md"), ("@default",))

    def test_unmatched_path_has_no_rule(self) -> None:
        self.assertEqual(
            resolve_owners(parse_codeowners("*.py @py"), ["a.go"]), (FileOwnership("a.go", (), None),)
        )

    def test_paths_are_sorted_and_deduplicated(self) -> None:
        resolved = resolve_owners((), iter(["b", "./a", "a"]))
        self.assertEqual([file.path for file in resolved], ["a", "b"])

    def test_invalid_path_lists_are_rejected(self) -> None:
        with pytest.raises(TypeError, match="single string"):
            resolve_owners((), "a.py")
        with pytest.raises(TypeError, match="path must be a string"):
            resolve_owners((), [1])  # type: ignore[list-item]
        for path, message in (
            ("", "name a file"),
            (".", "name a file"),
            ("/a", "repository-relative"),
            ("C:\\a", "repository-relative"),
            ("../a", "inside the repository"),
        ):
            with self.subTest(path=path), pytest.raises(ValueError, match=message):
                resolve_owners((), [path])


class TestDeadRules(unittest.TestCase):
    def test_rule_overridden_for_every_file_is_dead(self) -> None:
        audit = audit_codeowners("/src/ @src\n*.py @py\n*.js @js\n", ["src/a.py", "src/b.js"])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/src/", (2, 3)),))
        self.assertFalse(audit.ok)

    def test_rule_winning_one_file_is_alive(self) -> None:
        audit = audit_codeowners("/src/ @src\n/src/gen/ @gen\n", ["src/a.py", "src/gen/b.py"])
        self.assertEqual(audit.dead_rules, ())
        self.assertTrue(audit.ok)

    def test_shadowing_is_detected_without_matching_files(self) -> None:
        audit = audit_codeowners("/a/ @x\n/a/ @y\n*.py @py\n", [])
        self.assertEqual(audit.dead_rules, (DeadRule(1, "/a/", (2,)),))
        for catch_all in ("*", "**", "/**", "**/*", "/**/*"):
            with self.subTest(catch_all=catch_all):
                audit = audit_codeowners(f"*.py @py\n{catch_all} @all\n", [])
                self.assertEqual(audit.dead_rules, (DeadRule(1, "*.py", (2,)),))

    def test_rule_without_matches_is_unmatched_not_dead(self) -> None:
        audit = audit_codeowners("* @all\n/gone/ @x\n", ["a"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(audit.unmatched_rules, (OwnerRule(2, "/gone/", ("@x",)),))

    def test_invalid_rule_neither_shadows_nor_is_dead(self) -> None:
        audit = audit_codeowners("*.py nobody\n*.py @py\n* bad\n", ["a.py"])
        self.assertEqual(audit.dead_rules, ())
        self.assertEqual(audit.unmatched_rules, ())


class TestAudit(unittest.TestCase):
    def test_unowned_files_and_coverage(self) -> None:
        audit = audit_codeowners("*.py @py\n/vendor/\n", ["vendor/c.py", "b.py", "README.md", "a.py", "./a.py"])
        self.assertEqual(audit.unowned, ("README.md", "vendor/c.py"))
        self.assertEqual((audit.total_files, audit.owned_files), (4, 2))
        self.assertEqual(audit.coverage_percent, 50.0)
        self.assertFalse(audit.ok)

    def test_owner_counts(self) -> None:
        text = "* @zed\n*.py @Org/Py dev@example.com\n/idle/ @idle\n*.md @ZED @org/py\n"
        audit = audit_codeowners(text, ["a.py", "b.md", "c"])
        self.assertEqual(
            audit.owner_counts,
            (
                OwnerCount("@idle", 0, 0.0),
                OwnerCount("@Org/Py", 2, 66.67),
                OwnerCount("@zed", 2, 66.67),
                OwnerCount("dev@example.com", 1, 33.33),
            ),
        )

    def test_same_owner_in_two_spellings_counts_a_file_once(self) -> None:
        self.assertEqual(audit_codeowners("* @A @a\n", ["f"]).owner_counts, (OwnerCount("@A", 1, 100.0),))

    def test_invalid_owners_and_patterns_are_reported(self) -> None:
        audit = audit_codeowners("* @ok\n*.md @docs bad @org/\n![a] @x worse\n", ["a.md"])
        self.assertEqual(
            [(item.line, item.value) for item in audit.invalid_owners], [(2, "bad"), (2, "@org/"), (3, "worse")]
        )
        self.assertIn("@org/team", audit.invalid_owners[0].reason)
        self.assertEqual(
            [(item.line, item.value) for item in audit.invalid_patterns], [(3, "![a]")]
        )
        self.assertIn("negation", audit.invalid_patterns[0].reason)
        self.assertEqual([count.owner for count in audit.owner_counts], ["@ok"])
        self.assertFalse(audit.ok)

    def test_no_files_is_fully_covered(self) -> None:
        audit = audit_codeowners("* @a\n", [])
        self.assertEqual((audit.total_files, audit.coverage_percent), (0, 100.0))
        self.assertEqual(audit.owner_counts, (OwnerCount("@a", 0, 0.0),))

    def test_no_rules_leaves_everything_unowned(self) -> None:
        audit = audit_codeowners("", ["a"])
        self.assertEqual((audit.unowned, audit.coverage_percent), (("a",), 0.0))
        self.assertEqual(audit.owner_counts, ())

    def test_result_does_not_depend_on_path_order(self) -> None:
        text = "* @a\n*.py @b @c\n/x/ @d\n"
        paths = ["x/1.py", "2.py", "x/3", "4"]
        first: CodeownersAudit = audit_codeowners(text, paths)
        self.assertEqual(first, audit_codeowners(text, reversed(paths)))

    def test_large_file_list(self) -> None:
        paths = [f"src/m{number}.py" for number in range(5000)] + ["README.md"]
        audit = audit_codeowners("/src/ @src\n", paths)
        self.assertEqual(audit.owner_counts, (OwnerCount("@src", 5000, 99.98),))
        self.assertEqual(audit.coverage_percent, 99.98)

    def test_to_dict_is_json_serializable(self) -> None:
        data = json.loads(json.dumps(audit_codeowners("*.py @py\n", ["a.py", "b"]).to_dict()))
        self.assertEqual(
            data,
            {
                "files": [
                    {"path": "a.py", "owners": ["@py"], "rule_line": 1},
                    {"path": "b", "owners": [], "rule_line": None},
                ],
                "unowned": ["b"],
                "owner_counts": [{"owner": "@py", "files": 1, "percent": 50.0}],
                "dead_rules": [],
                "unmatched_rules": [],
                "invalid_owners": [],
                "invalid_patterns": [],
                "total_files": 2,
                "owned_files": 1,
                "coverage_percent": 50.0,
                "ok": False,
            },
        )

    def test_invalid_input_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="text must be a string"):
            audit_codeowners(None, [])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="single string"):
            audit_codeowners("", "a.py")
        with pytest.raises(ValueError, match="inside the repository"):
            audit_codeowners("* @a\n", ["../x"])


if __name__ == "__main__":
    unittest.main()
