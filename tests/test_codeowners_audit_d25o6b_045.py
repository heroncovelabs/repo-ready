import unittest

from repo_ready.codeowners_audit_d25o6b_045 import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    pattern_to_regex,
)


def _owners_for(text: str, path: str) -> tuple:
    return audit_codeowners(text, [path])["owners"][path]


class TestParsing(unittest.TestCase):
    def test_comments_and_blank_lines_ignored(self) -> None:
        text = "# header\n\n   \n*.py @alice  # trailing\n"
        parsed = parse_codeowners(text)
        self.assertEqual(len(parsed.rules), 1)
        self.assertEqual(parsed.rules[0].line, 4)
        self.assertEqual(parsed.rules[0].owners, ("@alice",))

    def test_rule_without_owners_is_kept_as_clearing_rule(self) -> None:
        parsed = parse_codeowners("*  @everyone\ndocs/\n")
        self.assertEqual(parsed.rules[1].owners, ())

    def test_invalid_owner_reported_and_dropped(self) -> None:
        parsed = parse_codeowners("*.py @good bad-handle @org/team\n")
        self.assertEqual(parsed.rules[0].owners, ("@good", "@org/team"))
        self.assertEqual(parsed.invalid_owners, ((1, "bad-handle"),))

    def test_non_string_text_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_codeowners(None)  # type: ignore[arg-type]

    def test_owner_validation(self) -> None:
        self.assertTrue(is_valid_owner("@alice"))
        self.assertTrue(is_valid_owner("@org/team-name"))
        self.assertTrue(is_valid_owner("dev@example.com"))
        self.assertFalse(is_valid_owner("alice"))
        self.assertFalse(is_valid_owner("@"))
        self.assertFalse(is_valid_owner("@-bad"))
        self.assertFalse(is_valid_owner("@org/"))
        self.assertFalse(is_valid_owner(42))  # type: ignore[arg-type]


class TestMatching(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        text = "* @default\n*.py @python\nsrc/app.py @app\n"
        self.assertEqual(_owners_for(text, "src/app.py"), ("@app",))
        self.assertEqual(_owners_for(text, "lib/util.py"), ("@python",))
        self.assertEqual(_owners_for(text, "README.md"), ("@default",))

    def test_unanchored_name_matches_at_any_depth(self) -> None:
        text = "build.log @ops\n"
        self.assertEqual(_owners_for(text, "build.log"), ("@ops",))
        self.assertEqual(_owners_for(text, "a/b/build.log"), ("@ops",))
        self.assertEqual(_owners_for(text, "a/build.log.bak"), ())

    def test_anchored_pattern_matches_only_root(self) -> None:
        text = "/build.log @ops\n"
        self.assertEqual(_owners_for(text, "build.log"), ("@ops",))
        self.assertEqual(_owners_for(text, "a/build.log"), ())

    def test_pattern_with_inner_slash_is_anchored(self) -> None:
        text = "docs/guide.md @writers\n"
        self.assertEqual(_owners_for(text, "docs/guide.md"), ("@writers",))
        self.assertEqual(_owners_for(text, "x/docs/guide.md"), ())

    def test_directory_pattern_matches_contents_at_any_depth(self) -> None:
        text = "logs/ @ops\n"
        self.assertEqual(_owners_for(text, "logs/today.txt"), ("@ops",))
        self.assertEqual(_owners_for(text, "app/logs/today.txt"), ("@ops",))
        self.assertEqual(_owners_for(text, "logsfile.txt"), ())

    def test_anchored_directory_pattern(self) -> None:
        text = "/src/ @core\n"
        self.assertEqual(_owners_for(text, "src/main.py"), ("@core",))
        self.assertEqual(_owners_for(text, "pkg/src/main.py"), ())

    def test_star_does_not_cross_directories(self) -> None:
        text = "/src/*.py @core\n"
        self.assertEqual(_owners_for(text, "src/a.py"), ("@core",))
        self.assertEqual(_owners_for(text, "src/deep/a.py"), ())

    def test_double_star_spans_directories(self) -> None:
        text = "/src/**/test_*.py @qa\n"
        self.assertEqual(_owners_for(text, "src/test_a.py"), ("@qa",))
        self.assertEqual(_owners_for(text, "src/x/y/test_b.py"), ("@qa",))
        self.assertEqual(_owners_for(text, "other/test_a.py"), ())

    def test_trailing_double_star_matches_below_directory(self) -> None:
        text = "/docs/** @docs\n"
        self.assertEqual(_owners_for(text, "docs/a/b.md"), ("@docs",))
        self.assertEqual(_owners_for(text, "docs"), ())

    def test_question_mark_matches_one_character(self) -> None:
        text = "file?.txt @one\n"
        self.assertEqual(_owners_for(text, "file1.txt"), ("@one",))
        self.assertEqual(_owners_for(text, "file12.txt"), ())

    def test_empty_owner_list_clears_ownership(self) -> None:
        text = "* @team\n/vendor/\n"
        self.assertEqual(_owners_for(text, "vendor/lib.js"), ())
        self.assertEqual(_owners_for(text, "src/a.js"), ("@team",))

    def test_pattern_regex_rejects_empty_pattern(self) -> None:
        with self.assertRaises(ValueError):
            pattern_to_regex("/")
        with self.assertRaises(ValueError):
            pattern_to_regex("//")


class TestAudit(unittest.TestCase):
    TEXT = "* @default\n*.py @python @default\n/docs/ @docs\n*.md @python\n"

    def test_owner_counts_and_coverage(self) -> None:
        paths = ["a.py", "docs/index.md", "README.md", "b.py"]
        result = audit_codeowners(self.TEXT, paths)
        self.assertEqual(result["owners"]["a.py"], ("@python", "@default"))
        # "*.md @python" is the last matching rule for docs/index.md, so it
        # overrides "/docs/ @docs" (which is therefore dead for this list).
        self.assertEqual(result["owners"]["docs/index.md"], ("@python",))
        self.assertEqual(result["owners"]["README.md"], ("@python",))
        self.assertEqual(result["unowned"], [])
        self.assertEqual(
            result["owner_counts"],
            {"@default": 2, "@python": 4},
        )
        self.assertEqual(result["coverage_percent"], 100.0)

    def test_unowned_files_detected(self) -> None:
        text = "*.py @python\n"
        result = audit_codeowners(text, ["a.py", "notes.txt", "img/logo.png"])
        self.assertEqual(result["unowned"], ["img/logo.png", "notes.txt"])
        self.assertEqual(result["owner_counts"], {"@python": 1})
        self.assertEqual(result["coverage_percent"], 33.33)

    def test_coverage_for_empty_file_list_is_full(self) -> None:
        result = audit_codeowners("*.py @python\n", [])
        self.assertEqual(result["unowned"], [])
        self.assertEqual(result["owner_counts"], {})
        self.assertEqual(result["coverage_percent"], 100.0)
        self.assertEqual(result["owners"], {})

    def test_all_unowned_gives_zero_percent(self) -> None:
        result = audit_codeowners("", ["x.txt"])
        self.assertEqual(result["coverage_percent"], 0.0)
        self.assertEqual(result["unowned"], ["x.txt"])

    def test_paths_are_normalised_and_deduplicated(self) -> None:
        result = audit_codeowners("*.py @python\n", ["./a.py", "a.py", "/a.py"])
        self.assertEqual(list(result["owners"]), ["a.py"])
        self.assertEqual(result["owner_counts"], {"@python": 1})

    def test_invalid_path_rejected(self) -> None:
        for bad in ("", ".", "/", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    audit_codeowners("*.py @python\n", [bad])  # type: ignore[list-item]

    def test_dead_rule_fully_shadowed_by_later_rule(self) -> None:
        text = "*.py @early\n/src/a.py @late\n*.py @final\n"
        result = audit_codeowners(text, ["src/a.py", "b.py"])
        self.assertEqual(result["dead_rules"], [(1, "*.py"), (2, "/src/a.py")])

    def test_rule_matching_nothing_is_dead(self) -> None:
        result = audit_codeowners("/missing/ @nobody\n", ["a.txt"])
        self.assertEqual(result["dead_rules"], [(1, "/missing/")])

    def test_partially_shadowed_rule_is_not_dead(self) -> None:
        text = "*.py @a\n/src/x.py @b\n"
        result = audit_codeowners(text, ["src/x.py", "y.py"])
        self.assertEqual(result["dead_rules"], [])

    def test_invalid_owners_reported_sorted(self) -> None:
        text = "*.py nobody @zed\n*.md nope\n"
        result = audit_codeowners(text, ["a.py"])
        self.assertEqual(result["invalid_owners"], [(1, "nobody"), (2, "nope")])

    def test_result_is_deterministic(self) -> None:
        paths = ["z.py", "a.md", "m/n.txt"]
        self.assertEqual(
            audit_codeowners(self.TEXT, paths),
            audit_codeowners(self.TEXT, list(reversed(paths))),
        )


if __name__ == "__main__":
    unittest.main()
