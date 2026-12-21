import dataclasses
import textwrap
import unittest

from repo_ready.codeowners_check import (
    CodeownersRule,
    find_unowned_files,
    match_owners,
    parse_codeowners,
)


def owners(codeowners: str, relpath: str) -> tuple[str, ...]:
    return match_owners(parse_codeowners(textwrap.dedent(codeowners)), relpath)


class TestParse(unittest.TestCase):
    def test_rules_keep_order_owners_and_line_numbers(self) -> None:
        rules = parse_codeowners(
            textwrap.dedent(
                """\
                # Global owners
                *       @org/everyone

                *.js    @js-owner dev@example.com  # inline comment
                /docs/
                """
            )
        )
        self.assertEqual(
            [(r.pattern, r.owners, r.line) for r in rules],
            [
                ("*", ("@org/everyone",), 2),
                ("*.js", ("@js-owner", "dev@example.com"), 4),
                ("/docs/", (), 5),
            ],
        )

    def test_empty_and_comment_only_input(self) -> None:
        self.assertEqual(parse_codeowners(""), ())
        self.assertEqual(parse_codeowners("\n   \n# only a comment\n\t\n"), ())

    def test_invalid_lines_are_skipped(self) -> None:
        rules = parse_codeowners(
            textwrap.dedent(
                """\
                !negated.txt @a
                [abc].txt @a
                / @a
                *.py not-an-owner
                *.py @bad_name!
                *.md @good
                """
            )
        )
        self.assertEqual([(r.pattern, r.line) for r in rules], [("*.md", 6)])

    def test_bom_crlf_and_escaped_hash(self) -> None:
        text = "\N{ZERO WIDTH NO-BREAK SPACE}*.c @c\r\n\\#notes @n\r\n"
        rules = parse_codeowners(text)
        self.assertEqual([r.pattern for r in rules], ["*.c", "\\#notes"])
        self.assertEqual(match_owners(rules, "#notes"), ("@n",))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_codeowners(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_codeowners(b"* @a")  # type: ignore[arg-type]

    def test_rule_is_frozen_and_comparable(self) -> None:
        rule = CodeownersRule("*.py", ("@a",), 1)
        self.assertEqual(rule, CodeownersRule("*.py", ["@a"], 1))  # type: ignore[arg-type]
        self.assertEqual(rule.owners, ("@a",))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.pattern = "x"  # type: ignore[misc]

    def test_rule_rejects_unsupported_pattern(self) -> None:
        for pattern in ("!a", "[ab]", "/", ""):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                CodeownersRule(pattern)

    def test_parse_is_deterministic(self) -> None:
        text = "* @a\n/src/ @b\n*.md @c\n"
        self.assertEqual(parse_codeowners(text), parse_codeowners(text))


class TestGlobSemantics(unittest.TestCase):
    def assertMatches(self, pattern: str, matching: list[str], other: list[str]) -> None:
        rule = CodeownersRule(pattern, ("@o",))
        for path in matching:
            with self.subTest(pattern=pattern, path=path):
                self.assertTrue(rule.matches(path))
        for path in other:
            with self.subTest(pattern=pattern, path=path):
                self.assertFalse(rule.matches(path))

    def test_star_matches_everything(self) -> None:
        self.assertMatches("*", ["a", "a/b/c.txt", ".hidden"], [])

    def test_extension_matches_anywhere(self) -> None:
        self.assertMatches("*.js", ["a.js", "src/x/a.js"], ["a.jsx", "a.ts"])

    def test_unanchored_name_matches_files_and_directories_anywhere(self) -> None:
        self.assertMatches(
            "build", ["build", "build/out.o", "a/build/out.o"], ["builder", "a/rebuild"]
        )

    def test_trailing_slash_matches_directories_only(self) -> None:
        self.assertMatches("apps/", ["apps/a", "x/apps/y/z"], ["apps", "myapps/a"])

    def test_leading_slash_anchors_to_root(self) -> None:
        self.assertMatches("/docs/", ["docs/a.md", "docs/x/y.md"], ["src/docs/a.md"])
        self.assertMatches("/Makefile", ["Makefile"], ["sub/Makefile"])

    def test_inner_slash_anchors_to_root(self) -> None:
        self.assertMatches(
            "docs/*",
            ["docs/getting-started.md"],
            ["docs/build-app/troubleshooting.md", "x/docs/a.md"],
        )
        self.assertMatches("src/app", ["src/app", "src/app/main.py"], ["lib/src/app"])

    def test_double_star_forms(self) -> None:
        self.assertMatches("**/logs", ["logs", "a/logs", "a/b/logs/x"], ["logsx"])
        self.assertMatches("docs/**", ["docs/a", "docs/a/b"], ["docs", "x/docs/a"])
        self.assertMatches("a/**/b", ["a/b", "a/x/b", "a/x/y/b/c"], ["a/xb", "x/a/b"])

    def test_question_mark_and_star_do_not_cross_slash(self) -> None:
        self.assertMatches("file?.txt", ["file1.txt", "d/fileA.txt"], ["file10.txt"])
        self.assertMatches("/src/*.py", ["src/a.py"], ["src/pkg/a.py"])

    def test_regex_metacharacters_are_literal(self) -> None:
        self.assertMatches("a+b(1).txt", ["a+b(1).txt"], ["aab1.txt"])

    def test_case_sensitive(self) -> None:
        self.assertMatches("README.md", ["README.md"], ["readme.md"])


class TestMatchOwners(unittest.TestCase):
    CODEOWNERS = """\
        *               @org/default
        *.js            @js
        /docs/          @docs-team
        /docs/generated/
        /src/**/test_*  @qa tester@example.com
        """

    def test_last_match_wins(self) -> None:
        self.assertEqual(owners(self.CODEOWNERS, "README.md"), ("@org/default",))
        self.assertEqual(owners(self.CODEOWNERS, "web/app.js"), ("@js",))
        self.assertEqual(owners(self.CODEOWNERS, "docs/app.js"), ("@docs-team",))
        self.assertEqual(
            owners(self.CODEOWNERS, "src/pkg/test_x.py"), ("@qa", "tester@example.com")
        )

    def test_rule_without_owners_clears_ownership(self) -> None:
        self.assertEqual(owners(self.CODEOWNERS, "docs/generated/api.md"), ())

    def test_no_rules_or_no_match(self) -> None:
        self.assertEqual(match_owners((), "a.py"), ())
        self.assertEqual(owners("*.md @d\n", "a.py"), ())

    def test_paths_are_normalized(self) -> None:
        self.assertEqual(owners("/src/ @s\n", "./src/a.py"), ("@s",))
        self.assertEqual(owners("/src/ @s\n", "src\\a.py"), ("@s",))
        self.assertEqual(owners("/src/ @s\n", "src//a.py"), ("@s",))

    def test_unsafe_or_invalid_paths_have_no_owner(self) -> None:
        for path in ("", "  ", ".", "/etc/passwd", "../outside", "C:\\x", None, 3):
            with self.subTest(path=path):
                self.assertEqual(owners("* @all\n", path), ())  # type: ignore[arg-type]

    def test_accepts_any_iterable_of_rules(self) -> None:
        rules = parse_codeowners("* @a\n*.py @b\n")
        self.assertEqual(match_owners(iter(rules), "x.py"), ("@b",))
        self.assertEqual(match_owners(list(rules), "x.txt"), ("@a",))


class TestFindUnownedFiles(unittest.TestCase):
    def test_reports_sorted_unique_unowned_files(self) -> None:
        rules = parse_codeowners("*.py @py\n/vendor/\n")
        files = ["z.txt", "src/a.py", "vendor/lib.py", "a.md", "z.txt", "./a.md"]
        self.assertEqual(find_unowned_files(rules, files), ("a.md", "vendor/lib.py", "z.txt"))

    def test_everything_owned_or_empty_inputs(self) -> None:
        rules = parse_codeowners("* @all\n")
        self.assertEqual(find_unowned_files(rules, ["a", "b/c"]), ())
        self.assertEqual(find_unowned_files(rules, []), ())
        self.assertEqual(find_unowned_files((), ["b", "a"]), ("a", "b"))

    def test_skips_invalid_entries(self) -> None:
        files = ["ok.txt", "", "/abs", "../up", None, 7]
        self.assertEqual(find_unowned_files((), files), ("ok.txt",))  # type: ignore[arg-type]

    def test_single_string_is_one_path(self) -> None:
        self.assertEqual(find_unowned_files((), "readme"), ("readme",))

    def test_accepts_generators_and_is_deterministic(self) -> None:
        text = "* @a\n/build/\n"
        files = [f"build/{n}.o" for n in range(5)] + ["src/main.c"]
        first = find_unowned_files((r for r in parse_codeowners(text)), reversed(files))
        second = find_unowned_files(parse_codeowners(text), files)
        self.assertEqual(first, second)
        self.assertEqual(first, tuple(sorted(f for f in files if f.startswith("build/"))))


if __name__ == "__main__":
    unittest.main()
