import unittest

from repo_ready.codeowners_audit_d25o1_089 import (
    CodeownersRule,
    InvalidOwner,
    ShadowedRule,
    audit_coverage,
    parse_codeowners,
    resolve_files,
)


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines(self) -> None:
        self.assertEqual(
            parse_codeowners("# top\n\n*.py @py # trailing\n/docs/ @docs\n"),
            (
                CodeownersRule(3, "*.py", ("@py",)),
                CodeownersRule(4, "/docs/", ("@docs",)),
            ),
        )


class TestResolve(unittest.TestCase):
    def test_last_match_wins(self) -> None:
        files = ["web/app.js", "lib/a.js", "README.md"]
        result = resolve_files("* @all\n*.js @js\n/web/ @web\n", files)
        self.assertEqual(
            list(result.items()),
            [("README.md", ("@all",)), ("lib/a.js", ("@js",)), ("web/app.js", ("@web",))],
        )

    def test_later_general_rule_beats_earlier_specific_rule(self) -> None:
        self.assertEqual(resolve_files("/web/ @web\n* @all\n", ["web/a"]), {"web/a": ("@all",)})

    def test_anchored_versus_unanchored(self) -> None:
        files = ["docs/a", "src/docs/a"]
        self.assertEqual(
            resolve_files("/docs/ @d\n", files), {"docs/a": ("@d",), "src/docs/a": ()}
        )
        self.assertEqual(
            resolve_files("docs/ @d\n", files), {"docs/a": ("@d",), "src/docs/a": ("@d",)}
        )

    def test_glob_wildcards(self) -> None:
        result = resolve_files("docs/* @d\n", ["docs/a", "docs/b/c"])
        self.assertEqual(result, {"docs/a": ("@d",), "docs/b/c": ()})

    def test_paths_are_normalized_and_deduplicated(self) -> None:
        self.assertEqual(resolve_files("* @a\n", ["./x", "x"]), {"x": ("@a",)})

    def test_rejects_bad_input(self) -> None:
        for call in (resolve_files, audit_coverage):
            with self.assertRaises(TypeError):
                call("* @a\n", "src/a.py")
            for path in ("../x", "/etc/passwd"):
                with self.assertRaises(ValueError):
                    call("* @a\n", [path])


class TestAudit(unittest.TestCase):
    def test_unowned_files_counts_and_percentage(self) -> None:
        content = "*.py @zed @amy\n/src/ @amy\n/vendor/\n*.py2 @amy @amy\n"
        report = audit_coverage(content, ["vendor/v", "b.py", "src/a", "c.py2", "README", "d"])
        self.assertEqual(report.unowned, ("README", "d", "vendor/v"))
        self.assertEqual(report.owner_counts, (("@amy", 3), ("@zed", 1)))
        self.assertEqual(report.coverage_percent, 50.0)

    def test_percentage_is_rounded(self) -> None:
        report = audit_coverage("/src/ @s\n", ["src/a", "src/b", "c"])
        self.assertEqual(report.coverage_percent, 66.67)

    def test_shadowed_rules(self) -> None:
        content = "*.py @py\n/a/ @a\n* @all\n/b/ @b\n"
        report = audit_coverage(content, ["a/x.py", "b/y"])
        self.assertEqual(
            report.shadowed,
            (ShadowedRule(1, "*.py", (3,)), ShadowedRule(2, "/a/", (3,))),
        )

    def test_partially_overridden_or_unmatched_rule_is_not_shadowed(self) -> None:
        content = "/src/ @s\n/src/gen/ @g\n/none/ @n\n"
        report = audit_coverage(content, ["src/a", "src/gen/b"])
        self.assertEqual(report.shadowed, ())

    def test_invalid_owners_skip_the_line(self) -> None:
        report = audit_coverage("* @ok\n*.md bad @docs @org/\n", ["a.md"])
        self.assertEqual(
            report.invalid_owners, (InvalidOwner(2, "bad"), InvalidOwner(2, "@org/"))
        )
        self.assertEqual(report.owners, (("a.md", ("@ok",)),))
        self.assertEqual(report.shadowed, ())

    def test_empty_file_list(self) -> None:
        report = audit_coverage("* @a\n", [])
        self.assertEqual(
            (report.owners, report.unowned, report.owner_counts, report.coverage_percent),
            ((), (), (), 100.0),
        )

    def test_result_is_independent_of_file_order(self) -> None:
        content = "* @b @a\n"
        self.assertEqual(
            audit_coverage(content, ["y", "x"]), audit_coverage(content, ["x", "y"])
        )


if __name__ == "__main__":
    unittest.main()
