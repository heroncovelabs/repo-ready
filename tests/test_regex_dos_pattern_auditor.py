import textwrap
import unittest

from repo_ready.regex_dos_pattern_auditor import (
    PatternFinding,
    RegexAuditReport,
    analyze_pattern,
    audit_source,
    audit_sources,
    render_markdown,
)


def _src(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class TestAnalyzePattern(unittest.TestCase):
    def assertFlagged(self, pattern: str, severity: str = "high", **kwargs: bool) -> PatternFinding:
        findings = analyze_pattern(pattern, **kwargs)
        self.assertEqual(len(findings), 1, findings)
        self.assertEqual(findings[0].rule, "nested_quantifier")
        self.assertEqual(findings[0].severity, severity)
        return findings[0]

    def test_classic_nested_plus(self) -> None:
        finding = self.assertFlagged(r"^(a+)+$")
        self.assertEqual(finding.offset, 1)
        self.assertEqual(finding.outer, "(a+)+")
        self.assertEqual(finding.inner, "a+")
        self.assertIn("catastrophic backtracking", finding.message)

    def test_star_inside_star(self) -> None:
        self.assertFlagged(r"(?:\w*)*")

    def test_inner_quantifier_deeper_in_sequence(self) -> None:
        finding = self.assertFlagged(r"^(?:\w+\s?)*$")
        self.assertEqual(finding.inner, r"\w+")

    def test_brace_unbounded_outer_and_inner(self) -> None:
        self.assertFlagged(r"(x{2,}y?){1,}")

    def test_bounded_variable_inner_is_medium(self) -> None:
        finding = self.assertFlagged(r"(a{1,5})*", severity="medium")
        self.assertEqual(finding.inner, "a{1,5}")

    def test_unbounded_inner_preferred_over_bounded(self) -> None:
        finding = self.assertFlagged(r"(a{1,3}b+)+")
        self.assertEqual(finding.inner, "b+")

    def test_nested_inside_named_group_and_alternation(self) -> None:
        self.assertFlagged(r"(?P<word>x|(?:ab+)+)")

    def test_only_outermost_nest_reported(self) -> None:
        finding = self.assertFlagged(r"((a+)+)+")
        self.assertEqual(finding.outer, "((a+)+)+")

    def test_multiple_independent_nests_sorted_by_offset(self) -> None:
        findings = analyze_pattern(r"(a+)+-(b*)*")
        self.assertEqual([f.offset for f in findings], [0, 6])

    def test_safe_patterns(self) -> None:
        for pattern in (
            r"^\d+$",
            r"[a-z]+@[a-z]+\.com",
            r"(ab)+",
            r"(a{3})+",
            r"(?:ab?c)+",
            r"(a+){2}",
            r"(a+)?",
            r"[(a+)+]",
            r"\(a+\)+",
            r"a{,3}",
            r"x{}",
            "",
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(analyze_pattern(pattern), ())

    def test_possessive_and_atomic_are_safe(self) -> None:
        self.assertEqual(analyze_pattern(r"(a+)++"), ())
        self.assertEqual(analyze_pattern(r"(a++)+"), ())
        self.assertEqual(analyze_pattern(r"(?>a+)+"), ())
        self.assertEqual(analyze_pattern(r"(?=a+)+b"), ())

    def test_lazy_quantifiers_still_backtrack(self) -> None:
        self.assertFlagged(r"(a+?)*?")

    def test_escapes_and_classes_are_atoms(self) -> None:
        self.assertFlagged(r"(\x41+|é|\N{BULLET}|[\]a])*")
        self.assertFlagged(r"(a)(\1+)+")

    def test_comments_flags_and_conditionals(self) -> None:
        self.assertEqual(analyze_pattern(r"(?#a++ or b**)x+"), ())
        self.assertFlagged(r"(?i)(a+)+")
        self.assertFlagged(r"(?i-s:a+)+")
        self.assertFlagged(r"(a)?(?(1)(b+)+|c)")

    def test_verbose_mode(self) -> None:
        pattern = "( a + )  +  # nested\n"
        self.assertEqual(analyze_pattern(pattern), ())
        self.assertFlagged(pattern, verbose=True)
        self.assertFlagged("(?x) ( a + ) +")
        self.assertEqual(analyze_pattern(r"(?x) [ ]+ \ +  # (a+)+"), ())

    def test_bytes_pattern(self) -> None:
        self.assertFlagged(rb"(\d+)+")

    def test_invalid_pattern(self) -> None:
        findings = analyze_pattern("(a+")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "invalid_pattern")
        self.assertEqual(findings[0].severity, "error")
        self.assertIn("does not compile", findings[0].message)

    def test_non_pattern_type_rejected(self) -> None:
        for value in (None, 42, ["a+"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    analyze_pattern(value)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(analyze_pattern(r"(a+)+(b*)*"), analyze_pattern(r"(a+)+(b*)*"))


class TestAuditSource(unittest.TestCase):
    def test_module_calls_and_locations(self) -> None:
        source = _src(
            r'''
            import re

            HEADER = re.compile(r"^(\w+\s?)*$")
            SAFE = re.compile(r"^\w+$")

            def parse(text):
                return re.match(r"(a|b+)+c", text)
            '''
        )
        report = audit_source(source, "pkg/parser.py")
        self.assertEqual(report.patterns_checked, 3)
        self.assertEqual(report.files_scanned, 1)
        self.assertFalse(report.passed)
        self.assertEqual(
            [(f.path, f.line, f.column, f.function) for f in report.findings],
            [("pkg/parser.py", 3, 9, "compile"), ("pkg/parser.py", 7, 11, "match")],
        )
        self.assertEqual(report.findings[0].pattern, r"^(\w+\s?)*$")

    def test_aliases_and_keyword_pattern(self) -> None:
        source = _src(
            r'''
            import re as rx
            from re import search as find, sub

            rx.fullmatch(pattern=r"(x+)+", string="")
            find(r"(y*)*", "")
            sub(r"(z+)+", "", "")
            '''
        )
        report = audit_source(source)
        self.assertEqual([f.function for f in report.findings], ["fullmatch", "search", "sub"])
        self.assertTrue(all(f.path == "<string>" for f in report.findings))

    def test_unrelated_and_computed_calls_skipped(self) -> None:
        source = _src(
            r'''
            import re
            from .re import compile
            import other

            other.compile(r"(a+)+")
            compile(r"(a+)+")
            PATTERN = r"(a+)+"
            re.compile(PATTERN)
            re.compile(f"{PATTERN}")
            re.compile(*[r"(a+)+"])
            re.escape(r"(a+)+")
            '''
        )
        report = audit_source(source)
        self.assertEqual(report.patterns_checked, 0)
        self.assertTrue(report.passed)

    def test_verbose_flags_argument(self) -> None:
        source = _src(
            r'''
            import re
            from re import VERBOSE

            re.compile("( a + ) +")
            re.compile("( b + ) +", re.VERBOSE | re.IGNORECASE)
            re.search("( c + ) +", "", flags=re.X)
            re.split("( d + ) +", "", 0, VERBOSE)
            '''
        )
        report = audit_source(source)
        self.assertEqual(report.patterns_checked, 4)
        self.assertEqual([f.line for f in report.findings], [5, 6, 7])

    def test_invalid_literal_reported(self) -> None:
        report = audit_source('import re\nre.compile("[unclosed")\n', "bad.py")
        self.assertEqual(len(report.findings), 1)
        self.assertEqual(report.findings[0].rule, "invalid_pattern")

    def test_bytes_literal(self) -> None:
        report = audit_source('import re\nre.compile(rb"(\\d+)+")\n')
        self.assertEqual(report.findings[0].pattern, r"(\d+)+")

    def test_invalid_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "broken.py: cannot parse"):
            audit_source("def (:\n", "broken.py")
        with self.assertRaises(ValueError):
            audit_source("x = 1\0\n")
        with self.assertRaises(TypeError):
            audit_source(b"import re")  # type: ignore[arg-type]

    def test_empty_source(self) -> None:
        self.assertEqual(audit_source(""), RegexAuditReport((), 0, 1))


class TestAuditSources(unittest.TestCase):
    def test_sorted_across_files(self) -> None:
        sources = {
            "b.py": 'import re\nre.compile(r"(a+)+")\n',
            "a.py": 'import re\nre.compile(r"(b*)*")\nre.compile(r"ok")\n',
        }
        report = audit_sources(sources)
        self.assertEqual([f.path for f in report.findings], ["a.py", "b.py"])
        self.assertEqual(report.patterns_checked, 3)
        self.assertEqual(report.files_scanned, 2)
        self.assertEqual(report, audit_sources(dict(reversed(list(sources.items())))))

    def test_empty_mapping(self) -> None:
        report = audit_sources({})
        self.assertTrue(report.passed)
        self.assertEqual(report.files_scanned, 0)


class TestRenderMarkdown(unittest.TestCase):
    def test_failing_report(self) -> None:
        report = audit_source('import re\nre.compile(r"(a|b+)+")\n', "svc.py")
        text = render_markdown(report)
        self.assertIn("Graded status: **fail**", text)
        self.assertIn("| `svc.py:2` | `re.compile` | nested_quantifier | high |", text)
        self.assertIn("(a\\|b+)+", text)
        self.assertTrue(text.endswith("The Ormas team\n"))

    def test_passing_report(self) -> None:
        text = render_markdown(audit_sources({"ok.py": "x = 1\n"}))
        self.assertIn("Graded status: **pass** -- 0 finding(s) in 0 pattern(s) across 1 file(s).", text)
        self.assertNotIn("| Location", text)
        self.assertEqual(text, render_markdown(audit_sources({"ok.py": "x = 1\n"})))


if __name__ == "__main__":
    unittest.main()
