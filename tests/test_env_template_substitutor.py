import os
import unittest
from collections import defaultdict
from unittest import mock

from repo_ready.env_template_substitutor import (
    MissingVariableError,
    TemplateSubstitutionError,
    TemplateSyntaxError,
    substitute,
)


class TestSubstitute(unittest.TestCase):
    def test_replaces_placeholders(self) -> None:
        self.assertEqual(
            substitute("url=${HOST}:${PORT}/${HOST}\n", {"HOST": "db", "PORT": "5432"}),
            "url=db:5432/db\n",
        )

    def test_text_without_placeholders_is_unchanged(self) -> None:
        for template in ("", "plain", "$HOME costs $5 $", "$(cmd) {X} }", "$$"):
            with self.subTest(template=template):
                self.assertEqual(substitute(template, {}), template)

    def test_dollar_before_placeholder_is_literal(self) -> None:
        self.assertEqual(substitute("$${A}", {"A": "1"}), "$1")

    def test_empty_value_is_a_value(self) -> None:
        self.assertEqual(substitute("[${A}]", {"A": ""}), "[]")

    def test_default_applies_when_missing_or_empty(self) -> None:
        for variables in ({}, {"A": ""}):
            with self.subTest(variables=variables):
                self.assertEqual(substitute("${A:-fallback}", variables), "fallback")

    def test_value_overrides_default(self) -> None:
        self.assertEqual(substitute("${A:-fallback}", {"A": "set"}), "set")

    def test_default_is_literal_text(self) -> None:
        cases = {
            "${A:-}": "",
            "${A:- a b }": " a b ",
            "${A:-http://x:80/?q=1}": "http://x:80/?q=1",
            "${A:--1}": "-1",
            "${A:-$B}": "$B",
            "${A:-{x}}": "{x}",  # the first "}" closes the placeholder
        }
        for template, expected in cases.items():
            with self.subTest(template=template):
                self.assertEqual(substitute(template, {"B": "no"}), expected)

    def test_values_are_not_expanded_again(self) -> None:
        self.assertEqual(
            substitute(r"${A} ${C}", {"A": "${B}", "B": "no", "C": r"\1 \g<0>"}),
            r"${B} \1 \g<0>",
        )

    def test_process_environment_is_ignored(self) -> None:
        with mock.patch.dict(os.environ, {"A": "from-environ"}):
            self.assertEqual(substitute("${A:-default}", {}), "default")
            with self.assertRaises(MissingVariableError):
                substitute("${A}", {})

    def test_mapping_default_factory_does_not_hide_missing(self) -> None:
        variables: defaultdict[str, str] = defaultdict(str)
        with self.assertRaises(MissingVariableError):
            substitute("${A}", variables)
        self.assertNotIn("A", variables)

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(MissingVariableError):
            substitute("${name}", {"NAME": "x"})


class TestMissingVariables(unittest.TestCase):
    def test_reports_all_names_sorted_and_unique(self) -> None:
        with self.assertRaises(MissingVariableError) as caught:
            substitute("${Z} ${A} ${Z} ${OK} ${D:-x}", {"OK": "1"})
        self.assertEqual(caught.exception.names, ("A", "Z"))
        self.assertEqual(str(caught.exception), "missing template variables: A, Z")
        self.assertIsInstance(caught.exception, TemplateSubstitutionError)

    def test_default_does_not_satisfy_a_bare_reference(self) -> None:
        with self.assertRaises(MissingVariableError) as caught:
            substitute("${A:-x} ${A}", {})
        self.assertEqual(caught.exception.names, ("A",))

    def test_message_does_not_leak_values_or_defaults(self) -> None:
        with self.assertRaises(MissingVariableError) as caught:
            substitute("${TOKEN} ${B:-hidden-default} ${C}", {"TOKEN": "hidden-value"})
        self.assertNotIn("hidden", str(caught.exception))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_placeholders_fail_closed(self) -> None:
        templates = (
            "${",
            "${}",
            "${A",
            "${A:-x",
            "${1A}",
            "${A B}",
            "${ A }",
            "${A-x}",
            "${A:=x}",
            "${A:?x}",
            "${A:+x}",
            "${#A}",
            "${\u00e9}",
            "${A\n}",
            "${A:-x\ny}",
            "${A:-x\r\n}",
            "${A:-${B}}",
        )
        for template in templates:
            with self.subTest(template=template):
                with self.assertRaises(TemplateSyntaxError):
                    substitute(template, {"A": "1", "B": "2"})

    def test_reports_line_and_column(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as caught:
            substitute("ok=${A}\n  bad=${A-secret}\n", {"A": "1"})
        self.assertEqual((caught.exception.line, caught.exception.column), (2, 7))
        self.assertEqual(str(caught.exception), "invalid placeholder at line 2, column 7")

    def test_syntax_error_takes_precedence_over_missing(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            substitute("${MISSING} ${", {})


class TestValueTypes(unittest.TestCase):
    def test_non_string_value_is_rejected(self) -> None:
        for value in (None, 1, b"x"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "template variable A must be a str"):
                    substitute("${A:-x}", {"A": value})

    def test_unreferenced_values_are_not_checked(self) -> None:
        self.assertEqual(substitute("${A}", {"A": "1", "B": None}), "1")


if __name__ == "__main__":
    unittest.main()
