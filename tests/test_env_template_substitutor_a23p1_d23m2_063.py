import os
import unittest
from collections import defaultdict
from unittest import mock

from repo_ready.env_template_substitutor_a23p1_d23m2_063 import (
    MissingVariableError,
    TemplateSubstitutionError,
    TemplateSyntaxError,
    substitute,
)


class TestSubstitute(unittest.TestCase):
    def test_replaces_placeholders(self) -> None:
        self.assertEqual(
            substitute("${HOST}:${PORT}/${HOST}", {"HOST": "db", "PORT": "5432"}),
            "db:5432/db",
        )

    def test_text_without_placeholders_is_unchanged(self) -> None:
        for text in ("", "plain", "$HOME $ $$ {X} } $(cmd)", "cost: 5$"):
            with self.subTest(text=text):
                self.assertEqual(substitute(text, {}), text)

    def test_dollar_before_placeholder_is_literal(self) -> None:
        self.assertEqual(substitute("$${A}", {"A": "x"}), "$x")

    def test_present_empty_value_without_default(self) -> None:
        self.assertEqual(substitute("[${A}]", {"A": ""}), "[]")

    def test_default_used_when_unset_or_empty(self) -> None:
        for mapping in ({}, {"A": ""}):
            with self.subTest(mapping=mapping):
                self.assertEqual(substitute("${A:-fallback}", mapping), "fallback")

    def test_value_wins_over_default(self) -> None:
        self.assertEqual(substitute("${A:-fallback}", {"A": "set"}), "set")

    def test_default_is_literal_text(self) -> None:
        self.assertEqual(substitute("${A:-}", {}), "")
        self.assertEqual(substitute("${A:- a:-b $C }", {}), " a:-b $C ")

    def test_default_ends_at_first_closing_brace(self) -> None:
        self.assertEqual(substitute("${A:-x}}", {}), "x}")
        self.assertEqual(substitute("${A:-x}}", {"A": "v"}), "v}")

    def test_inserted_values_are_not_expanded_again(self) -> None:
        mapping = {"A": "${B} ${", "B": "secret"}
        self.assertEqual(substitute("${A}", mapping), "${B} ${")

    def test_names_are_case_sensitive(self) -> None:
        with self.assertRaises(MissingVariableError):
            substitute("${name}", {"NAME": "x"})

    def test_process_environment_is_ignored(self) -> None:
        with mock.patch.dict(os.environ, {"FROM_ENV": "leak"}):
            with self.assertRaises(MissingVariableError):
                substitute("${FROM_ENV}", {})
            self.assertEqual(substitute("${FROM_ENV:-d}", {}), "d")

    def test_reports_all_missing_names_sorted_once(self) -> None:
        with self.assertRaises(MissingVariableError) as ctx:
            substitute("${Z} ${A} ${Z} ${OK:-1} ${SET}", {"SET": "hidden-value"})
        self.assertEqual(ctx.exception.names, ("A", "Z"))
        self.assertEqual(str(ctx.exception), "missing template variables: A, Z")

    def test_default_on_one_use_does_not_cover_another(self) -> None:
        with self.assertRaises(MissingVariableError):
            substitute("${A:-x} ${A}", {})

    def test_defaultdict_cannot_supply_missing_values(self) -> None:
        mapping: defaultdict[str, str] = defaultdict(str)
        with self.assertRaises(MissingVariableError):
            substitute("${A}", mapping)
        self.assertNotIn("A", mapping)

    def test_invalid_placeholders_are_rejected(self) -> None:
        templates = (
            "${",
            "${A",
            "${}",
            "${ A}",
            "${A }",
            "${1A}",
            "${A-B}",
            "${A.B}",
            "${\N{LATIN SMALL LETTER E WITH ACUTE}}",
            "${A-default}",
            "${A:=default}",
            "${A:?message}",
            "${A:+alternate}",
            "${#A}",
            "${A:-unterminated",
            "${A:-two\nlines}",
            "${A:-two\r\nlines}",
            "${A:-${B}}",
        )
        for template in templates:
            with self.subTest(template=template):
                with self.assertRaises(TemplateSyntaxError):
                    substitute(template, {"A": "1", "B": "2"})

    def test_syntax_error_reports_position_without_content(self) -> None:
        with self.assertRaises(TemplateSyntaxError) as ctx:
            substitute("ok\n  ${A:?s3cret}", {})
        self.assertEqual((ctx.exception.line, ctx.exception.column), (2, 3))
        self.assertEqual(str(ctx.exception), "invalid placeholder at line 2, column 3")

    def test_syntax_error_takes_precedence_over_missing(self) -> None:
        with self.assertRaises(TemplateSyntaxError):
            substitute("${MISSING} ${", {})

    def test_errors_share_a_base_class(self) -> None:
        for template in ("${A}", "${"):
            with self.subTest(template=template):
                with self.assertRaises(TemplateSubstitutionError):
                    substitute(template, {})

    def test_non_string_value_is_rejected_without_leaking_it(self) -> None:
        for value in (None, 12345, b"12345"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    substitute("${A:-x}", {"A": value})  # type: ignore[dict-item]
                self.assertEqual(str(ctx.exception), "template variable A must be a string")


if __name__ == "__main__":
    unittest.main()
