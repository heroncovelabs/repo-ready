import unittest

from repo_ready.harness_eval_prompt_template_validator import (
    DEFAULT_MAX_LENGTH,
    Finding,
    find_placeholders,
    validate_template,
)


def kinds(result):
    return [f.kind for f in result.findings]


class TestFindPlaceholders(unittest.TestCase):
    def test_order_and_strip(self) -> None:
        self.assertEqual(find_placeholders("{{ a }} x {{b}} {{a}}"), ["a", "b", "a"])

    def test_none(self) -> None:
        self.assertEqual(find_placeholders("plain text"), [])

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            find_placeholders(None)  # type: ignore[arg-type]


class TestValidTemplates(unittest.TestCase):
    def test_clean_template(self) -> None:
        text = "Review the public repo: {{task}}"
        r = validate_template(text, ["task"])
        self.assertTrue(r.ok)
        self.assertEqual(r.findings, ())
        self.assertEqual(r.length, len(text))

    def test_no_placeholders(self) -> None:
        self.assertTrue(validate_template("Graded run for a private repo.").ok)

    def test_exact_max_length(self) -> None:
        self.assertTrue(validate_template("a" * 10, max_length=10).ok)


class TestPlaceholders(unittest.TestCase):
    def test_unresolved(self) -> None:
        r = validate_template("Hello {{who}}")
        self.assertFalse(r.ok)
        self.assertEqual(kinds(r), ["unresolved_placeholder"])
        self.assertEqual(r.findings[0].value, "who")

    def test_duplicate_reported_once(self) -> None:
        self.assertEqual(kinds(validate_template("{{x}} {{x}}")), ["unresolved_placeholder"])

    def test_malformed(self) -> None:
        r = validate_template("{{1bad}} {{}} {{a b}}")
        self.assertEqual(kinds(r), ["malformed_placeholder"] * 3)

    def test_unbalanced(self) -> None:
        self.assertIn("unbalanced_braces", kinds(validate_template("oops {{ open")))
        self.assertIn("unbalanced_braces", kinds(validate_template("close }} oops")))

    def test_single_braces_allowed(self) -> None:
        self.assertTrue(validate_template("json {a: 1}").ok)


class TestForbiddenTerms(unittest.TestCase):
    def test_default_terms_case_insensitive(self) -> None:
        r = validate_template("Mention the Margin here")
        self.assertEqual([(f.kind, f.value) for f in r.findings], [("forbidden_term", "margin")])

    def test_whole_word_only(self) -> None:
        r = validate_template("marginal reserved", forbidden_terms=["margin", "reserve"])
        self.assertTrue(r.ok)

    def test_custom_terms_sorted(self) -> None:
        r = validate_template("zeta alpha", forbidden_terms=["zeta", "alpha"])
        self.assertEqual([f.value for f in r.findings], ["alpha", "zeta"])

    def test_no_terms(self) -> None:
        self.assertTrue(validate_template("margin", forbidden_terms=[]).ok)

    def test_invalid_terms(self) -> None:
        with self.assertRaises(ValueError):
            validate_template("x", forbidden_terms=[" "])
        with self.assertRaises(TypeError):
            validate_template("x", forbidden_terms="margin")
        with self.assertRaises(TypeError):
            validate_template("x", forbidden_terms=[1])  # type: ignore[list-item]


class TestLength(unittest.TestCase):
    def test_too_long(self) -> None:
        r = validate_template("a" * 11, max_length=10)
        self.assertEqual(kinds(r), ["too_long"])
        self.assertEqual(r.length, 11)

    def test_empty(self) -> None:
        self.assertEqual(kinds(validate_template("  \n")), ["empty"])

    def test_default_limit(self) -> None:
        self.assertTrue(validate_template("a" * DEFAULT_MAX_LENGTH).ok)
        self.assertFalse(validate_template("a" * (DEFAULT_MAX_LENGTH + 1)).ok)

    def test_invalid_max_length(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                validate_template("x", max_length=bad)
        for bad in (True, "5", 1.5):
            with self.assertRaises(TypeError):
                validate_template("x", max_length=bad)  # type: ignore[arg-type]


class TestInputsAndDeterminism(unittest.TestCase):
    def test_bad_template_type(self) -> None:
        with self.assertRaises(TypeError):
            validate_template(b"x")  # type: ignore[arg-type]

    def test_bad_allowed_type(self) -> None:
        with self.assertRaises(TypeError):
            validate_template("x", "task")
        with self.assertRaises(TypeError):
            validate_template("x", [1])  # type: ignore[list-item]

    def test_deterministic_and_sorted(self) -> None:
        text = "{{zz}} {{aa}} margin"
        a = validate_template(text)
        self.assertEqual(a, validate_template(text))
        self.assertEqual(
            list(a.findings),
            sorted(a.findings, key=lambda f: (f.kind, f.value)),
        )
        self.assertIsInstance(a.findings[0], Finding)

    def test_multiple_problem_classes(self) -> None:
        r = validate_template("{{who}} margin " + "a" * 20, max_length=10)
        self.assertEqual(kinds(r), ["forbidden_term", "too_long", "unresolved_placeholder"])


if __name__ == "__main__":
    unittest.main()
