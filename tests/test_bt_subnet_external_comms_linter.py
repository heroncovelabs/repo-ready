import json
import unittest

from repo_ready.bt_subnet_external_comms_linter import (
    DEFAULT_DEPRECATED_MODES,
    CommsFinding,
    CommsLintPolicy,
    lint_external_comms,
    render_findings,
)

# Obvious placeholders: no real person or vendor appears in these fixtures.
NAME = "Placeholder Person"
TERM = "ExampleVendor"


def rules(text: str, policy: CommsLintPolicy | None = None) -> list[str]:
    return [f.rule for f in lint_external_comms({"a.md": text}, policy)]


class TestCleanText(unittest.TestCase):
    def test_approved_announcement_is_clean(self) -> None:
        text = (
            "# Release\n\n"
            "Graded tasks now run on any public repo or private repo.\n"
            "Not Graded runs are unchanged. Write to support@example.com.\n\n"
            "Thanks,\nThe Ormas team\n"
        )
        self.assertEqual(lint_external_comms({"a.md": text}), [])

    def test_ordinary_words_are_not_pricing_leaks(self) -> None:
        text = (
            "We reserve the right to change this. Set a margin of 4px.\n"
            "The markup language is documented. All rights reserved."
        )
        self.assertEqual(rules(text), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(lint_external_comms({}), [])
        self.assertEqual(rules(""), [])


class TestPersonalNames(unittest.TestCase):
    def test_listed_name_ignores_case_and_line_breaks(self) -> None:
        policy = CommsLintPolicy(personal_names=(NAME,))
        for text in (NAME, NAME.upper(), "placeholder\nperson", "Placeholder_Person"):
            with self.subTest(text=text):
                self.assertEqual(rules(f"by {text} today", policy), ["listed-name"])

    def test_listed_name_needs_whole_words(self) -> None:
        policy = CommsLintPolicy(personal_names=("Sample",))
        self.assertEqual(rules("Samples and resample", policy), [])

    def test_foreign_signatures(self) -> None:
        for text in (
            f"Best regards,\n\n{NAME}\n",
            f"Cheers,\r\n**{NAME}**\r\n",
            f"Body.\n\u2014 {NAME}",
            f"-- {NAME}",
            f"Signed by {NAME}",
            f"Author: {NAME}",
        ):
            with self.subTest(text=text):
                self.assertEqual(rules(text), ["signature"])

    def test_team_signature_and_prose_are_accepted(self) -> None:
        for text in (
            "Regards,\n**The Ormas team**",
            "\u2014 The Ormas team.",
            "Signed, The Ormas team",
            "Thanks,\nwe will follow up soon.",
            "- Faster startup\n--verbose prints more",
        ):
            with self.subTest(text=text):
                self.assertEqual(rules(text), [])

    def test_signature_position(self) -> None:
        [finding] = lint_external_comms({"a.md": f"Thanks,\n  {NAME}"})
        self.assertEqual((finding.line, finding.column), (2, 3))

    def test_email_addresses_and_mentions(self) -> None:
        self.assertEqual(rules("Mail someone.sample@example.com"), ["email-address"])
        self.assertEqual(rules("Ping @samplehandle."), ["mention"])

    def test_code_and_package_scopes_are_not_mentions(self) -> None:
        text = "Use `@dataclass` and @scope/package.\n```\n@property\n```\n"
        self.assertEqual(rules(text), [])


class TestBlockedTerms(unittest.TestCase):
    def test_listed_terms_and_plurals(self) -> None:
        policy = CommsLintPolicy(blocked_terms=(TERM, "sample model"))
        self.assertEqual(
            rules(f"{TERM} and sample-models", policy), ["listed-term", "listed-term"]
        )


class TestModesAndTerminology(unittest.TestCase):
    def test_default_retired_modes(self) -> None:
        for mode, replacement in DEFAULT_DEPRECATED_MODES.items():
            with self.subTest(mode=mode):
                [finding] = lint_external_comms({"a.md": f"Try {mode} now"})
                self.assertEqual(finding.category, "deprecated-mode")
                self.assertEqual(finding.message, f'use "{replacement}"')

    def test_custom_modes_replace_defaults(self) -> None:
        policy = CommsLintPolicy(deprecated_modes={"legacy mode": "Graded"})
        self.assertEqual(rules("legacy-mode, verified mode", policy), ["retired-mode"])

    def test_repo_wording(self) -> None:
        self.assertEqual(rules("A public repository"), ["public-repo"])
        self.assertEqual(rules("open-source repos"), ["public-repo"])
        self.assertEqual(rules("Private Repositories"), ["private-repo"])
        self.assertEqual(rules("closed source repo"), ["private-repo"])

    def test_graded_capitalisation(self) -> None:
        self.assertEqual(rules("a graded task"), ["graded-capitalisation"])
        self.assertEqual(rules("GRADED Jobs"), ["graded-capitalisation"])
        self.assertEqual(rules("Graded task, graded A at 90"), [])


class TestPricingLeaks(unittest.TestCase):
    def test_leaks(self) -> None:
        cases = {
            "the private reserve": "private-reserve",
            "reserve_price = 5": "private-reserve",
            "our\nmargin": "margin",
            "a margin of 30%": "margin",
            "a 12.5% margin": "margin",
            "margin_bps": "margin",
            "the take-rate": "take-rate",
            "a 20% markup": "markup",
            "internal pricing": "internal-cost",
            "our cost basis": "internal-cost",
        }
        for text, rule in cases.items():
            with self.subTest(text=text):
                self.assertEqual(rules(text), [rule])

    def test_findings_do_not_repeat_matched_text(self) -> None:
        policy = CommsLintPolicy(personal_names=(NAME,), blocked_terms=(TERM,))
        text = f"{NAME} {TERM} someone@example.com margin of 37%"
        report = render_findings(lint_external_comms({"a.md": text}, policy), "json")
        for secret in (NAME, TERM, "someone@", "37"):
            self.assertNotIn(secret, report)


class TestOutput(unittest.TestCase):
    def test_sorted_and_independent_of_input_order(self) -> None:
        documents = {"b.md": "take rate", "a\\c.md": "x\n take rate"}
        first = lint_external_comms(documents)
        second = lint_external_comms(dict(reversed(list(documents.items()))))
        self.assertEqual(first, second)
        self.assertEqual(
            [(f.path, f.line, f.column) for f in first], [("a/c.md", 2, 2), ("b.md", 1, 1)]
        )

    def test_bytes_with_byte_order_mark(self) -> None:
        [finding] = lint_external_comms({"a.md": b"\xef\xbb\xbftake rate \xff"})
        self.assertEqual((finding.line, finding.column), (1, 1))

    def test_render(self) -> None:
        finding = CommsFinding("a.md", 1, 2, "pricing-leak", "margin", "remove it")
        self.assertEqual(
            render_findings([finding]), "a.md:1:2: [pricing-leak] margin: remove it"
        )
        self.assertEqual(
            json.loads(render_findings([finding], "json")), [finding.to_dict()]
        )
        self.assertEqual(render_findings([]), "external comms lint: no findings")
        self.assertEqual(render_findings([], "json"), "[]")


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self) -> None:
        for call in (
            lambda: lint_external_comms(["a.md"]),  # type: ignore[arg-type]
            lambda: lint_external_comms({1: "x"}),  # type: ignore[dict-item]
            lambda: lint_external_comms({"a.md": 1}),  # type: ignore[dict-item]
            lambda: lint_external_comms({}, {}),  # type: ignore[arg-type]
            lambda: CommsLintPolicy(personal_names=NAME),  # type: ignore[arg-type]
            lambda: CommsLintPolicy(blocked_terms=(1,)),  # type: ignore[arg-type]
            lambda: CommsLintPolicy(deprecated_modes=[]),  # type: ignore[arg-type]
        ):
            with self.assertRaises(TypeError):
                call()

    def test_value_errors(self) -> None:
        for call in (
            lambda: lint_external_comms({"  ": "x"}),
            lambda: CommsLintPolicy(personal_names=(" ",)),
            lambda: CommsLintPolicy(blocked_terms=("-",)),
            lambda: CommsLintPolicy(deprecated_modes={"old mode": ""}),
            lambda: render_findings([], "xml"),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
