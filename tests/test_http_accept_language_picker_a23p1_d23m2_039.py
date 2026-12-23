"""Tests for the Accept-Language parser and locale picker."""

import unittest

from repo_ready.http_accept_language_picker_a23p1_d23m2_039 import (
    AcceptLanguageError,
    LanguagePreference,
    parse_accept_language,
    select_locale,
)


class TestParseAcceptLanguage(unittest.TestCase):
    def test_orders_by_quality_then_header_position(self) -> None:
        parsed = parse_accept_language("de;q=0.5, fr, en;q=0.8, it;q=0.8, *;q=0.1")
        self.assertEqual(
            [(p.language_range, p.quality) for p in parsed],
            [("fr", 1.0), ("en", 0.8), ("it", 0.8), ("de", 0.5), ("*", 0.1)],
        )

    def test_accepts_optional_whitespace_and_uppercase_q(self) -> None:
        self.assertEqual(
            parse_accept_language("\ten-US \t; \tQ=0.7 "),
            [LanguagePreference("en-US", 0.7)],
        )

    def test_accepts_every_qvalue_form(self) -> None:
        cases = {"0": 0.0, "0.": 0.0, "0.001": 0.001, "1": 1.0, "1.": 1.0, "1.000": 1.0}
        for text, expected in cases.items():
            with self.subTest(q=text):
                self.assertEqual(parse_accept_language(f"en;q={text}")[0].quality, expected)

    def test_blank_header_and_empty_elements(self) -> None:
        for header in ("", "  ", ",", " , ,"):
            with self.subTest(header=header):
                self.assertEqual(parse_accept_language(header), [])
        self.assertEqual(len(parse_accept_language(",en,,fr,")), 2)

    def test_first_duplicate_wins_case_insensitively(self) -> None:
        self.assertEqual(
            parse_accept_language("en-US;q=0.2, EN-us;q=0.9"),
            [LanguagePreference("en-US", 0.2)],
        )

    def test_rejects_malformed_elements(self) -> None:
        headers = (
            "en;q=1.1",
            "en;q=1.001",
            "en;q=0.1234",
            "en;q=-1",
            "en;q=.5",
            "en;q=",
            "en;q =0.5",
            "en;level=1",
            "en;q=0.5;q=0.4",
            "en;",
            "en_US",
            "en-",
            "en-*",
            "toolonglanguage",
            "123",
            "en fr",
            "en\n",
            "fr, ??",
            "\u00e9n",
            "en;q=\u0660",
        )
        for header in headers:
            with self.subTest(header=header):
                with self.assertRaises(AcceptLanguageError):
                    parse_accept_language(header)

    def test_rejects_non_string_header(self) -> None:
        for header in (None, b"en", 1):
            with self.subTest(header=header):
                with self.assertRaises(TypeError):
                    parse_accept_language(header)


class TestSelectLocale(unittest.TestCase):
    def check(self, header: str, supported: list[str], expected: str | None) -> None:
        with self.subTest(header=header, supported=supported):
            self.assertEqual(select_locale(header, supported), expected)

    def test_highest_quality_wins(self) -> None:
        self.check("fr;q=0.4, de;q=0.9", ["fr", "de"], "de")

    def test_matching_ignores_case_and_keeps_supported_spelling(self) -> None:
        self.check("PT-br", ["en", "pt-BR"], "pt-BR")

    def test_equal_quality_uses_header_order(self) -> None:
        self.check("de, fr", ["fr", "de"], "de")

    def test_range_covers_more_specific_locales_in_supported_order(self) -> None:
        self.check("en", ["en-GB", "en-US"], "en-GB")
        self.check("en", ["en-US", "en-GB"], "en-US")

    def test_exact_match_beats_prefix_match(self) -> None:
        self.check("en", ["en-GB", "en"], "en")

    def test_prefix_respects_subtag_boundaries(self) -> None:
        self.check("en", ["eno"], None)

    def test_specific_range_falls_back_to_shorter_locale(self) -> None:
        self.check("zh-Hant-TW", ["en", "zh"], "zh")
        self.check("en-US, fr", ["fr", "en"], "en")

    def test_fallback_uses_best_extending_range(self) -> None:
        self.check("en-GB;q=0.2, fr;q=0.5, en-US;q=0.9", ["fr", "en"], "en")

    def test_sibling_regions_do_not_match(self) -> None:
        self.check("en-US", ["en-GB"], None)

    def test_longest_prefix_supplies_quality(self) -> None:
        self.check("zh;q=0.9, zh-Hant;q=0.1, fr;q=0.5", ["zh-Hant-TW", "fr"], "fr")

    def test_zero_quality_excludes_locale_and_its_subtags(self) -> None:
        self.check("en;q=0, *", ["en", "en-US", "fr"], "fr")
        self.check("en;q=0, en-US", ["en"], None)

    def test_zero_quality_does_not_exclude_shorter_locale(self) -> None:
        self.check("en-US;q=0, *;q=0.5", ["en-US", "en"], "en")
        self.check("en-US;q=0", ["en"], None)

    def test_wildcard(self) -> None:
        self.check("*", ["de", "fr"], "de")
        self.check("fr;q=0.9, *;q=0.5", ["de", "fr"], "fr")
        self.check("fr;q=0.2, *;q=0.5", ["fr", "de"], "de")
        self.check("*;q=0", ["de"], None)

    def test_default_applies_when_nothing_is_acceptable(self) -> None:
        for header in (None, "", "ja", "en;q=0"):
            with self.subTest(header=header):
                self.assertEqual(select_locale(header, ["de", "en"], default="EN"), "en")
                self.assertIsNone(select_locale(header, ["de", "en"]))

    def test_accepts_one_shot_iterable(self) -> None:
        self.assertEqual(select_locale("fr", iter(["en", "fr"])), "fr")

    def test_invalid_supported(self) -> None:
        for supported in ([], ["*"], ["en_US"], [""]):
            with self.subTest(supported=supported):
                with self.assertRaises(ValueError):
                    select_locale("en", supported)
        for supported in ("en", b"en", [None]):
            with self.subTest(supported=supported):
                with self.assertRaises(TypeError):
                    select_locale("en", supported)

    def test_invalid_default(self) -> None:
        with self.assertRaises(ValueError):
            select_locale("en", ["en"], default="fr")
        with self.assertRaises(TypeError):
            select_locale("en", ["en"], default=1)

    def test_malformed_header_raises_instead_of_using_default(self) -> None:
        with self.assertRaises(AcceptLanguageError):
            select_locale("en;q=2", ["en"], default="en")


if __name__ == "__main__":
    unittest.main()
