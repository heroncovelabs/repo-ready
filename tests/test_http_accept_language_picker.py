import unittest

from repo_ready.http_accept_language_picker import (
    LanguagePreference,
    parse_accept_language,
    pick_locale,
)


class TestParseAcceptLanguage(unittest.TestCase):
    def test_orders_by_weight_then_header_order(self) -> None:
        self.assertEqual(
            parse_accept_language("de;q=0.5, fr, en;q=0.8, it;q=0.5, es"),
            [
                LanguagePreference("fr", 1.0),
                LanguagePreference("es", 1.0),
                LanguagePreference("en", 0.8),
                LanguagePreference("de", 0.5),
                LanguagePreference("it", 0.5),
            ],
        )

    def test_missing_header_is_empty(self) -> None:
        for header in (None, "", "   ", ",,, ,"):
            with self.subTest(header=header):
                self.assertEqual(parse_accept_language(header), [])

    def test_case_and_optional_whitespace(self) -> None:
        self.assertEqual(
            parse_accept_language(" EN-us \t; Q=0.7 ,\tzh-Hant-TW"),
            [LanguagePreference("zh-hant-tw", 1.0), LanguagePreference("en-us", 0.7)],
        )

    def test_accepts_all_weight_forms(self) -> None:
        for text, q in (("0", 0.0), ("0.", 0.0), ("0.001", 0.001), ("1", 1.0), ("1.000", 1.0)):
            with self.subTest(text=text):
                self.assertEqual(parse_accept_language(f"en;q={text}"), [("en", q)])

    def test_skips_malformed_elements(self) -> None:
        bad = (
            "en;q=1.5",
            "en;q=1.001",
            "en;q=-1",
            "en;q=0.1234",
            "en;q=.5",
            "en;q=nan",
            "en;q=",
            "en;q = 0.5",
            "en;level=1",
            "en;q=0.5;q=0.6",
            "en;",
            "en_US",
            "en-",
            "toolongtag",
            "123",
            "*-US",
            "en US",
            "é",
        )
        for element in bad:
            with self.subTest(element=element):
                self.assertEqual(parse_accept_language(f"{element}, fr"), [("fr", 1.0)])

    def test_first_occurrence_of_a_range_wins(self) -> None:
        self.assertEqual(
            parse_accept_language("en;q=0.2, fr;q=0.5, EN;q=0.9"),
            [("fr", 0.5), ("en", 0.2)],
        )

    def test_wildcard_sorts_after_explicit_ranges_of_equal_weight(self) -> None:
        self.assertEqual(
            [preference.tag for preference in parse_accept_language("*, fr, de;q=0.5")],
            ["fr", "*", "de"],
        )


class TestPickLocale(unittest.TestCase):
    def check(self, cases, supported, default=None) -> None:
        for header, expected in cases:
            with self.subTest(header=header):
                self.assertEqual(pick_locale(header, supported, default), expected)

    def test_highest_weight_wins(self) -> None:
        self.check(
            [("en;q=0.5, fr;q=0.9", "fr"), ("fr;q=0.4, en", "en")],
            ["en", "fr"],
        )

    def test_header_order_breaks_weight_ties(self) -> None:
        self.check([("fr, en", "fr"), ("en, fr", "en")], ["en", "fr"])

    def test_default_when_nothing_matches(self) -> None:
        self.check(
            [(None, "en"), ("", "en"), ("ja", "en"), ("garbage!!", "en"), ("fr;q=0", "en")],
            ["fr"],
            default="en",
        )
        self.assertIsNone(pick_locale("ja", ["fr"]))
        self.assertIsNone(pick_locale("fr", []))

    def test_returns_callers_spelling(self) -> None:
        self.assertEqual(pick_locale("PT-br", ["pt_BR"]), "pt_BR")
        self.assertEqual(pick_locale("en", ["en-US", "EN-us"]), "en-US")

    def test_exact_match_beats_prefix_match(self) -> None:
        self.check([("en", "en")], ["en-GB", "en"])

    def test_short_range_selects_first_specific_locale(self) -> None:
        self.assertEqual(pick_locale("en", ["en-US", "en-GB"]), "en-US")
        self.assertEqual(pick_locale("en", ["en-GB", "en-US"]), "en-GB")
        self.assertIsNone(pick_locale("en", ["eng"]))

    def test_specific_range_truncates_to_shorter_locale(self) -> None:
        self.check(
            [("en-US", "en"), ("zh-Hant-TW", "zh-Hant"), ("zh-Hans-CN", "zh")],
            ["zh", "en", "zh-Hant"],
        )

    def test_truncation_drops_singletons(self) -> None:
        self.assertEqual(pick_locale("de-DE-x-private", ["de-DE-x", "de-DE"]), "de-DE")

    def test_truncation_does_not_select_siblings(self) -> None:
        self.check([("en-US", None), ("en-US, fr;q=0.5", "fr")], ["en-GB", "fr"])

    def test_higher_weight_fallback_beats_lower_weight_exact_match(self) -> None:
        self.check([("en-US, fr;q=0.9", "en")], ["fr", "en"])

    def test_most_specific_range_sets_the_weight(self) -> None:
        self.check(
            [("en, en-GB;q=0.1, fr;q=0.5", "fr"), ("en, en-GB;q=0.1", "en-GB")],
            ["en-GB", "fr"],
        )

    def test_zero_weight_excludes_locale(self) -> None:
        self.check(
            [
                ("en, en-US;q=0", "en-GB"),
                ("en;q=0, en-GB", "en-GB"),
                ("en;q=0, en-AU", None),
                ("en-AU, en;q=0", None),
                ("*, en;q=0", "fr"),
            ],
            ["en-US", "en-GB", "fr"],
        )

    def test_zero_weight_on_subtag_does_not_exclude_parent(self) -> None:
        self.check([("en-US;q=0, en-AU", "en")], ["en"])

    def test_wildcard(self) -> None:
        self.check(
            [
                ("*", "de"),
                ("*, fr", "fr"),
                ("ja, *;q=0.1", "de"),
                ("de;q=0, *", "fr"),
                ("*;q=0.9, de;q=0.1", "fr"),
                ("*;q=0", None),
                ("*;q=0, fr;q=0.1", "fr"),
            ],
            ["de", "fr"],
        )

    def test_default_is_not_filtered(self) -> None:
        self.assertEqual(pick_locale("*;q=0", ["en"], default="en"), "en")

    def test_accepts_one_shot_iterables_and_is_deterministic(self) -> None:
        self.assertEqual(pick_locale("en", (tag for tag in ["en-IE", "en-NZ"])), "en-IE")
        results = {pick_locale("da, en;q=0.8", ["en-US", "en-GB"]) for _ in range(20)}
        self.assertEqual(results, {"en-US"})

    def test_rejects_string_as_supported(self) -> None:
        with self.assertRaises(TypeError):
            pick_locale("en", "en")

    def test_rejects_invalid_supported_locales(self) -> None:
        for locale in ("", "*", "en US", "en.UTF-8", None, 7):
            with self.subTest(locale=locale):
                with self.assertRaises(ValueError):
                    pick_locale("en", ["en", locale])


if __name__ == "__main__":
    unittest.main()
