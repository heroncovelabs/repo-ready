import unittest
from dataclasses import FrozenInstanceError

from repo_ready.http_accept_language_picker_a23p1 import (
    LanguageRange,
    parse_accept_language,
    select_locale,
)


class TestParseAcceptLanguage(unittest.TestCase):
    def test_parses_tags_with_weights_in_header_order(self) -> None:
        ranges = parse_accept_language("fr-CH, fr;q=0.9, en;q=0.8, *;q=0.5")
        self.assertEqual(
            ranges,
            [
                LanguageRange(tag="fr-ch", quality=1.0, position=0),
                LanguageRange(tag="fr", quality=0.9, position=1),
                LanguageRange(tag="en", quality=0.8, position=2),
                LanguageRange(tag="*", quality=0.5, position=3),
            ],
        )

    def test_default_quality_is_one(self) -> None:
        (only,) = parse_accept_language("de")
        self.assertEqual(only.quality, 1.0)

    def test_tags_are_lowercased_and_stripped(self) -> None:
        (only,) = parse_accept_language("  EN-us ;Q=0.25 ")
        self.assertEqual(only, LanguageRange(tag="en-us", quality=0.25, position=0))

    def test_q_boundaries(self) -> None:
        ranges = parse_accept_language("a;q=0, b;q=1, c;q=1.000, d;q=0.001, e;q=0.")
        self.assertEqual([r.quality for r in ranges], [0.0, 1.0, 1.0, 0.001, 0.0])

    def test_empty_elements_are_skipped_and_positions_are_dense(self) -> None:
        ranges = parse_accept_language(" , en,, fr;q=0.5 ,")
        self.assertEqual([r.tag for r in ranges], ["en", "fr"])
        self.assertEqual([r.position for r in ranges], [0, 1])

    def test_blank_header_yields_no_ranges(self) -> None:
        self.assertEqual(parse_accept_language(""), [])
        self.assertEqual(parse_accept_language("   "), [])
        self.assertEqual(parse_accept_language(" , "), [])

    def test_range_is_frozen(self) -> None:
        (only,) = parse_accept_language("en")
        with self.assertRaises(FrozenInstanceError):
            only.quality = 0.1  # type: ignore[misc]

    def test_rejects_non_string_header(self) -> None:
        for bad in (None, 5, ["en"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_accept_language(bad)  # type: ignore[arg-type]

    def test_rejects_out_of_range_q(self) -> None:
        for bad in ("en;q=1.5", "en;q=-0.1", "en;q=2", "en;q=1.001"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_accept_language(bad)

    def test_rejects_malformed_q(self) -> None:
        for bad in ("en;q=abc", "en;q=0.1234", "en;q=", "en;q=0x5", "en;q=+1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_accept_language(bad)

    def test_rejects_unknown_or_repeated_parameters(self) -> None:
        for bad in ("en;level=1", "en;q", "en;q=0.5;q=0.6", "en;q=0.5;level=1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_accept_language(bad)

    def test_rejects_malformed_tags(self) -> None:
        for bad in ("e_n", "123", "-en", "en-", "en--us", "toolongtagxx", "en us", "en-us-verylongsubtag"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_accept_language(bad)


class TestSelectLocale(unittest.TestCase):
    def test_picks_highest_weighted_supported_locale(self) -> None:
        self.assertEqual(
            select_locale("fr-CH, fr;q=0.9, en;q=0.8, *;q=0.5", ["en-US", "fr"]),
            "fr",
        )

    def test_higher_q_beats_header_order(self) -> None:
        self.assertEqual(select_locale("en;q=0.4, de;q=0.9", ["en", "de"]), "de")

    def test_prefix_match_applies_to_regional_locale(self) -> None:
        self.assertEqual(select_locale("en", ["fr", "en-US"]), "en-US")

    def test_most_specific_range_sets_locale_weight(self) -> None:
        # en-GB exact range has q 0.3; en-US only matches the prefix en with q 0.5.
        self.assertEqual(select_locale("en;q=0.5, en-GB;q=0.3", ["en-GB", "en-US"]), "en-US")
        self.assertEqual(select_locale("en;q=0.3, en-GB;q=0.9", ["en-GB", "en-US"]), "en-GB")

    def test_exact_match_preferred_over_wildcard_of_same_weight(self) -> None:
        self.assertEqual(select_locale("*;q=0.8, de;q=0.8", ["en", "de"]), "de")

    def test_wildcard_matches_when_nothing_else_does(self) -> None:
        self.assertEqual(select_locale("*", ["de", "fr"]), "de")
        self.assertEqual(select_locale("fr;q=0.2, *;q=0.8", ["en", "fr"]), "en")

    def test_zero_quality_excludes_locale(self) -> None:
        self.assertEqual(select_locale("en;q=0, fr", ["en", "fr"]), "fr")
        self.assertEqual(select_locale("*;q=0", ["en"], default="xx"), "xx")

    def test_zero_prefix_overrides_wildcard(self) -> None:
        self.assertEqual(select_locale("en-US;q=0, *;q=0.5", ["en-US", "en-GB"]), "en-GB")

    def test_prefix_does_not_match_partial_subtag(self) -> None:
        self.assertIsNone(select_locale("en", ["eng-US"]))

    def test_case_insensitive_matching_returns_supported_spelling(self) -> None:
        self.assertEqual(select_locale("EN-us", ["en-US"]), "en-US")
        self.assertEqual(select_locale("de-DE", ["DE-de", "fr"]), "DE-de")

    def test_tie_broken_by_header_position(self) -> None:
        self.assertEqual(select_locale("de;q=0.5, fr;q=0.5", ["fr", "de"]), "de")
        self.assertEqual(select_locale("fr;q=0.5, de;q=0.5", ["fr", "de"]), "fr")

    def test_tie_broken_by_supported_order_for_same_range(self) -> None:
        self.assertEqual(select_locale("en", ["en-GB", "en-US"]), "en-GB")
        self.assertEqual(select_locale("en", ["en-US", "en-GB"]), "en-US")

    def test_duplicate_supported_locales_are_collapsed(self) -> None:
        self.assertEqual(select_locale("fr", ["EN", "fr", "FR"]), "fr")
        self.assertEqual(select_locale("zz;q=1, en", ["en", "EN"]), "en")

    def test_no_match_returns_default(self) -> None:
        self.assertIsNone(select_locale("ja", ["en", "fr"]))
        self.assertEqual(select_locale("ja", ["en", "fr"], default="en"), "en")

    def test_empty_header_returns_default(self) -> None:
        self.assertIsNone(select_locale("", ["en"]))
        self.assertEqual(select_locale("  ", ["en"], default="en"), "en")

    def test_deterministic_across_calls(self) -> None:
        first = select_locale("de;q=0.5, fr;q=0.5, en;q=0.2", ["en", "fr", "de"])
        second = select_locale("de;q=0.5, fr;q=0.5, en;q=0.2", ["en", "fr", "de"])
        self.assertEqual(first, "de")
        self.assertEqual(first, second)

    def test_accepts_generator_of_supported_locales(self) -> None:
        self.assertEqual(select_locale("fr", (x for x in ["en", "fr"])), "fr")

    def test_rejects_empty_supported_list(self) -> None:
        with self.assertRaises(ValueError):
            select_locale("en", [])

    def test_rejects_invalid_supported_locales(self) -> None:
        for bad in ("*", "en_US", "", 3, "e n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_locale("en", [bad])  # type: ignore[list-item]

    def test_rejects_malformed_header(self) -> None:
        with self.assertRaises(ValueError):
            select_locale("en;q=2", ["en"])
        with self.assertRaises(ValueError):
            select_locale(None, ["en"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
