import unittest

from repo_ready.http_accept_language_picker_m23p1 import (
    AcceptLanguageError,
    LanguageRange,
    parse_accept_language,
    pick_locale,
)


class TestParse(unittest.TestCase):
    def test_sorted_by_q_then_order(self) -> None:
        self.assertEqual(
            parse_accept_language("fr;q=0.5, en-US, de;q=0.5, es;q=0.9"),
            [
                LanguageRange("en-us", 1.0),
                LanguageRange("es", 0.9),
                LanguageRange("fr", 0.5),
                LanguageRange("de", 0.5),
            ],
        )

    def test_duplicates_and_spacing(self) -> None:
        self.assertEqual(
            parse_accept_language("en;q=0.2 , EN ; Q=0.8"),
            [LanguageRange("en", 0.8)],
        )

    def test_wildcard_and_q_forms(self) -> None:
        r = parse_accept_language("*;q=0, en;q=1.000, fr;q=0.")
        self.assertEqual([x.q for x in r], [1.0, 0.0, 0.0])

    def test_invalid(self) -> None:
        for bad in [
            "", "   ", "en,", ",en", "en,,fr", "en;q=1.5", "en;q=-1",
            "en;q=abc", "en;q=0.1234", "en;level=1", "en;q", "e n",
            "en_US", "toolongtag1", "en;q=1;x=2", "-en", "en-", "1en",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(AcceptLanguageError):
                    parse_accept_language(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(AcceptLanguageError):
            parse_accept_language(None)  # type: ignore[arg-type]


class TestPick(unittest.TestCase):
    SUP = ["en-US", "fr", "de-DE", "de"]

    def test_exact_case_insensitive(self) -> None:
        self.assertEqual(pick_locale("EN-us", self.SUP), "en-US")

    def test_q_priority(self) -> None:
        self.assertEqual(pick_locale("fr;q=0.4, de;q=0.9", self.SUP), "de")

    def test_prefix_extension(self) -> None:
        self.assertEqual(pick_locale("en", self.SUP), "en-US")

    def test_truncation(self) -> None:
        self.assertEqual(pick_locale("fr-CA", self.SUP), "fr")

    def test_wildcard(self) -> None:
        self.assertEqual(pick_locale("ja, *;q=0.1", self.SUP), "en-US")

    def test_q_zero_excludes(self) -> None:
        self.assertEqual(pick_locale("fr;q=0, *", self.SUP), "en-US")
        self.assertEqual(pick_locale("en-US;q=0, en", self.SUP), None)
        self.assertEqual(pick_locale("fr;q=0", self.SUP, "x"), "x")

    def test_default_and_none(self) -> None:
        self.assertIsNone(pick_locale("ja", self.SUP))
        self.assertEqual(pick_locale("ja", self.SUP, "en-US"), "en-US")
        self.assertIsNone(pick_locale("en", []))

    def test_deterministic(self) -> None:
        a = pick_locale("de, fr", self.SUP)
        self.assertEqual(a, pick_locale("de, fr", self.SUP))
        self.assertEqual(a, "de")

    def test_errors(self) -> None:
        with self.assertRaises(AcceptLanguageError):
            pick_locale("en", "en")  # type: ignore[arg-type]
        with self.assertRaises(AcceptLanguageError):
            pick_locale("en", ["bad tag"])
        with self.assertRaises(AcceptLanguageError):
            pick_locale("en", ["*"])
        with self.assertRaises(AcceptLanguageError):
            pick_locale("en", [1])  # type: ignore[list-item]
        with self.assertRaises(AcceptLanguageError):
            pick_locale("", self.SUP)


if __name__ == "__main__":
    unittest.main()
