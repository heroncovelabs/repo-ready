import unittest

from repo_ready.bic_swift_code_parser import BicError, is_valid_bic, parse_bic


class TestParseBic(unittest.TestCase):
    def test_eleven(self) -> None:
        b = parse_bic("DEUTDEFF500")
        self.assertEqual((b.bank, b.country, b.location, b.branch), ("DEUT", "DE", "FF", "500"))
        self.assertTrue(b.has_branch)
        self.assertFalse(b.is_primary_office)
        self.assertEqual(b.bic8, "DEUTDEFF")
        self.assertEqual(b.bic11, "DEUTDEFF500")

    def test_eight(self) -> None:
        b = parse_bic("DEUTDEFF")
        self.assertEqual(b.branch, "XXX")
        self.assertFalse(b.has_branch)
        self.assertTrue(b.is_primary_office)
        self.assertEqual(b.bic11, "DEUTDEFFXXX")

    def test_alnum_location_and_test(self) -> None:
        b = parse_bic("ABCDUS33XXX")
        self.assertEqual(b.location, "33")
        self.assertFalse(b.is_test)
        self.assertTrue(parse_bic("ABCDUS30").is_test)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_bic("DEUTDEFF"), parse_bic("DEUTDEFF"))

    def test_invalid(self) -> None:
        bad = [
            "", "DEUTDEF", "DEUTDEFF5", "DEUTDEFF50", "DEUTDEFF5000",
            "deutdeff", "DEUTDEFf", " DEUTDEFF", "DEUTDEFF\n", "DEU1DEFF",
            "DEUT1EFF", "DEUTDE-F", "DEUTDEFF5-0", "DEUTDEFF 00",
        ]
        for code in bad:
            with self.subTest(code=code):
                with self.assertRaises(BicError):
                    parse_bic(code)
                self.assertFalse(is_valid_bic(code))

    def test_non_string(self) -> None:
        for v in (None, 123, b"DEUTDEFF"):
            with self.assertRaises(BicError):
                parse_bic(v)  # type: ignore[arg-type]
            self.assertFalse(is_valid_bic(v))

    def test_is_valid(self) -> None:
        self.assertTrue(is_valid_bic("DEUTDEFF"))
        self.assertTrue(is_valid_bic("DEUTDEFFXXX"))


if __name__ == "__main__":
    unittest.main()
