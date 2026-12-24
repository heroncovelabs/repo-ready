import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, Public, IMMUTABLE, No-Cache")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.public and cc.immutable and cc.no_cache)

    def test_quoted_and_list(self) -> None:
        cc = parse_cache_control('private="a, b", s-maxage="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.s_maxage, 30)

    def test_malformed(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "s-maxage=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
            self.assertTrue(cc.errors, bad)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertTrue(parse_cache_control(5).errors)  # type: ignore[arg-type]
        self.assertEqual(parse_cache_control(",, =x").errors, ["empty directive name"])


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide("max-age=10, s-maxage=100", 50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", 50, shared=False).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("max-age=100, no-store, public", 0).action, BYPASS)
        self.assertEqual(decide("max-age=100", 0, request="no-store").action, BYPASS)

    def test_no_cache_and_private(self) -> None:
        self.assertEqual(decide("max-age=100, no-cache", 1).action, REVALIDATE)
        self.assertEqual(decide("private, max-age=100", 1, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=100", 1, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, 9).action, STORE_FRESH)
        self.assertEqual(decide(h, 12).action, SERVE_STALE)
        self.assertEqual(decide(h, 15).action, SERVE_STALE)
        self.assertEqual(decide(h, 16).action, REVALIDATE)
        self.assertEqual(decide(h + ", must-revalidate", 12).action, REVALIDATE)

    def test_immutable_and_malformed(self) -> None:
        self.assertEqual(decide("max-age=10, immutable", 10, request="max-age=0").action, REVALIDATE)
        self.assertEqual(decide("max-age=10, immutable", 10).action, STORE_FRESH)
        self.assertEqual(decide("max-age=-1", 0).action, REVALIDATE)
        self.assertEqual(decide("max-age=abc", "x").action, REVALIDATE)  # type: ignore[arg-type]

    def test_current_age(self) -> None:
        self.assertEqual(current_age("10", now=105, response_time=100), 15)
        self.assertEqual(current_age("-3", now=100, response_time=100), 0)
        self.assertEqual(current_age("abc", now=100, response_time=100), 0)
        self.assertEqual(current_age(None, now=110, response_time=100, date_value=90), 20)


if __name__ == "__main__":
    unittest.main()
