import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestCacheValidator(unittest.TestCase):
    def test_parse_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, NO-CACHE, Immutable, PUBLIC")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("max-age=100, no-store", 0), BYPASS)
        self.assertEqual(decide("max-age=100", 0, "no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100", 1, shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", 1, shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, 9), STORE_FRESH)
        self.assertEqual(decide(h, 12), SERVE_STALE)
        self.assertEqual(decide(h, 15), REVALIDATE)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("max-age=100, no-cache", 1), REVALIDATE)

    def test_malformed(self) -> None:
        for bad in ("max-age=-1", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.valid)
            self.assertEqual(decide(bad, 0), REVALIDATE)
        cc = parse_cache_control("s-maxage=x, max-age=100")
        self.assertEqual(freshness_lifetime(cc, True), 0)
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-3", 11), REVALIDATE)
        self.assertFalse(parse_cache_control(None).errors)

    def test_current_age(self) -> None:
        self.assertEqual(current_age(5, 3, 10), 15)
        with self.assertRaises(ValueError):
            current_age(-1)
        with self.assertRaises(ValueError):
            decide("max-age=1", -1)


if __name__ == "__main__":
    unittest.main()
