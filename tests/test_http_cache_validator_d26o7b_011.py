import unittest

from repo_ready.http_cache_validator_d26o7b_011 import (
    BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH,
    current_age, decide, freshness_lifetime, parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, No-Cache, Immutable, PUBLIC")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)

    def test_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(len(cc.errors), 3)
        self.assertEqual(parse_cache_control(None).errors, [])


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, True), 100)
        self.assertEqual(freshness_lifetime(cc, False), 10)
        self.assertEqual(decide(cc, 50, shared=True), STORE_FRESH)
        self.assertEqual(decide(cc, 50, shared=False), REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, no-cache", 1), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100", 1, shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", 1, shared=False), STORE_FRESH)

    def test_swr(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, 12), SERVE_STALE)
        self.assertEqual(decide(h, 20), REVALIDATE)

    def test_age(self) -> None:
        self.assertEqual(current_age("-3", now=10, response_time=5), 5)
        self.assertEqual(current_age("x"), 0)
        self.assertEqual(current_age("20", now=10, response_time=5), 25)


if __name__ == "__main__":
    unittest.main()
