import unittest

from repo_ready.http_cache_validator_d26o8a_059 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestCacheControl(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, Public, IMMUTABLE, No-Cache")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.public and cc.immutable and cc.no_cache)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self) -> None:
        cc = parse_cache_control("max-age=100, no-store, stale-while-revalidate=50")
        self.assertEqual(decide(cc, 1), BYPASS)
        self.assertEqual(decide(parse_cache_control("max-age=9"), 1, request_cc=parse_cache_control("no-store")), BYPASS)

    def test_private_shared_vs_private_cache(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, 1, shared=True), BYPASS)
        self.assertEqual(decide(cc, 1, shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(cc, 5), STORE_FRESH)
        self.assertEqual(decide(cc, 12), SERVE_STALE)
        self.assertEqual(decide(cc, 15), REVALIDATE)
        mr = parse_cache_control("max-age=10, stale-while-revalidate=5, must-revalidate")
        self.assertEqual(decide(mr, 12), REVALIDATE)

    def test_no_cache_and_request_max_age(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=9"), 1), REVALIDATE)
        self.assertEqual(
            decide(parse_cache_control("max-age=100"), 50, request_cc=parse_cache_control("max-age=10")),
            REVALIDATE,
        )

    def test_malformed(self) -> None:
        for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5", ",,=,"):
            cc = parse_cache_control(h)
            self.assertIsNone(cc.max_age)
            self.assertTrue(cc.errors, h)
            self.assertEqual(decide(cc, 0), REVALIDATE)
        self.assertEqual(parse_cache_control(None).max_age, None)
        bad = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(bad, shared=True), 0)
        self.assertEqual(freshness_lifetime(bad, shared=False), 60)

    def test_current_age(self) -> None:
        self.assertEqual(current_age(110, 100, date_value=90, age_value=3), 20)
        self.assertEqual(current_age(100, 100, age_value=7, request_time=98), 9)


if __name__ == "__main__":
    unittest.main()
