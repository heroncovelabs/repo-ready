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


class TestCacheControl(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, PUBLIC, Immutable, No-Cache")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public and cc.immutable and cc.no_cache)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide("max-age=10, s-maxage=100", age_header=50), STORE_FRESH)
        self.assertEqual(
            decide("max-age=10, s-maxage=100", age_header=50, shared=False), REVALIDATE
        )

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("max-age=100, no-store, public"), BYPASS)
        self.assertEqual(decide("max-age=100", "no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100"), BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False), STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(decide("max-age=100, no-cache"), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide(h, age_header=5), STORE_FRESH)
        self.assertEqual(decide(h, age_header=15), SERVE_STALE)
        self.assertEqual(decide(h, age_header=30), REVALIDATE)

    def test_current_age(self) -> None:
        self.assertEqual(current_age(3, 4), 7)
        self.assertEqual(current_age("-1", "x"), 0)

    def test_malformed(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(bad)
            self.assertEqual(cc.malformed, ("max-age",), bad)
            self.assertEqual(cc.errors and len(cc.errors), 1)
            self.assertEqual(decide(bad), REVALIDATE)
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control(",,").errors, ())
        self.assertEqual(decide("s-maxage=-1, max-age=100"), REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=100", "max-age=5", age_header=10), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
