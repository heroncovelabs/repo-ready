import unittest

from repo_ready.http_cache_validator_d26o8b_047 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestCacheValidator(unittest.TestCase):
    def test_case_insensitive_parse(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MaxAge=10, PUBLIC, Immutable")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 10))
        self.assertTrue(cc.public and cc.immutable)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)
        self.assertEqual(decide_action("max-age=100, s-maxage=10", 50), REVALIDATE)
        self.assertEqual(decide_action("max-age=100, s-maxage=10", 50, shared=False), STORE_FRESH)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide_action("no-store, max-age=100", 1), BYPASS)
        self.assertEqual(decide_action("max-age=100", 1, request_header="no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide_action("private, max-age=100", 1), BYPASS)
        self.assertEqual(decide_action("private, max-age=100", 1, shared=False), STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(decide_action("no-cache, max-age=100", 1), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide_action(h, 12), SERVE_STALE)
        self.assertEqual(decide_action(h, 15), REVALIDATE)

    def test_malformed(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age", "max-age=1.5", "s-maxage="):
            cc = parse_cache_control(bad)
            self.assertEqual(len(cc.errors), 1, bad)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
        self.assertEqual(decide_action("max-age=-5", 0), REVALIDATE)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertEqual(parse_cache_control(",,").errors, [])

    def test_current_age(self) -> None:
        self.assertEqual(current_age(110, 100, date=95, age_header=3), 15)
        self.assertEqual(current_age(100, 100, age_header=-1), 0)


if __name__ == "__main__":
    unittest.main()
