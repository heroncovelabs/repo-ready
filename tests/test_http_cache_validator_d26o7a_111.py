import unittest

from repo_ready.http_cache_validator_d26o7a_111 import (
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
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, PUBLIC, Immutable, No-Cache")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.public and cc.immutable and cc.no_cache)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self) -> None:
        cc = parse_cache_control("max-age=100, no-store, no-cache")
        self.assertEqual(decide_action(cc, 1, 100), BYPASS)

    def test_private_shared(self) -> None:
        cc = parse_cache_control("private, max-age=100")
        self.assertEqual(decide_action(cc, 1, 100, shared=True), BYPASS)
        self.assertEqual(decide_action(cc, 1, 100, shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide_action(cc, 12, 10), SERVE_STALE)
        self.assertEqual(decide_action(cc, 16, 10), REVALIDATE)

    def test_request_max_age(self) -> None:
        cc = parse_cache_control("max-age=100")
        req = parse_cache_control("max-age=5")
        self.assertEqual(decide_action(cc, 10, 100, request=req), REVALIDATE)

    def test_malformed(self) -> None:
        for h in ("max-age=-1", "max-age=abc", "s-maxage=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(h)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
            self.assertTrue(cc.errors)
        self.assertEqual(parse_cache_control(None).errors, ())
        self.assertEqual(parse_cache_control(",,").errors, ())

    def test_current_age(self) -> None:
        self.assertEqual(current_age("10", 100, 100, 101, 111), 21)
        self.assertEqual(current_age("-3", 100, 100, 100, 105), 5)
        self.assertEqual(current_age(None, 90, 100, 100, 100), 10)


if __name__ == "__main__":
    unittest.main()
