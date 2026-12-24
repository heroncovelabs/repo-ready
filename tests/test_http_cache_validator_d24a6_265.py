import unittest

from repo_ready.http_cache_validator_d24a6_265 import (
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
        cc = parse_cache_control("Max-Age=60, S-MaxAge=10, NO-Cache, Public, IMMUTABLE")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 10))
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)

    def test_malformed_ignored(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=, max-age")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(len(cc.errors), 4)

    def test_none_and_garbage(self) -> None:
        self.assertEqual(parse_cache_control(None).errors, [])
        parse_cache_control(',,, = ="')

    def test_quoted_value(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        h = "max-age=10, s-maxage=100"
        self.assertEqual(decide(h, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(h, shared=False, age=50).action, REVALIDATE)
        self.assertEqual(freshness_lifetime(parse_cache_control(h), True), 100)

    def test_no_store_precedence(self) -> None:
        d = decide("no-store, max-age=100, immutable", age=1)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(decide("max-age=100", "no-store").action, BYPASS)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100", age=1).action, REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, age=12).action, SERVE_STALE)
        self.assertEqual(decide(h, age=16).action, REVALIDATE)

    def test_must_revalidate_beats_swr(self) -> None:
        h = "max-age=10, stale-while-revalidate=5, must-revalidate"
        self.assertEqual(decide(h, age=12).action, REVALIDATE)

    def test_private_in_shared(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_request_directives(self) -> None:
        self.assertEqual(decide("max-age=100", "max-age=5", age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=100", "min-fresh=60", age=50).action, REVALIDATE)
        self.assertEqual(decide("max-age=10", "max-stale=5", age=12).action, SERVE_STALE)
        self.assertEqual(decide("max-age=10", "max-stale", age=999).action, SERVE_STALE)
        self.assertEqual(decide("max-age=10", "max-stale=1", age=12).action, REVALIDATE)

    def test_malformed_does_not_crash(self) -> None:
        d = decide("max-age=-1, s-maxage=x", age=0)
        self.assertEqual(d.lifetime, 0)
        self.assertEqual(d.action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        self.assertEqual(decide("", age=1, expires_in=10).action, STORE_FRESH)


class TestAge(unittest.TestCase):
    def test_age(self) -> None:
        self.assertEqual(current_age("5", now=110, stored_at=100), 15)
        self.assertEqual(current_age("-5", now=110, stored_at=100), 10)
        self.assertEqual(current_age("x", now=100, stored_at=100), 0)
        self.assertEqual(current_age(None), 0)


if __name__ == "__main__":
    unittest.main()
