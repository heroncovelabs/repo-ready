import unittest

from repo_ready.http_cache_validator_d25o5_135 import (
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
        self.assertFalse(cc.private or cc.no_store)

    def test_malformed(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=1.5, max-age")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.errors), 4)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertEqual(decide("max-age=oops", 5), REVALIDATE)

    def test_quoted_and_extensions(self) -> None:
        cc = parse_cache_control('max-age="30", ext="a,b", other')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.extensions["ext"], '"a,b"')
        self.assertIn("other", cc.extensions)


class TestDecide(unittest.TestCase):
    def test_smaxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, 50, shared=True), STORE_FRESH)
        self.assertEqual(decide(cc, 50, shared=False), REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, public", 0), BYPASS)
        self.assertEqual(decide("max-age=100", 0, request_cc="no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100", 1, shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", 1), STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100", 1), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, 9), STORE_FRESH)
        self.assertEqual(decide(h, 12), SERVE_STALE)
        self.assertEqual(decide(h, 15), REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=100", 20, request_cc="max-age=10"), REVALIDATE)


class TestAge(unittest.TestCase):
    def test_current_age(self) -> None:
        self.assertEqual(current_age("10", now=130, stored_at=100), 40)
        self.assertEqual(current_age("-3"), 0)
        self.assertEqual(current_age("x"), 0)
        self.assertEqual(current_age(None), 0)


if __name__ == "__main__":
    unittest.main()
