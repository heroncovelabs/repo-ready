import unittest

from repo_ready.http_cache_validator_d26o7a_135 import (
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
        cc = parse_cache_control("MAX-AGE=60, S-MaxAge=120, No-Cache, PUBLIC, Immutable")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 120))
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)

    def test_malformed(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertEqual(len(cc.errors), 1)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertIsNone(parse_cache_control(",,, =").max_age)

    def test_quoted_extension(self) -> None:
        cc = parse_cache_control('foo="a,b", max-age=5')
        self.assertEqual(cc.extensions["foo"], "a,b")
        self.assertEqual(cc.max_age, 5)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        h = "max-age=10, s-maxage=100"
        self.assertEqual(freshness_lifetime(h, shared=True), 100)
        self.assertEqual(freshness_lifetime(h, shared=False), 10)
        self.assertEqual(decide(h, age=50, shared=True), STORE_FRESH)
        self.assertEqual(decide(h, age=50, shared=False), REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, public"), BYPASS)
        self.assertEqual(decide("max-age=100", "no-store"), BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100", shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False), STORE_FRESH)

    def test_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100"), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(h, age=20), SERVE_STALE)
        self.assertEqual(decide(h, age=40), REVALIDATE)
        self.assertEqual(decide(h + ", must-revalidate", age=20), REVALIDATE)

    def test_malformed_safe(self) -> None:
        self.assertEqual(decide("max-age=-1", age=0), REVALIDATE)
        self.assertEqual(decide("max-age=x, stale-while-revalidate=y", age=5), REVALIDATE)

    def test_age(self) -> None:
        self.assertEqual(current_age("12", 3), 15)
        self.assertEqual(current_age("-4"), 0)
        self.assertEqual(current_age("zz", 2), 2)


if __name__ == "__main__":
    unittest.main()
