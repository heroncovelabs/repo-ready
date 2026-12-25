import unittest

from repo_ready.http_cache_validator_d25o2_023 import (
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
        cc = parse_cache_control("MAX-AGE=60, S-MaxAge=120, Public, IMMUTABLE")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 120))
        self.assertTrue(cc.public and cc.immutable)

    def test_quoted_and_extensions(self) -> None:
        cc = parse_cache_control('max-age="30", foo="a,b", private')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.extensions, (("foo", "a,b"),))
        self.assertTrue(cc.private)

    def test_malformed_values(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age=1.5", "s-maxage=+3"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
            self.assertEqual(len(cc.errors), 1, bad)

    def test_garbage_does_not_crash(self) -> None:
        self.assertEqual(parse_cache_control(None).errors, ())
        cc = parse_cache_control(",,, a b, no-store")
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.errors)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=abc, max-age=5, max-age=9").max_age, 5)


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_for_shared_only(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_fallbacks(self) -> None:
        cc = parse_cache_control("")
        self.assertEqual(freshness_lifetime(cc, expires_delta=-4), 0)
        self.assertEqual(freshness_lifetime(cc, expires_delta=50), 50)
        self.assertEqual(freshness_lifetime(cc, heuristic=7), 7)
        self.assertEqual(freshness_lifetime(cc), 0)

    def test_current_age(self) -> None:
        self.assertEqual(current_age(age_header="10", response_time=0.0, now=5.0), 15)
        self.assertEqual(current_age(age_header="-1", now=5.0), 5)
        self.assertEqual(current_age(age_header="x", now=0.0), 0)
        self.assertEqual(current_age(date=90.0, response_time=100.0, now=100.0), 10)


class TestDecide(unittest.TestCase):
    def test_fresh_and_stale(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, 59), STORE_FRESH)
        self.assertEqual(decide(cc, 60), REVALIDATE)

    def test_s_maxage_shared_vs_private(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(cc, 50, shared=True), STORE_FRESH)
        self.assertEqual(decide(cc, 50, shared=False), REVALIDATE)

    def test_no_store_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=1000, public, immutable")
        self.assertEqual(decide(cc, 0), BYPASS)
        ok = parse_cache_control("max-age=1000")
        self.assertEqual(decide(ok, 0, request=parse_cache_control("no-store")), BYPASS)

    def test_private_bypassed_by_shared(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, 1, shared=True), BYPASS)
        self.assertEqual(decide(cc, 1, shared=False), STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=60"), 1), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 20), SERVE_STALE)
        self.assertEqual(decide(cc, 40), REVALIDATE)
        must = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(must, 20), REVALIDATE)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=-1"), 0), REVALIDATE)

    def test_immutable_fresh(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60, immutable"), 30), STORE_FRESH)

    def test_request_directives(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, 30, request=parse_cache_control("max-age=10")), REVALIDATE)
        self.assertEqual(decide(cc, 70, request=parse_cache_control("max-stale")), SERVE_STALE)
        self.assertEqual(decide(cc, 70, request=parse_cache_control("max-stale=5")), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
