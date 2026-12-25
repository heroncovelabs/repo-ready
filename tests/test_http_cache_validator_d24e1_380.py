import unittest

from repo_ready.http_cache_validator_d24e1_380 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_commas_in_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, , max-age=1").max_age, 1)

    def test_malformed_age_directives(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+5",
            "max-age=١٢",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_directive_does_not_affect_others(self) -> None:
        cc = parse_cache_control("s-maxage=-3, stale-while-revalidate=x, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_delta_seconds_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999"), 2**31)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1500, date=1000), 60)

    def test_expires_minus_date(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1500, date=1000), 500)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_directive_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-5"), shared=False), 0)
        cc = parse_cache_control("s-maxage=1.5, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_and_delay(self) -> None:
        age = current_age(request_time=1000, response_time=1002, now=1100, date=1000)
        self.assertEqual(age, 100)

    def test_age_header_dominates(self) -> None:
        age = current_age(
            request_time=1000, response_time=1001, now=1011, date=1001, age_value=50
        )
        self.assertEqual(age, 61)

    def test_missing_date(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=25), 15)


class TestDecide(unittest.TestCase):
    def test_fresh(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_revalidates(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, age=50, shared=False).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, BYPASS)
        request = parse_cache_control("No-Store")
        decision = decide(parse_cache_control("max-age=600"), request, age=0, shared=False)
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, age=0, shared=False).action, REVALIDATE)
        request = parse_cache_control("no-cache")
        decision = decide(parse_cache_control("max-age=60"), request, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        response = parse_cache_control("max-age=60, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=70, shared=False).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, request, age=20, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=40, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=91, shared=False).action, REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70, shared=False).action, REVALIDATE)

    def test_s_maxage_blocks_stale_serving_in_shared_cache(self) -> None:
        response = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, age=0, shared=False).action, SERVE_STALE)

    def test_malformed_headers_do_not_crash(self) -> None:
        response = parse_cache_control("max-age=-1, stale-while-revalidate=1.5")
        decision = decide(response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        request = parse_cache_control("max-age=abc")
        decision = decide(parse_cache_control("max-age=60"), request, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        garbage = parse_cache_control('=,,"unterminated, max-age==5, ;;')
        self.assertEqual(decide(garbage, age=0, shared=True).action, REVALIDATE)

    def test_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(response, age=75, shared=True)
        self.assertEqual(first, decide(response, age=75, shared=True))


if __name__ == "__main__":
    unittest.main()
