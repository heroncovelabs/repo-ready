import unittest

from repo_ready.http_cache_validator_d24e1_292 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_huge_delta_seconds_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )
        self.assertTrue(cc.no_store)

    def test_missing_and_empty_values_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,==", "max-age= 1 2", "\x00"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-5")
        self.assertEqual(
            freshness_lifetime(response, shared=False, expires=1000.0, date=0.0), 0
        )
        decision = decide(response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("4.2"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_s_maxage_makes_shared_lifetime_zero(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_expires_fallback(self) -> None:
        response = CacheControl()
        self.assertEqual(
            freshness_lifetime(response, shared=False, expires=1300.0, date=1000.0),
            300,
        )
        self.assertEqual(
            freshness_lifetime(response, shared=False, expires=900.0, date=1000.0), 0
        )
        self.assertEqual(freshness_lifetime(response, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100.0, response_time=102.0, now=160.0, date=95.0, age=3
        )
        # apparent 7, corrected age value 3 + 2 = 5, resident 58
        self.assertEqual(age, 65)

    def test_defaults_and_clock_skew(self) -> None:
        self.assertEqual(
            current_age(request_time=100.0, response_time=100.0, now=110.0), 10
        )
        self.assertEqual(
            current_age(
                request_time=100.0, response_time=100.0, now=100.0, date=200.0
            ),
            0,
        )


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, BYPASS)
        fresh = parse_cache_control("max-age=600")
        request = parse_cache_control("No-Store")
        self.assertEqual(
            decide(fresh, age=0, shared=False, request=request).action, BYPASS
        )

    def test_private_response_bypasses_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, age=0, shared=False).action, REVALIDATE)
        fresh = parse_cache_control("max-age=60")
        request = parse_cache_control("no-cache")
        self.assertEqual(
            decide(fresh, age=0, shared=False, request=request).action, REVALIDATE
        )

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(
            decide(response, age=31, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(response, age=30, shared=False, request=request).action, STORE_FRESH
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(
            decide(response, age=10, shared=False, request=request).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide(response, age=600, shared=False, request=request).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=89, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        must = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, must-revalidate"
        )
        self.assertEqual(decide(must, age=70, shared=False).action, REVALIDATE)
        proxy = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        )
        self.assertEqual(decide(proxy, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(proxy, age=70, shared=False).action, SERVE_STALE)
        s_maxage = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(s_maxage, age=70, shared=True).action, REVALIDATE)

    def test_request_no_cache_prevents_stale_serving(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        request = parse_cache_control("no-cache")
        self.assertEqual(
            decide(response, age=70, shared=False, request=request).action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(response, age=70, shared=True)
        self.assertEqual(first, decide(response, age=70, shared=True))


if __name__ == "__main__":
    unittest.main()
