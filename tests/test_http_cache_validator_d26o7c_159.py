import unittest

from repo_ready.http_cache_validator_d26o7c_159 import (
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
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_quoted_values_and_quoted_commas(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, X-Id", public')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_values_do_not_crash(self) -> None:
        for header in ("max-age=abc", "max-age=", 'max-age="', "max-age=١٢", "=,=,"):
            with self.subTest(header=header):
                self.assertIsNone(parse_cache_control(header).max_age)

    def test_duplicate_directive_is_invalid(self) -> None:
        cc = parse_cache_control("max-age=60, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        self.assertEqual(decide(cc, shared=False, age=0).action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            shared=False,
            age=10,
            request=parse_cache_control("max-age=ten"),
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("4e2"))
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=120).action, REVALIDATE)

    def test_invalid_s_maxage_is_stale_for_shared_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=True, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1100, date=995, age_header="10"
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 98.
        self.assertEqual(age, 110)

    def test_apparent_age_wins_and_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1005, date=970, age_header="-3"
        )
        self.assertEqual(age, 35)

    def test_clock_skew_never_goes_negative(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=5, now=1, date=50), 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, immutable, public")
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(cc, shared=shared, age=0)
                self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            shared=False,
            age=0,
            request=parse_cache_control("No-Store"),
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(cc, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, shared=False, age=0).action, REVALIDATE)

    def test_fresh_response_reports_inputs(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_request_no_cache_and_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        mutable = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(mutable, shared=False, age=1, request=request).action, REVALIDATE)
        self.assertEqual(
            decide(immutable, shared=False, age=1, request=request).action, STORE_FRESH
        )

    def test_request_max_age(self) -> None:
        cc = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(cc, shared=False, age=30, request=request).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=31, request=request).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=True, age=89).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        must = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        proxy = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        s_maxage = parse_cache_control("s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(must, shared=False, age=70).action, REVALIDATE)
        self.assertEqual(decide(proxy, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(decide(proxy, shared=False, age=70).action, SERVE_STALE)
        self.assertEqual(decide(s_maxage, shared=True, age=70).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_request_no_cache(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(cc, shared=False, age=70, request=request).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=True, age=75), decide(cc, shared=True, age=75))


if __name__ == "__main__":
    unittest.main()
