import unittest

from repo_ready.http_cache_validator_d24a6_092 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, No-Store, S-MaxAge=5, PRIVATE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  "), CacheControl())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, x-ext"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=1 2",
            "max-age=١",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_values_do_not_hide_valid_directives(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, no-cache")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', ",,,", "=", 'max-age="', "\x00;;="):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=1e3")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-age=-1")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(decide(cc, age=300, shared=True).action, STORE_FRESH)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide(cc, age=300, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_uses_resident_time_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=110)
        self.assertEqual(age, 10)

    def test_age_header_and_date_are_corrected(self) -> None:
        # Age header plus delay (5 + 2) beats apparent age (102 - 98 = 4).
        age = current_age(
            request_time=100, response_time=102, now=110, age_value=5, date_value=98
        )
        self.assertEqual(age, 15)
        # Apparent age (102 - 80 = 22) beats Age header plus delay (2).
        age = current_age(request_time=100, response_time=102, now=110, date_value=80)
        self.assertEqual(age, 30)

    def test_future_date_does_not_make_age_negative(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=500)
        self.assertEqual(age, 0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=1, now=2, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(request_time=5, response_time=1, now=2)


class DecideTest(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, max-age=600, s-maxage=600, no-cache, stale-while-revalidate=60"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(cc, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)
                self.assertEqual(decision.reasons, ("response has no-store",))

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store, no-cache")
        self.assertEqual(decide(response, request, age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_public_response_is_stored_by_shared_cache(self) -> None:
        cc = parse_cache_control("public, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_fresh_and_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        mutable = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(mutable, request, age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide(immutable, request, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(immutable, request, age=700, shared=False).action, REVALIDATE)

    def test_request_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, request, age=31, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, request, age=30, shared=True).action, STORE_FRESH)

    def test_freshness_boundary(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, age=59.9, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(cc, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=110, shared=False).action, REVALIDATE)

    def test_decision_reports_figures(self) -> None:
        cc = parse_cache_control("max-age=60")
        decision = decide(cc, age=12.5, shared=False)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 12.5)
        self.assertEqual(decision.reasons, ("response is fresh",))

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(cc, age=70, shared=True), decide(cc, age=70, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
