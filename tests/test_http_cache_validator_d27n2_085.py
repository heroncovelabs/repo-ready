import unittest

from repo_ready.http_cache_validator_d27n2_085 import (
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

T0 = 1_700_000_000


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                private=True,
                public=True,
                immutable=True,
                must_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Id", max-age="5"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_huge_delta_seconds_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.no_store)

    def test_missing_argument_and_unicode_digits_are_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=²").invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=,,"unterminated, max-age==3')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide(
            "max-age=abc", shared=False, now=T0, response_time=T0, expires=T0 + 600
        )
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn("ignored malformed response max-age", decision.reasons)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide(
            "max-age=60", "max-age=-1", shared=False, now=T0 + 10, response_time=T0
        )
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("ignored malformed request max-age", decision.reasons)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(now=T0 + 5, response_time=T0, age="-30"), 5)
        self.assertEqual(current_age(now=T0 + 5, response_time=T0, age="1.5"), 5)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 90), 90)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 - 90), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(now=T0 + 42, response_time=T0), 42)

    def test_rfc_9111_age_calculation(self) -> None:
        age = current_age(
            now=T0 + 100,
            request_time=T0 - 2,
            response_time=T0,
            date=T0 - 10,
            age="5",
        )
        # max(apparent 10, 5 + delay 2) + resident 100
        self.assertEqual(age, 110)

    def test_age_header_beats_apparent_age(self) -> None:
        self.assertEqual(current_age(now=T0, response_time=T0, date=T0 - 1, age=30), 30)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", shared=True, now=T0 + 10, response_time=T0)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.is_fresh)

    def test_stale_response_is_revalidated(self) -> None:
        decision = decide("max-age=60", shared=True, now=T0 + 60, response_time=T0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        shared = decide("max-age=10, s-maxage=100", shared=True, now=T0 + 50, response_time=T0)
        private = decide("max-age=10, s-maxage=100", shared=False, now=T0 + 50, response_time=T0)
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(private.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600, immutable, public",
            "max-age=600, stale-while-revalidate=60, NO-STORE",
            "no-cache, no-store",
        ):
            with self.subTest(header=header):
                decision = decide(header, shared=False, now=T0, response_time=T0)
                self.assertEqual(decision.action, BYPASS)
                self.assertEqual(decision.reasons[-1], "response no-store")

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", "no-store", shared=False, now=T0, response_time=T0)
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            decide("private, max-age=60", shared=True, now=T0, response_time=T0).action, BYPASS
        )
        self.assertEqual(
            decide("private, max-age=60", shared=False, now=T0, response_time=T0).action,
            STORE_FRESH,
        )

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        kwargs = {"shared": True, "now": T0, "response_time": T0, "authorization": True}
        self.assertEqual(decide("max-age=60", **kwargs).action, BYPASS)
        self.assertEqual(decide("public, max-age=60", **kwargs).action, STORE_FRESH)
        self.assertEqual(decide("s-maxage=60", **kwargs).action, STORE_FRESH)
        self.assertEqual(
            decide("max-age=60", shared=False, now=T0, response_time=T0, authorization=True).action,
            STORE_FRESH,
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide("no-cache, max-age=60", shared=False, now=T0, response_time=T0).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60", "No-Cache", shared=False, now=T0, response_time=T0).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        inside = decide(header, shared=True, now=T0 + 80, response_time=T0)
        edge = decide(header, shared=True, now=T0 + 90, response_time=T0)
        self.assertEqual(inside.action, SERVE_STALE)
        self.assertEqual(edge.action, REVALIDATE)

    def test_must_revalidate_overrides_stale_while_revalidate(self) -> None:
        decision = decide(
            "max-age=60, stale-while-revalidate=30, must-revalidate",
            shared=False,
            now=T0 + 70,
            response_time=T0,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        header = "s-maxage=60, max-age=60, stale-while-revalidate=30"
        shared = decide(header, shared=True, now=T0 + 70, response_time=T0)
        private = decide(header, shared=False, now=T0 + 70, response_time=T0)
        self.assertEqual(shared.action, REVALIDATE)
        self.assertEqual(private.action, SERVE_STALE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(
            decide("max-age=600", "max-age=0", shared=False, now=T0 + 5, response_time=T0).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(
                "max-age=600, immutable", "max-age=0", shared=False, now=T0 + 5, response_time=T0
            ).action,
            STORE_FRESH,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(
            decide(cc, CacheControl(), shared=True, now=T0, response_time=T0).action, STORE_FRESH
        )

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=x")
        first = decide(*args, shared=True, now=T0 + 70, response_time=T0)
        second = decide(*args, shared=True, now=T0 + 70, response_time=T0)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
