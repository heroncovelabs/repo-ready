import unittest

from repo_ready.http_cache_validator_d25o6b_174 import (
    BYPASS,
    MAX_DELTA_SECONDS,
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


class ParseCacheControlTestCase(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache="A"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, x-custom=1, max-age=99")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTestCase(unittest.TestCase):
    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ["-5", "1.5", "abc", "", " ", "٣", None]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_and_zeroed(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=2.5, stale-while-revalidate")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertEqual((cc.max_age, cc.s_maxage, cc.stale_while_revalidate), (0, 0, 0))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=ten", now=100, response_time=100)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_allows_no_stale_reuse(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-30", now=115, response_time=100)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        decision = decide("max-age=60", now=110, response_time=100, age_header="-500")
        self.assertEqual(decision.current_age, 10)
        self.assertEqual(decision.action, STORE_FRESH)


class FreshnessAndAgeTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age_follows_rfc_calculation(self) -> None:
        age = current_age(now=1050, response_time=1010, request_time=1005, date=1000, age_value=3)
        # apparent_age=10, corrected_age_value=3+5=8 -> initial 10, resident 40.
        self.assertEqual(age, 50)


class DecideTestCase(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", now=130, response_time=100)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_s_maxage_override_changes_action_for_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, now=150, response_time=100, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, now=150, response_time=100).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in [
            "no-store, max-age=600, immutable",
            "max-age=600, No-Store, stale-while-revalidate=60",
            "no-cache, no-store",
        ]:
            with self.subTest(header=header):
                self.assertEqual(decide(header, now=100, response_time=100).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", request_header="no-store", now=100, response_time=100)
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, now=100, response_time=100, shared=True).action, BYPASS)
        self.assertEqual(decide(header, now=100, response_time=100).action, STORE_FRESH)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", now=100, response_time=100).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, now=170, response_time=100).action, SERVE_STALE)
        self.assertEqual(decide(header, now=190, response_time=100).action, SERVE_STALE)
        self.assertEqual(decide(header, now=191, response_time=100).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide("max-age=60, must-revalidate, stale-while-revalidate=30", now=170, response_time=100).action,
            REVALIDATE,
        )
        shared_header = "max-age=60, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(shared_header, now=170, response_time=100, shared=True).action, REVALIDATE)
        self.assertEqual(decide(shared_header, now=170, response_time=100).action, SERVE_STALE)
        proxy_header = "max-age=60, proxy-revalidate, stale-while-revalidate=30"
        self.assertEqual(decide(proxy_header, now=170, response_time=100, shared=True).action, REVALIDATE)
        self.assertEqual(decide(proxy_header, now=170, response_time=100).action, SERVE_STALE)

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(
            decide("max-age=600", request_header="No-Cache", now=110, response_time=100).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600", request_header="max-age=5", now=110, response_time=100).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600", request_header="max-age=bogus", now=110, response_time=100).action,
            REVALIDATE,
        )

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        decision = decide("max-age=600, immutable", request_header="no-cache", now=110, response_time=100)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide("max-age=5, immutable", request_header="no-cache", now=110, response_time=100)
        self.assertEqual(stale.action, REVALIDATE)

    def test_age_header_contributes_to_current_age(self) -> None:
        decision = decide("max-age=60", now=100, response_time=100, age_header="61")
        self.assertEqual(decision.current_age, 61)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = {"now": 170, "response_time": 100, "shared": True}
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, **args), decide(header, **args))


if __name__ == "__main__":
    unittest.main()
