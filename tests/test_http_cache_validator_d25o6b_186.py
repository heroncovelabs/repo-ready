import unittest

from repo_ready.http_cache_validator_d25o6b_186 import (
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


class ParseCacheControlTests(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_unknown_directives(self) -> None:
        cc = parse_cache_control(
            'private="Set-Cookie, X-Foo", max-age="10", community="UCI"'
        )
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTests(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ["-1", "1.5", "abc", "", " ", "1e3", "+5", "٣", '"-2"']:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=soon, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_argument_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-3", age=11, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=60", "max-age=1.5", age=1, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessTests(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            age_value=10,
            date_value=1000,
            request_time=1002,
            response_time=1005,
            now=1065,
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 60
        self.assertEqual(age, 73)

    def test_current_age_clamps_clock_skew(self) -> None:
        age = current_age(
            age_value=0,
            date_value=2000,
            request_time=1000,
            response_time=1000,
            now=1000,
        )
        self.assertEqual(age, 0)


class DecisionTests(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=59, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in [
            ("no-store, max-age=600, immutable, stale-while-revalidate=60", None),
            ("max-age=600, no-cache, no-store", None),
            ("max-age=600, immutable", "no-store"),
        ]:
            for shared in (True, False):
                with self.subTest(response=response, request=request, shared=shared):
                    decision = decide(response, request, age=0, shared=shared)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH
        )

    def test_public_response_is_stored_by_shared_cache(self) -> None:
        self.assertEqual(decide("public, max-age=60", age=0, shared=True).action, STORE_FRESH)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide("no-cache, max-age=600, immutable", age=0, shared=False).action,
            REVALIDATE,
        )

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "no-cache", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age=31, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age=30, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = decide("max-age=600, immutable", "no-cache", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide("max-age=600, immutable", "no-cache", age=700, shared=False)
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(header, age=70, shared=False).action, REVALIDATE)
        proxy = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(proxy, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(proxy, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        header = "Max-Age=60, Stale-While-Revalidate=30"
        first = decide(header, age=75, shared=True)
        self.assertEqual(first, decide(header, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate")


if __name__ == "__main__":
    unittest.main()
