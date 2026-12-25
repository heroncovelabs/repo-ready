import unittest

from repo_ready.http_cache_validator_d25o3_047 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
)


def decide(response: str, age: int, *, shared: bool = False, request: str | None = None):
    return evaluate_cache(
        parse_cache_control(response),
        age=age,
        shared=shared,
        request=parse_cache_control(request) if request is not None else None,
    )


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_supported_directives(self) -> None:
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
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  , ,"), CacheControl())

    def test_quoted_argument_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_quoted_commas_do_not_split_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_huge_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_directive_keeps_valid_ones(self) -> None:
        cc = parse_cache_control("max-age=-5, no-store")
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=abc, stale-while-revalidate=100", 0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_forces_revalidation_in_shared_cache(self) -> None:
        self.assertEqual(decide("s-maxage=1.5, max-age=100", 10, shared=True).action, REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('max-age="1, ,,=,"=', 3)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_follows_rfc_9111_calculation(self) -> None:
        age = current_age(
            date_value=100, request_time=98, response_time=104, now=130, age_value=10
        )
        # corrected_initial_age = max(4, 10 + 6) = 16; resident_time = 26.
        self.assertEqual(age, 42)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date_value=500, request_time=100, response_time=100, now=90)
        self.assertEqual(age, 0)


class EvaluateCacheTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", 30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide("max-age=60", 60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", 50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", 50, shared=False).action, REVALIDATE)

    def test_s_maxage_can_shorten_lifetime_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=100, s-maxage=10", 50, shared=True).action, REVALIDATE)
        self.assertEqual(decide("max-age=100, s-maxage=10", 50, shared=False).action, STORE_FRESH)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        response = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        self.assertEqual(decide(response, 0).action, BYPASS)
        self.assertEqual(decide(response, 0, shared=True).action, BYPASS)
        self.assertEqual(decide("no-cache, no-store", 0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(decide("max-age=600", 0, request="NO-STORE").action, BYPASS)

    def test_private_response_in_shared_vs_private_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", 0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", 0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, 59).action, STORE_FRESH)
        self.assertEqual(decide(response, 60).action, SERVE_STALE)
        self.assertEqual(decide(response, 89).action, SERVE_STALE)
        self.assertEqual(decide(response, 90).action, REVALIDATE)

    def test_s_maxage_disables_serving_stale_in_shared_cache(self) -> None:
        response = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, 70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, 20, shared=False).action, SERVE_STALE)

    def test_request_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("max-age=600", 0, request="no-cache").action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = decide("max-age=600, immutable", 10, request="no-cache")
        self.assertEqual(decision.action, STORE_FRESH)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", 100, request="max-age=50").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 40, request="max-age=50").action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", 70, shared=True)
        second = decide("max-age=60, stale-while-revalidate=30", 70, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
