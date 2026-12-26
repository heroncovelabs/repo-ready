import unittest

from repo_ready.http_cache_validator_d26o8b_059 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_700_000_000.0


def decide(response: str, request: str | None = None, *, shared: bool = False, elapsed: float = 0, **kwargs):
    return decide_cache_action(
        parse_cache_control(response),
        parse_cache_control(request),
        shared=shared,
        now=T0 + elapsed,
        response_time=T0,
        **kwargs,
    )


class ParseCacheControlTestCase(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "public, max-age=99"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="set-cookie, x-id", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_huge_delta_seconds_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class MalformedHeaderTestCase(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_values_do_not_crash(self) -> None:
        for header in ("max-age=abc", "max-age=", 'max-age="', "max-age=1e3", "max-age=²", '"', "=,=,"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        result = decide("max-age=-1", expires=T0 + 3600)
        self.assertEqual(result.freshness_lifetime, 0)
        self.assertEqual(result.action, REVALIDATE)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        self.assertEqual(decide("max-age=60, s-maxage=x", shared=True).action, REVALIDATE)
        self.assertEqual(decide("max-age=60, s-maxage=x", shared=False).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-3", elapsed=11).action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=oops", elapsed=30).action, STORE_FRESH)

    def test_invalid_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(now=T0, response_time=T0, age="-7"), 0)
        self.assertEqual(current_age(now=T0, response_time=T0, age="soon"), 0)


class FreshnessLifetimeTestCase(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_drives_shared_decision(self) -> None:
        self.assertEqual(decide("max-age=60, s-maxage=600", shared=True, elapsed=300).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, s-maxage=600", shared=False, elapsed=300).action, REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=0", shared=True, elapsed=1).action, REVALIDATE)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=T0 + 90, date=T0), 90)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=T0 - 90, date=T0), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTestCase(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(now=T0 + 100, request_time=T0 - 2, response_time=T0, date=T0 - 5, age="10")
        # corrected_initial_age = max(5, 10 + 2) = 12, resident_time = 100
        self.assertEqual(age, 112)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        self.assertEqual(current_age(now=T0, response_time=T0, date=T0 + 500), 0)


class DecisionTestCase(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        result = decide("max-age=60", elapsed=59)
        self.assertEqual((result.action, result.freshness_lifetime, result.current_age), (STORE_FRESH, 60, 59))

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", elapsed=60).action, REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        response = "max-age=600, stale-while-revalidate=600, immutable, public, NO-STORE"
        self.assertEqual(decide(response).action, BYPASS)
        self.assertEqual(decide("no-cache, no-store").action, BYPASS)
        self.assertEqual(decide("max-age=600, immutable", "no-store").action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "no-cache").action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        self.assertEqual(decide("max-age=600, immutable", "no-cache", elapsed=10).action, STORE_FRESH)
        self.assertEqual(decide("max-age=600, immutable", "no-cache", elapsed=601).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=0", elapsed=5).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=10", elapsed=5).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", elapsed=60).action, SERVE_STALE)
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", elapsed=90).action, SERVE_STALE)
        self.assertEqual(decide("max-age=60, stale-while-revalidate=30", elapsed=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_no_cache_and_shared_s_maxage(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60, stale-while-revalidate=30", elapsed=70).action, REVALIDATE)
        response = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, shared=True, elapsed=70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", shared=True, elapsed=75, age="3")
        second = decide("max-age=60, stale-while-revalidate=30", shared=True, elapsed=75, age="3")
        self.assertEqual(first, second)
        self.assertEqual(first.current_age, 78)


if __name__ == "__main__":
    unittest.main()
