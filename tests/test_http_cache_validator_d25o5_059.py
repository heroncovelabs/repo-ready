import unittest

from repo_ready.http_cache_validator_d25o5_059 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    ResponseTiming,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def timing(age_seconds: float) -> ResponseTiming:
    """A response received at t=0 with no delay, observed ``age_seconds`` later."""
    return ResponseTiming(request_time=0, response_time=0, now=age_seconds, date=0)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_huge_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)
        for bad in (None, "", "-5", "+5", "1e3", "3.0", "١٢"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide(None, "max-age=-10", timing(1), shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("ignored malformed response max-age", decision.reasons)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        decision = decide(None, "max-age=600, s-maxage=oops", timing(1), shared=True)
        self.assertEqual(decision.action, REVALIDATE)
        private = decide(None, "max-age=600, s-maxage=oops", timing(1), shared=False)
        self.assertEqual(private.action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=x", "max-age=600", timing(100), shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("ignored malformed request max-age", decision.reasons)

    def test_negative_age_header_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(ResponseTiming(request_time=0, response_time=0, now=0, age=-1))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(None, header, timing(120), shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, header, timing(120), shared=False).action, REVALIDATE)

    def test_no_freshness_information_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        t = ResponseTiming(request_time=100, response_time=102, now=150, date=90, age=5)
        # apparent_age = 12, corrected_age_value = 5 + 2 = 7, resident_time = 48
        self.assertEqual(current_age(t), 60)

    def test_current_age_without_date(self) -> None:
        t = ResponseTiming(request_time=0, response_time=1, now=11, age=3)
        self.assertEqual(current_age(t), 14)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", timing(30), shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_response_at_exact_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", timing(60), shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, no-cache, max-age=600, stale-while-revalidate=60, immutable"
        decision = decide(None, header, timing(1), shared=False)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reasons, ("response no-store",))

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("no-store, no-cache", "max-age=600", timing(1), shared=False)
        self.assertEqual(decision.action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", timing(1), shared=True).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", timing(1), shared=False).action, STORE_FRESH
        )

    def test_public_response_in_shared_cache(self) -> None:
        self.assertEqual(decide(None, "public, max-age=60", timing(1), shared=True).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        decision = decide(None, "no-cache, max-age=600, immutable", timing(1), shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600", timing(1), shared=False).action, REVALIDATE)
        self.assertEqual(
            decide("No-Cache", "max-age=600, immutable", timing(1), shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide("no-cache", "max-age=600, immutable", timing(700), shared=False).action, REVALIDATE
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=10", "max-age=600", timing(20), shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=30", "max-age=600", timing(20), shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, timing(30), shared=False).action, STORE_FRESH)
        decision = decide(None, header, timing(75), shared=False)
        self.assertEqual(decision.action, SERVE_STALE)
        self.assertEqual(decision.reasons, ("within stale-while-revalidate window",))
        self.assertEqual(decide(None, header, timing(90), shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, timing(75), shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, header, timing(75), shared=False).action, REVALIDATE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", header, timing(75), shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=5", "max-age=60, s-maxage=x", timing(10))
        self.assertEqual(decide(*args, shared=True), decide(*args, shared=True))


if __name__ == "__main__":
    unittest.main()
