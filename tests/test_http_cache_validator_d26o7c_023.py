import unittest

from repo_ready.http_cache_validator_d26o7c_023 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    CacheDecision,
    compute_current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def _decide(response: str, request: str | None = None, *, age: float, shared: bool) -> CacheDecision:
    return decide(
        parse_cache_control(response),
        parse_cache_control(request),
        current_age=age,
        shared=shared,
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

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, IMMUTABLE, Public")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)

    def test_missing_header_is_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_tolerates_whitespace_and_empty_entries(self) -> None:
        cc = parse_cache_control(" ,  max-age = 5 ,, no-cache ,")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_cache)

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Token", no-store')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, must-understand"), CacheControl())

    def test_rejects_non_string_header(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class MalformedDirectiveTest(unittest.TestCase):
    def test_negative_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=-5, stale-while-revalidate=-10")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_non_integer_values_are_rejected(self) -> None:
        for value in ("1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_malformed_first_occurrence_is_not_overridden(self) -> None:
        cc = parse_cache_control("max-age=abc, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = _decide("max-age=ten", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = _decide("max-age=60", "max-age=-3", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)
        self.assertEqual(parse_delta_seconds("99999999999"), MAX_DELTA_SECONDS)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("-1"))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_s_maxage_override_changes_decision(self) -> None:
        self.assertEqual(_decide("max-age=60, s-maxage=300", age=100, shared=True).action, STORE_FRESH)
        self.assertEqual(_decide("max-age=60, s-maxage=300", age=100, shared=False).action, REVALIDATE)
        self.assertEqual(_decide("max-age=600, s-maxage=10", age=100, shared=True).action, REVALIDATE)


class CurrentAgeTest(unittest.TestCase):
    def test_uses_age_header_and_resident_time(self) -> None:
        age = compute_current_age(
            age_header="30", date=1000, request_time=1000, response_time=1002, now=1010
        )
        # corrected_initial_age = max(2, 30 + 2) = 32; resident_time = 8
        self.assertEqual(age, 40)

    def test_uses_apparent_age_when_larger(self) -> None:
        age = compute_current_age(
            age_header=None, date=900, request_time=999, response_time=1000, now=1000
        )
        self.assertEqual(age, 100)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-5", "abc", "1.5"):
            with self.subTest(header=header):
                age = compute_current_age(
                    age_header=header, date=1000, request_time=1000, response_time=1000, now=1005
                )
                self.assertEqual(age, 5)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = compute_current_age(
            age_header=None, date=2000, request_time=1000, response_time=1000, now=900
        )
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = _decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision, CacheDecision(STORE_FRESH, 60, 10, "response is fresh"))

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(_decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_response_no_store_takes_precedence(self) -> None:
        decision = _decide(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache",
            age=0,
            shared=True,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        self.assertEqual(_decide("max-age=600", "no-store", age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(_decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_private_wins_over_public(self) -> None:
        self.assertEqual(_decide("public, private, max-age=60", age=0, shared=True).action, BYPASS)

    def test_public_response_in_shared_cache(self) -> None:
        self.assertEqual(_decide("public, max-age=60", age=0, shared=True).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_decide("no-cache, max-age=600", age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_decide(response, age=59, shared=True).action, STORE_FRESH)
        self.assertEqual(_decide(response, age=60, shared=True).action, SERVE_STALE)
        self.assertEqual(_decide(response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(_decide(response, age=90, shared=True).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        decision = _decide("no-cache, max-age=60, stale-while-revalidate=30", age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_blocks_stale_while_revalidate(self) -> None:
        decision = _decide("max-age=60, stale-while-revalidate=30", "no-cache", age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates_fresh_response(self) -> None:
        self.assertEqual(_decide("max-age=600", "No-Cache", age=0, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(_decide("max-age=600", "max-age=30", age=31, shared=False).action, REVALIDATE)
        self.assertEqual(_decide("max-age=600", "max-age=30", age=30, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        response = "max-age=31536000, immutable"
        self.assertEqual(_decide(response, "no-cache", age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(_decide(response, "max-age=0", age=10, shared=False).action, STORE_FRESH)

    def test_immutable_stale_response_is_revalidated(self) -> None:
        self.assertEqual(_decide("max-age=60, immutable", age=61, shared=False).action, REVALIDATE)

    def test_missing_request_header(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), current_age=1, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_rejects_negative_current_age(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), current_age=-1, shared=False)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=60, s-maxage=30, stale-while-revalidate=15",)
        first = _decide(*args, age=40, shared=True)
        self.assertEqual(first, _decide(*args, age=40, shared=True))
        self.assertEqual(first.action, SERVE_STALE)
        self.assertEqual(first.freshness_lifetime, 30)


if __name__ == "__main__":
    unittest.main()
