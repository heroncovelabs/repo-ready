import unittest

from repo_ready.http_cache_validator_d25o2_059 import (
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


class ParseCacheControlTest(unittest.TestCase):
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary", private')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, must-understand"), CacheControl())

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").malformed, ("max-age", "s-maxage"))

    def test_malformed_first_occurrence_is_not_overridden(self) -> None:
        cc = parse_cache_control("max-age=-1, max-age=600")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in ("", "-1", "1e3", "+5", '"', "0x10"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=-1")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=-1", age=100, shared=False).action, STORE_FRESH)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)

    def test_s_maxage_override_changes_decision(self) -> None:
        self.assertEqual(decide("max-age=60, s-maxage=600", age=300, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, s-maxage=600", age=300, shared=False).action, REVALIDATE)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_formula(self) -> None:
        age = current_age(age_value=10, date_value=95, request_time=100, response_time=102, now=150)
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(age_value=0, date_value=50, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 50)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(age_value=0, date_value=500, request_time=100, response_time=100, now=110)
        self.assertEqual(age, 10)

    def test_invalid_inputs_raise(self) -> None:
        base = {"age_value": 0, "date_value": 0, "request_time": 10, "response_time": 10, "now": 10}
        with self.assertRaises(ValueError):
            current_age(**{**base, "age_value": -1})
        with self.assertRaises(ValueError):
            current_age(**{**base, "response_time": 5})
        with self.assertRaises(ValueError):
            current_age(**{**base, "now": 5})
        with self.assertRaises(TypeError):
            current_age(**{**base, "now": "10"})


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=100", age=50, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 100)
        self.assertEqual(decision.current_age, 50)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=100", age=100, shared=True).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("max-age=600, no-store, no-cache, stale-while-revalidate=60", None),
            ("max-age=600, immutable", "no-store"),
            ("NO-STORE, public, s-maxage=600", "no-cache"),
        ):
            for shared in (True, False):
                decision = decide(response, request, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS, (response, request, shared))

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_authorized_request_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=60", age=0, shared=True, has_authorization=True).action, BYPASS)
        self.assertEqual(
            decide("public, max-age=60", age=0, shared=True, has_authorization=True).action, STORE_FRESH
        )
        self.assertEqual(decide("max-age=60", age=0, shared=False, has_authorization=True).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "No-Cache", age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        decision = decide("max-age=60, stale-while-revalidate=30, no-cache", age=70, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=10", age=20, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age=20, shared=False).action, STORE_FRESH)

    def test_immutable_skips_reload_revalidation_while_fresh(self) -> None:
        self.assertEqual(decide("max-age=600, immutable", "max-age=0", age=20, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, immutable", "max-age=0", age=20, shared=False).action, REVALIDATE)

    def test_deterministic(self) -> None:
        args = ("s-maxage=60, stale-while-revalidate=10", "max-age=100")
        self.assertEqual(decide(*args, age=65, shared=True), decide(*args, age=65, shared=True))

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
