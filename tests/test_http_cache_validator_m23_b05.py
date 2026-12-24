import unittest

from repo_ready.http_cache_validator_m23_b05 import (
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


class ParseCacheControlTest(unittest.TestCase):
    def test_missing_header_has_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_quoted_arguments_do_not_split_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, ,max-age=3").max_age, 3)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedDirectiveTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_and_empty_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_malformed_first_occurrence_is_not_overridden(self) -> None:
        cc = parse_cache_control("max-age=-5, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-1", "+1", "1.0", "1e3", "١"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide(None, "max-age=-1", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed response directive: max-age", decision.reasons)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=abc", "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed request directive: max-age", decision.reasons)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=50), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date=995, age_header="3"
        )
        # apparent 7, corrected age 3 + 2 = 5, initial 7, resident 8.
        self.assertEqual(age, 15)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-4", "2.5", "soon"):
            age = current_age(
                request_time=0, response_time=0, now=10, age_header=header
            )
            self.assertEqual(age, 10)

    def test_non_numeric_time_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age(request_time="0", response_time=0, now=0)  # type: ignore[arg-type]


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_decides_shared_freshness(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable, public"),
            ("no-store", "max-age=600"),
            (None, "No-Store, no-cache, stale-while-revalidate=60"),
        ):
            for shared in (True, False):
                decision = decide(request, response, shared=shared, age=0)
                self.assertEqual(decision.action, BYPASS, (request, response))

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(
            decide(None, "no-cache, max-age=60, immutable", shared=False, age=0).action,
            REVALIDATE,
        )

    def test_request_no_cache_and_max_age_force_revalidation(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=60", shared=False, age=1).action, REVALIDATE)
        self.assertEqual(decide("max-age=5", "max-age=60", shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=5", "max-age=60", shared=False, age=5).action, STORE_FRESH)

    def test_fresh_immutable_ignores_request_revalidation(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(decide("no-cache", header, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", header, shared=False, age=60).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90).action, REVALIDATE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", header, shared=False, age=70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, s-maxage=-1, stale-while-revalidate=5")
        self.assertEqual(
            decide(*args, shared=True, age=3), decide(*args, shared=True, age=3)
        )

    def test_invalid_age_is_rejected(self) -> None:
        for age in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                decide(None, "max-age=60", shared=False, age=age)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
