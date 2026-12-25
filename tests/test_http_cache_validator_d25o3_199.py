import unittest

from repo_ready.http_cache_validator_d25o3_199 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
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
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="45"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 45)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_large_value_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_age_directives_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )
        self.assertTrue(cc.no_store)

    def test_missing_argument_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, frozenset({"max-age", "s-maxage"}))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="', "=,=", "max-age 60", '"\\', ",,,max-age=+3"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)
        self.assertIn("max-age", parse_cache_control("max-age=+3").malformed)


class ParseDeltaSecondsTest(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 12 "), 12)
        self.assertEqual(parse_delta_seconds(7), 7)
        for bad in ("-1", "1e3", "", "٣", -1, 1.5, True, None):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=95, age="10")
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=70)
        self.assertEqual(age, 30)

    def test_invalid_age_header_counts_as_zero(self) -> None:
        for bad in ("-3", "abc", None):
            with self.subTest(bad=bad):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=5, age=bad), 5
                )

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(request_time=10, response_time=5, now=0, date=50)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertIn(decision.action, ACTIONS)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, "revalidate")
        self.assertEqual(decide(None, age=0, shared=False).action, "revalidate")

    def test_s_maxage_override_for_shared_cache(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, "store_fresh")
        self.assertEqual(decide(header, age=120, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, immutable"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, age=1, shared=shared).action, "bypass")
        self.assertEqual(
            decide("max-age=600", age=1, shared=False, request_header="No-Store").action,
            "bypass",
        )

    def test_private_bypasses_only_shared_caches(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=1, shared=True).action, "bypass")
        self.assertEqual(
            decide("private, max-age=60", age=1, shared=False).action, "store_fresh"
        )
        self.assertEqual(decide("public, max-age=60", age=1, shared=True).action, "store_fresh")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide(header, age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, age=89, shared=False).action, "serve_stale")
        self.assertEqual(decide(header, age=90, shared=False).action, "revalidate")

    def test_must_revalidate_disables_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(header, age=70, shared=False).action, "revalidate")
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(header, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(header, age=70, shared=False).action, "serve_stale")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide("no-cache, max-age=600", age=1, shared=False).action, "revalidate"
        )
        self.assertEqual(
            decide("max-age=600", age=1, shared=False, request_header="no-cache").action,
            "revalidate",
        )

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(
            decide(header, age=1, shared=False, request_header="no-cache").action,
            "store_fresh",
        )
        self.assertEqual(
            decide(header, age=601, shared=False, request_header="no-cache").action,
            "revalidate",
        )

    def test_request_max_age_limits_accepted_age(self) -> None:
        self.assertEqual(
            decide("max-age=600", age=30, shared=False, request_header="max-age=10").action,
            "revalidate",
        )
        self.assertEqual(
            decide("max-age=600", age=5, shared=False, request_header="max-age=10").action,
            "store_fresh",
        )

    def test_malformed_headers_are_handled_safely(self) -> None:
        self.assertEqual(decide("max-age=-60", age=0, shared=False).action, "revalidate")
        self.assertEqual(decide("max-age=1.5e3", age=0, shared=False).action, "revalidate")
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=-5", age=70, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide("max-age=600", age=5, shared=False, request_header="max-age=abc").action,
            "store_fresh",
        )

    def test_decisions_are_deterministic(self) -> None:
        header = "max-age=60, s-maxage=120, stale-while-revalidate=30"
        first = decide(header, age=130, shared=True)
        self.assertEqual(first, decide(header, age=130, shared=True))
        self.assertEqual(first.action, "serve_stale")


if __name__ == "__main__":
    unittest.main()
