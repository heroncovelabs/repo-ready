import unittest

from repo_ready.http_cache_validator_d25o2_123 import (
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
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=500").max_age, 5)

    def test_huge_delta_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_deltas_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"}))

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, max-age=10").invalid, {"max-age"})

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        for bad in (None, "", "-5", "+5", "1e3", " 5", "5s"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=200.0, date=100.0), 0)
        self.assertEqual(decide("max-age=ten", age=0, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-30", age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=-1", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide('=,"unterminated, ===, max-age=="', age=0, shared=True)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1300.0, date=1000.0), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=900.0, date=1000.0), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            age_header="30", date=1000.0, request_time=1005.0, response_time=1010.0, now=1100.0
        )
        # corrected_initial_age = max(10, 30 + 5) = 35; resident_time = 90
        self.assertEqual(age, 125)

    def test_apparent_age_used_when_larger(self) -> None:
        age = current_age(
            age_header=None, date=900.0, request_time=1000.0, response_time=1000.0, now=1000.0
        )
        self.assertEqual(age, 100)

    def test_malformed_age_header_is_ignored(self) -> None:
        for bad in ("-10", "abc", "1.5"):
            age = current_age(
                age_header=bad, date=1000.0, request_time=1000.0, response_time=1000.0, now=1020.0
            )
            self.assertEqual(age, 20, bad)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_s_maxage_override_in_decision(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, immutable, stale-while-revalidate=60, no-store"
        self.assertEqual(decide(header, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide("max-age=600", "NO-STORE", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("no-cache, no-store", age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", age=0, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", age=60, shared=False).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        self.assertEqual(decide("max-age=600, immutable", "no-cache", age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=6, immutable", "no-cache", age=10, shared=False).action, REVALIDATE)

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

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, must-revalidate", age=70, shared=False).action,
            REVALIDATE,
        )
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(header, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(header, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=120")
        self.assertEqual(decide(*args, age=70, shared=True), decide(*args, age=70, shared=True))


if __name__ == "__main__":
    unittest.main()
