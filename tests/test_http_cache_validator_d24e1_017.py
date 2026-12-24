import unittest

from repo_ready.http_cache_validator_d24e1_017 import (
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
    def test_parses_all_directives(self) -> None:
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="60", private="Set-Cookie, X-Token", no-store')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_store)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=3").max_age, 3)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedDirectiveTest(unittest.TestCase):
    def test_rejects_malformed_age_values(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", " ", "1e3", '"7'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, frozenset({"max-age"}))

    def test_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertEqual(cc.invalid, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_other_directives_survive_malformed_ones(self) -> None:
        cc = parse_cache_control("max-age=-5, public, s-maxage=30")
        self.assertTrue(cc.public)
        self.assertEqual(cc.s_maxage, 30)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertIsNone(parse_delta_seconds("-42"))
        self.assertIsNone(parse_delta_seconds("4.2"))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=abc", shared=False), 0)
        decision = decide(None, "max-age=-1", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn("malformed max-age", decision.reasons)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        response = "max-age=60, s-maxage=1.5"
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide(None, response, age=10, shared=True).action, REVALIDATE)
        self.assertEqual(decide(None, response, age=10, shared=False).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        decision = decide(None, "max-age=10, stale-while-revalidate=x", age=11, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)

    def test_s_maxage_alone(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=30", shared=True), 30)
        self.assertEqual(freshness_lifetime("s-maxage=30", shared=False), 0)

    def test_falls_back_to_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(None, shared=False, expires=900, date=1000), 0)
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, expires=1100, date=1000), 5
        )

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            date=995, request_time=998, response_time=1000, now=1030, age_value=10
        )
        # corrected_initial_age = max(5, 10 + 2) = 12; resident_time = 30
        self.assertEqual(age, 42)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(date=900, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 100)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(
            date=2000, request_time=1000, response_time=1000, now=990, age_value=-5
        )
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, response, age=50, shared=False).action, REVALIDATE)

    def test_s_maxage_forbids_serving_stale_in_shared_cache(self) -> None:
        response = "s-maxage=10, max-age=10, stale-while-revalidate=60"
        shared = decide(None, response, age=20, shared=True)
        self.assertEqual(shared.action, REVALIDATE)
        self.assertIn("s-maxage forbids serving stale", shared.reasons)
        self.assertEqual(decide(None, response, age=20, shared=False).action, SERVE_STALE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(None, response, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)
                self.assertEqual(decision.reasons, ("response no-store",))

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("NO-STORE", "max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(decide(None, "no-cache, no-store", age=0, shared=False).action, BYPASS)

    def test_private_bypasses_only_shared_cache(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(decide(None, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(None, response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide(None, "no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600", age=0, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_accepted_age(self) -> None:
        too_old = decide("max-age=10", "max-age=600", age=20, shared=False)
        self.assertEqual(too_old.action, REVALIDATE)
        young_enough = decide("max-age=30", "max-age=600", age=20, shared=False)
        self.assertEqual(young_enough.action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=-1", "max-age=600", age=20, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=0", response, age=10, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, response, age=700, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        inside = decide(None, response, age=80, shared=False)
        self.assertEqual(inside.action, SERVE_STALE)
        self.assertEqual(inside.reasons, ("stale", "within stale-while-revalidate"))
        self.assertEqual(decide(None, response, age=90, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", response, age=70, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_with_no_cache_response(self) -> None:
        response = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=70, shared=False).action, REVALIDATE)

    def test_accepts_parsed_directives(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), response, age=1, shared=False).action, STORE_FRESH)

    def test_decision_is_deterministic(self) -> None:
        args = ("no-transform", "MAX-AGE=60, Stale-While-Revalidate=10")
        first = decide(*args, age=65, shared=True)
        self.assertEqual(first, decide(*args, age=65, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
