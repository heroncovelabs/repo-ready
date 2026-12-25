import unittest

from repo_ready.http_cache_validator_d25o1_167 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_DIRECTIVES = CacheControl()


def decide(response: str, *, age: int, shared: bool, request: str = ""):
    return decide_cache_action(
        parse_cache_control(request),
        parse_cache_control(response),
        current_age=age,
        shared=shared,
    )


class TestParse(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(" , ,"), NO_DIRECTIVES)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, MAX-AGE=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), NO_DIRECTIVES)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_malformed_deltas_are_recorded_not_raised(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "١"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_delta_directive_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5, public")
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.public)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        response = parse_cache_control("s-maxage=-1, max-age=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)


class TestAgeAndLifetime(unittest.TestCase):
    def test_current_age(self) -> None:
        age = compute_current_age(
            age_value=10, date_value=100, request_time=98, response_time=102, now=150
        )
        # corrected_initial_age = max(2, 10 + 4) = 14; resident_time = 48
        self.assertEqual(age, 62)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = compute_current_age(
            age_value=0, date_value=500, request_time=100, response_time=100, now=100
        )
        self.assertEqual(age, 0)

    def test_s_maxage_overrides_max_age_only_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide("max-age=60, s-maxage=300", age=120, shared=True).action, ACTION_STORE_FRESH)
        self.assertEqual(decide("max-age=60, s-maxage=300", age=120, shared=False).action, ACTION_REVALIDATE)

    def test_no_explicit_lifetime_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=True), 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, ACTION_STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_no_store_takes_precedence(self) -> None:
        self.assertEqual(
            decide("no-store, no-cache, max-age=60, immutable", age=0, shared=False).action,
            ACTION_BYPASS,
        )
        self.assertEqual(decide("max-age=60", age=0, shared=True, request="No-Store").action, ACTION_BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, ACTION_BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, ACTION_STORE_FRESH)
        self.assertEqual(decide("public, max-age=60", age=0, shared=True).action, ACTION_STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0, shared=False).action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=60", age=0, shared=False, request="no-cache").action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, ACTION_STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, ACTION_SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, ACTION_SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=70, shared=False).action, ACTION_REVALIDATE)

    def test_request_max_age_limits_fresh_response(self) -> None:
        self.assertEqual(decide("max-age=600", age=120, shared=False, request="max-age=60").action, ACTION_REVALIDATE)
        self.assertEqual(decide("max-age=600", age=30, shared=False, request="max-age=60").action, ACTION_STORE_FRESH)

    def test_immutable_fresh_response_skips_reload_revalidation(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide(header, age=120, shared=False, request="no-cache").action, ACTION_STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False, request="max-age=0").action, ACTION_STORE_FRESH)
        self.assertEqual(decide(header, age=700, shared=False, request="no-cache").action, ACTION_REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", age=70, shared=True)
        second = decide("max-age=60, stale-while-revalidate=30", age=70, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
