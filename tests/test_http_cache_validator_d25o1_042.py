import unittest

from repo_ready.http_cache_validator_d25o1_042 import (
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


class TestParseCacheControl(unittest.TestCase):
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('private="set-cookie, x-id", max-age="10", foo=bar')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate"
        )
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.s_maxage, 0)
        self.assertEqual(cc.stale_while_revalidate, 0)

    def test_garbage_values_do_not_raise(self) -> None:
        for header in ("max-age=abc", "max-age=", 'max-age="', "max-age=１０", "=,=="):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=ten")
        self.assertEqual(decide(response, shared=False, age=0).action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=-5")
        self.assertEqual(decide(response, request, shared=False, age=1).action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        for value in ("-1", "1.0", "", " ", None, True, -3, 2.0):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(response, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(response, shared=False, age=120).action, REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date_value=1000,
            request_time=1002,
            response_time=1005,
            now=1065,
            age_value="10",
        )
        # corrected initial age = max(5, 10 + 3) = 13; resident time = 60.
        self.assertEqual(age, 73)

    def test_invalid_age_header_is_ignored(self) -> None:
        for age_value in ("-4", "abc", None):
            with self.subTest(age_value=age_value):
                age = current_age(
                    date_value=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1030,
                    age_value=age_value,
                )
                self.assertEqual(age, 30)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        )
        self.assertEqual(decide(response, shared=False, age=0).action, BYPASS)
        request_no_store = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(fresh, request_no_store, shared=True, age=0).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(response, shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(response, shared=False, age=0).action, REVALIDATE)
        request = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(fresh, request, shared=False, age=0).action, REVALIDATE)

    def test_immutable_fresh_skips_request_revalidation(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(decide(response, request, shared=False, age=5).action, STORE_FRESH)
        self.assertEqual(decide(response, request, shared=False, age=600).action, REVALIDATE)

    def test_request_max_age_exceeded(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, request, shared=False, age=31).action, REVALIDATE)
        self.assertEqual(decide(response, request, shared=False, age=30).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(response, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(response, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(decide(response, shared=False, age=91).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(response, shared=True, age=61).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("s-maxage=10, stale-while-revalidate=5")
        decisions = {decide(response, shared=True, age=12) for _ in range(5)}
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions.pop().action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
