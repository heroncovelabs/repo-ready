import unittest

from repo_ready.http_cache_validator_d25o6b_159 import (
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
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC, Must-Revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_names(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_duplicate_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, x-custom=1, max-age=99")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_parse_delta_seconds_rejects_malformed(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "1e3", "+5", '"', '"-3"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_age_directives_are_recorded_without_crashing(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=soon"
        )
        self.assertEqual(
            cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.s_maxage, 0)
        self.assertIsNone(cc.stale_while_revalidate)

    def test_directive_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age, max-age=60")
        self.assertEqual(cc.max_age, 0)
        self.assertIn("max-age", cc.invalid)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide(None, "max-age=abc", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide(None, "max-age=10, stale-while-revalidate=-5", age=12, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=x", "max-age=100", age=5, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_garbage_header_does_not_crash(self) -> None:
        decision = decide("=,=;\x00", '"unterminated, =, max-age==5', age=1, shared=True)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_does_not_apply_to_private_cache(self) -> None:
        cc = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_uses_resident_time_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date_value=101)
        # corrected initial age = max(apparent 1, age 0 + delay 2) = 2; resident 48
        self.assertEqual(age, 50)

    def test_age_header_and_apparent_age(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=110, date_value=70, age_header="10"
        )
        self.assertEqual(age, 40)
        age = current_age(request_time=100, response_time=100, now=110, age_header="50")
        self.assertEqual(age, 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "2.5"):
            with self.subTest(header=header):
                age = current_age(
                    request_time=100, response_time=100, now=105, age_header=header
                )
                self.assertEqual(age, 5)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=200)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(None, "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            ("no-store", "max-age=600, public"),
            (None, "No-Store, no-cache"),
        ]
        for request, response in cases:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    decision = decide(request, response, age=0, shared=shared)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(None, header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(None, header, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        decision = decide(None, "no-cache, max-age=600, immutable", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=60", age=1, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=5", "max-age=60", age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=10", "max-age=60", age=10, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_skips_reload_revalidation(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", header, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=0", header, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", header, age=600, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(None, header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(None, header, age=89, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_respects_must_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(None, header, age=70, shared=False).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=30")
        first = decide(*args, age=70, shared=True)
        self.assertEqual(first, decide(*args, age=70, shared=True))
        self.assertTrue(first.reason)


if __name__ == "__main__":
    unittest.main()
