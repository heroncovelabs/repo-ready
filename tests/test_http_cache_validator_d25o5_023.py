import unittest

from repo_ready.http_cache_validator_d25o5_023 import (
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
    def test_all_directives_case_insensitive(self) -> None:
        parsed = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, "
            "No-Cache, NO-STORE, Immutable, Private"
        )
        self.assertEqual(
            parsed,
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
        self.assertEqual(parse_cache_control("  ,, "), CacheControl())

    def test_quoted_arguments_and_commas(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, X-Id", max-age="30"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.max_age, 30)
        self.assertEqual(parsed.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)
        parsed = parse_cache_control("max-age=abc, max-age=99")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.invalid, ("max-age",))

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, x-ext"), CacheControl())

    def test_large_values_clamped(self) -> None:
        parsed = parse_cache_control("max-age=99999999999999")
        self.assertEqual(parsed.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", "-5", "1.5", "abc", "+3", "1e3", "١", '"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_not_raised(self) -> None:
        parsed = parse_cache_control(
            "max-age=-1, s-maxage=2.5, stale-while-revalidate, no-store"
        )
        self.assertIsNone(parsed.max_age)
        self.assertIsNone(parsed.s_maxage)
        self.assertIsNone(parsed.stale_while_revalidate)
        self.assertTrue(parsed.no_store)
        self.assertEqual(
            parsed.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=ten", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=-3")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=x", age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for age_header in ("-4", "abc", "1.5"):
            with self.subTest(age_header=age_header):
                self.assertEqual(
                    current_age(
                        request_time=100,
                        response_time=100,
                        now=110,
                        age_header=age_header,
                    ),
                    10,
                )


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_drives_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_lifetime_directive(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc9111_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1050,
            date_value=990,
            age_header="5",
        )
        # apparent 12, corrected age value 5 + 2 = 7, resident 48.
        self.assertEqual(age, 60)

    def test_age_header_with_response_delay(self) -> None:
        age = current_age(
            request_time=1000, response_time=1004, now=1004, age_header="30"
        )
        self.assertEqual(age, 34)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=990, date_value=1100
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "public, max-age=600, stale-while-revalidate=60, immutable, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, age=0, shared=shared).action, BYPASS)
        self.assertEqual(
            decide("max-age=600, no-cache, NO-STORE", age=0, shared=False).action,
            BYPASS,
        )

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(
            decide("max-age=600", "no-store", age=0, shared=True).action, BYPASS
        )

    def test_private_bypasses_only_shared_cache(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide("max-age=600, no-cache, immutable", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(
            decide("max-age=600", "No-Cache", age=0, shared=False).action, REVALIDATE
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(
            decide("max-age=600", "max-age=30", age=40, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=600", "max-age=30", age=20, shared=False).action,
            STORE_FRESH,
        )

    def test_immutable_fresh_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        self.assertEqual(
            decide(header, "no-cache", age=10, shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide(header, "no-cache", age=700, shared=False).action, REVALIDATE
        )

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

    def test_negative_age_treated_as_zero(self) -> None:
        decision = decide("max-age=5", age=-100, shared=False)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = decide(*args, age=75, shared=True)
        self.assertEqual(first, decide(*args, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate")


if __name__ == "__main__":
    unittest.main()
