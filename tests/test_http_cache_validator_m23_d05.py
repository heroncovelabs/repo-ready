import unittest

from repo_ready.http_cache_validator_m23_d05 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_whitespace(self) -> None:
        cc = parse_cache_control(' max-age = "60" ,no-cache="Set-Cookie, Foo"')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)

    def test_first_duplicate_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, x-custom=1")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_parse_delta_seconds_rejects_bad_values(self) -> None:
        for value in (None, "", "-1", "1.5", "abc", "+5", "1e3", "٣"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_malformed_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="60, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-1", age=0, shared=False)
        self.assertEqual(decision.action, ACTION_REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_age_header_is_ignored(self) -> None:
        for age_value in ("-3", "abc", "2.5"):
            with self.subTest(age_value=age_value):
                age = current_age(
                    request_time=100, response_time=100, now=110, age_value=age_value
                )
                self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_missing_directives_give_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1050,
            date_value=990,
            age_value="5",
        )
        # apparent_age=12, corrected_age_value=5+2=7 -> initial 12, resident 48.
        self.assertEqual(age, 60)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=900, date_value=2000
        )
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, ACTION_STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, ACTION_REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in (
            "no-store, max-age=600, immutable",
            "max-age=600, no-cache, NO-STORE, stale-while-revalidate=60",
        ):
            with self.subTest(header=header):
                for shared in (True, False):
                    decision = decide(header, age=0, shared=shared)
                    self.assertEqual(decision.action, ACTION_BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", age=0, shared=False, request_header="no-store")
        self.assertEqual(decision.action, ACTION_BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, age=0, shared=True).action, ACTION_BYPASS)
        self.assertEqual(decide(header, age=0, shared=False).action, ACTION_STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        decision = decide("no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, ACTION_REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        expected = {
            59: ACTION_STORE_FRESH,
            60: ACTION_SERVE_STALE,
            89: ACTION_SERVE_STALE,
            90: ACTION_REVALIDATE,
        }
        for age, action in expected.items():
            with self.subTest(age=age):
                self.assertEqual(decide(header, age=age, shared=False).action, action)

    def test_stale_without_swr_revalidates(self) -> None:
        decision = decide("max-age=60", age=61, shared=True)
        self.assertEqual(decision.action, ACTION_REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 61)

    def test_request_directives_force_revalidation(self) -> None:
        header = "max-age=600"
        self.assertEqual(
            decide(header, age=10, shared=False, request_header="No-Cache").action,
            ACTION_REVALIDATE,
        )
        self.assertEqual(
            decide(header, age=10, shared=False, request_header="max-age=5").action,
            ACTION_REVALIDATE,
        )
        self.assertEqual(
            decide(header, age=10, shared=False, request_header="max-age=20").action,
            ACTION_STORE_FRESH,
        )

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        header = "max-age=600, immutable"
        fresh = decide(header, age=10, shared=False, request_header="no-cache")
        stale = decide(header, age=601, shared=False, request_header="no-cache")
        self.assertEqual(fresh.action, ACTION_STORE_FRESH)
        self.assertEqual(stale.action, ACTION_REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        header = "s-maxage=30, max-age=5, stale-while-revalidate=10"
        first = decide(header, age=35, shared=True)
        self.assertEqual(first, decide(header, age=35, shared=True))
        self.assertEqual(first.action, ACTION_SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
