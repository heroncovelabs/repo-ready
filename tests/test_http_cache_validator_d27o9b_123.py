import unittest

from repo_ready.http_cache_validator_d27o9b_123 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, "
            "IMMUTABLE, No-Cache, NO-STORE, Private"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.public)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=3").max_age, 3)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", "1e3", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_value_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control(',,, = , "unterminated, max-age=1')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=1.5"
        self.assertEqual(decide(header, age=10, shared=True).action, REVALIDATE)
        self.assertEqual(decide(header, age=10, shared=False).action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=x", age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1030, date_value=995, age_value=3
        )
        # apparent 7, corrected age value 3 + 2 = 5 -> initial 7, resident 28
        self.assertEqual(age, 35)

    def test_clock_skew_and_negative_age_clamped(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1010, date_value=2000, age_value=-5
        )
        self.assertEqual(age, 10)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "public, max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, no-store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, age=0, shared=shared).action, BYPASS)
        self.assertEqual(decide("max-age=600", "no-store", age=0, shared=False).action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, no-store", age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(header, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60, no-cache", age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable(self) -> None:
        self.assertEqual(decide("max-age=60", "no-cache", age=0, shared=False).action, REVALIDATE)
        immutable = decide("max-age=60, immutable", "no-cache", age=0, shared=False)
        self.assertEqual(immutable.action, STORE_FRESH)
        stale = decide("max-age=60, immutable", "no-cache", age=90, shared=False)
        self.assertEqual(stale.action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=10", age=20, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=30", age=20, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, age=110, shared=False).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            decide(header, age=70, shared=True), decide(header, age=70, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
