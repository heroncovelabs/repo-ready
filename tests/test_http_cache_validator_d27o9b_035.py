import unittest

from repo_ready.http_cache_validator_d27o9b_035 import (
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


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="90", foo=bar')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.malformed, ())

    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_and_duplicates_are_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("9" * 20), 2**31)
        for bad in (None, "", "-1", "+1", "1e3", "1.0", "١", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1010,
            date_value=995,
            age_value="3",
        )
        # apparent_age = 7, corrected_age_value = 3 + 2 = 5, resident = 8.
        self.assertEqual(age, 15)

    def test_invalid_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1004, age_value="-7"
        )
        self.assertEqual(age, 4)

    def test_age_header_dominates_clock_skew(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1001,
            now=1001,
            date_value=1100,
            age_value=20,
        )
        self.assertEqual(age, 21)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date_value=100, expires=400), 300
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date_value=400, expires=100), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_max_age_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date_value=0, expires=500), 0
        )

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_action(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(cc, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, no-cache, max-age=600, stale-while-revalidate=60, immutable"
        )
        self.assertEqual(decide(response, shared=False, age=0).action, BYPASS)
        request = parse_cache_control("No-Store")
        fresh = parse_cache_control("max-age=600")
        decision = decide(fresh, request, shared=True, age=0)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reason, "no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(cc, shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(response, shared=False, age=0).action, REVALIDATE)
        request = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(fresh, request, shared=False, age=0).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide(immutable, request, shared=False, age=10).action, STORE_FRESH
        )
        self.assertEqual(
            decide(immutable, request, shared=False, age=700).action, REVALIDATE
        )

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        young = decide(response, request, shared=False, age=20)
        old = decide(response, request, shared=False, age=40)
        self.assertEqual(young.action, STORE_FRESH)
        self.assertEqual(old.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=91).action, REVALIDATE)

    def test_must_revalidate_disables_serve_stale(self) -> None:
        cc = parse_cache_control(
            "max-age=60, stale-while-revalidate=30, must-revalidate"
        )
        self.assertEqual(decide(cc, shared=False, age=70).action, REVALIDATE)

    def test_malformed_headers_never_crash(self) -> None:
        for header in (
            "max-age=-60",
            "max-age=abc, stale-while-revalidate=-1",
            "s-maxage=1.5, max-age=",
            '=, ,"unterminated, max-age=5',
            "max-age=10, max-age=10",
        ):
            decision = decide(parse_cache_control(header), shared=True, age=0)
            self.assertIn(decision.action, (REVALIDATE, BYPASS), header)

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-60, stale-while-revalidate=10")
        decision = decide(cc, shared=False, age=5)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, SERVE_STALE)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide(parse_cache_control("max-age=5"), shared=False, age=-3)
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
