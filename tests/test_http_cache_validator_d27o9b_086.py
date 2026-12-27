import unittest

from repo_ready.http_cache_validator_d27o9b_086 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, x-custom=1, must-understand")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_delta_value_is_rejected(self) -> None:
        for header in ("max-age", "max-age=", 'max-age=""', "max-age=+5"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("3.5"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_no_directives_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_malformed_max_age_means_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_uses_age_header_and_response_delay(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date_value=1001, age_value=5
        )
        # corrected_initial_age = max(1, 5 + 2) = 7; resident_time = 8
        self.assertEqual(age, 15)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date_value=970)
        self.assertEqual(age, 30)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date_value=2000)
        self.assertEqual(age, 0)

    def test_rejects_out_of_order_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=0, age_value=-1)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_s_maxage_override_changes_action(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide(cc, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, immutable, public, no-cache")
        self.assertEqual(decide(cc, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            age=0,
            shared=False,
            request=parse_cache_control("No-Store"),
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_only_bypasses_shared_cache(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_authorized_request_in_shared_cache(self) -> None:
        plain = parse_cache_control("max-age=60")
        public = parse_cache_control("public, max-age=60")
        self.assertEqual(decide(plain, age=0, shared=True, authorized=True).action, BYPASS)
        self.assertEqual(
            decide(public, age=0, shared=True, authorized=True).action, STORE_FRESH
        )
        self.assertEqual(
            decide(plain, age=0, shared=False, authorized=True).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, REVALIDATE)

    def test_request_max_age_forces_revalidation(self) -> None:
        cc = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=0")
        decision = decide(cc, age=5, shared=False, request=request)
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        request = parse_cache_control("no-cache")
        immutable = parse_cache_control("max-age=600, immutable")
        mutable = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(immutable, age=10, shared=False, request=request).action, STORE_FRESH
        )
        self.assertEqual(
            decide(mutable, age=10, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(immutable, age=700, shared=False, request=request).action, REVALIDATE
        )

    def test_malformed_headers_never_crash(self) -> None:
        for header in ("max-age=-1", "max-age=1e3", 's-maxage="x', "=,=,=", '"""'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                decision = decide(cc, age=0, shared=True)
                self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_max_age_with_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=ten, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=10, shared=False).action, SERVE_STALE)

    def test_rejects_negative_age(self) -> None:
        with self.assertRaises(ValueError):
            decide(CacheControl(), age=-1, shared=False)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("s-maxage=30, stale-while-revalidate=10")
        self.assertEqual(decide(cc, age=35, shared=True), decide(cc, age=35, shared=True))


if __name__ == "__main__":
    unittest.main()
