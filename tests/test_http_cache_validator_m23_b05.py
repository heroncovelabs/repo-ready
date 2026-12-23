import unittest

from repo_ready.http_cache_validator_m23_b05 import (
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

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_value_is_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_malformed_age_directives_are_recorded(self) -> None:
        for header in ("max-age=-1", "max-age=1.5", "max-age=abc", "max-age", "max-age="):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, x-ext"), CacheControl())


class TestAge(unittest.TestCase):
    def test_parse_age(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("4.2"))
        self.assertIsNone(parse_age(None))

    def test_current_age(self) -> None:
        # apparent age 5, corrected age 10 + 2 delay, resident 20.
        age = current_age(
            request_time=98, response_time=100, now=120, age_value=10, date_value=95
        )
        self.assertEqual(age, 32)

    def test_current_age_without_age_or_date(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_directive_makes_lifetime_zero(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=x"), shared=False), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=False, age=50).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        header = "max-age=600, no-cache, stale-while-revalidate=60, immutable, no-store"
        self.assertEqual(decide(header, shared=False, age=0).action, BYPASS)
        self.assertEqual(decide("max-age=600", "No-Store", shared=True, age=0).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", shared=False, age=0).action, REVALIDATE)

    def test_immutable_fresh_ignores_request_no_cache(self) -> None:
        self.assertEqual(
            decide("max-age=60, immutable", "no-cache", shared=False, age=10).action, STORE_FRESH
        )
        self.assertEqual(
            decide("max-age=60, immutable", "no-cache", shared=False, age=90).action, REVALIDATE
        )

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=5", shared=False, age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=-5", shared=False, age=0).action, REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age=91).action, REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1e3",
            "s-maxage=abc, max-age=",
            "stale-while-revalidate=-10, max-age=0",
            '",,,=',
            "=,=",
        ):
            with self.subTest(header=header):
                self.assertEqual(decide(header, shared=True, age=0).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", shared=True, age=75)
        second = decide("max-age=60, stale-while-revalidate=30", shared=True, age=75)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
