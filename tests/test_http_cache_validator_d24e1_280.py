import unittest

from repo_ready.http_cache_validator_d24e1_280 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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
        self.assertEqual(cc.invalid, frozenset())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, must-understand, max-age=3")
        self.assertEqual(cc, CacheControl(max_age=3))


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", " ", "１", '"-5"'):
            with self.subTest(value=value):
                cc = parse_cache_control(
                    f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}"
                )
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(
                    cc.invalid,
                    frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
                )

    def test_missing_value_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, frozenset({"max-age"}))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, ===, max-age=7')
        self.assertIsInstance(cc, CacheControl)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=100), 0)
        action = decide(CacheControl(), cc, shared=False, age=0, lifetime=0)
        self.assertEqual(action, CacheAction.REVALIDATE)

    def test_invalid_s_maxage_makes_response_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("s-maxage=abc, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=True, date=100, expires=160), 60)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=100, expires=50), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=95, age_value=3)
        # apparent_age=7, corrected_age_value=3+2=5, initial=7, resident=48
        self.assertEqual(age, 55)

    def test_negative_inputs_are_clamped(self) -> None:
        age = current_age(request_time=100, response_time=100, now=90, date=200, age_value=-5)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def _decide(self, request: str, response: str, *, shared: bool, age: int) -> CacheAction:
        response_cc = parse_cache_control(response)
        lifetime = freshness_lifetime(response_cc, shared=shared)
        return decide(
            parse_cache_control(request), response_cc, shared=shared, age=age, lifetime=lifetime
        )

    def test_fresh_response_is_served(self) -> None:
        self.assertEqual(
            self._decide("", "max-age=60", shared=False, age=10), CacheAction.STORE_FRESH
        )

    def test_s_maxage_override_changes_decision_for_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=600"
        self.assertEqual(self._decide("", response, shared=True, age=100), CacheAction.STORE_FRESH)
        self.assertEqual(self._decide("", response, shared=False, age=100), CacheAction.REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        response = "no-store, max-age=600, s-maxage=600, immutable, public, no-cache"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(
                    self._decide("", response, shared=shared, age=0), CacheAction.BYPASS
                )
        self.assertEqual(
            self._decide("NO-STORE", "max-age=600", shared=False, age=0), CacheAction.BYPASS
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(self._decide("", response, shared=True, age=0), CacheAction.BYPASS)
        self.assertEqual(self._decide("", response, shared=False, age=0), CacheAction.STORE_FRESH)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            self._decide("", "no-cache, max-age=600, immutable", shared=False, age=0),
            CacheAction.REVALIDATE,
        )

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(
            self._decide("no-cache", "max-age=600", shared=False, age=0), CacheAction.REVALIDATE
        )
        self.assertEqual(
            self._decide("no-cache", "max-age=600, immutable", shared=False, age=0),
            CacheAction.STORE_FRESH,
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(
            self._decide("max-age=5", "max-age=600", shared=False, age=10), CacheAction.REVALIDATE
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self._decide("", response, shared=True, age=59), CacheAction.STORE_FRESH)
        self.assertEqual(self._decide("", response, shared=True, age=60), CacheAction.SERVE_STALE)
        self.assertEqual(self._decide("", response, shared=True, age=90), CacheAction.SERVE_STALE)
        self.assertEqual(self._decide("", response, shared=True, age=91), CacheAction.REVALIDATE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            self._decide("", "max-age=60, stale-while-revalidate=-1", shared=True, age=61),
            CacheAction.REVALIDATE,
        )

    def test_action_values(self) -> None:
        self.assertEqual(
            [action.value for action in CacheAction],
            ["store_fresh", "revalidate", "serve_stale", "bypass"],
        )


if __name__ == "__main__":
    unittest.main()
