import unittest

from repo_ready.http_cache_validator_d24e1_353 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST = CacheControl()


def action(response: str, *, age: int, shared: bool = False, request: str = "") -> CacheAction:
    return decide(
        parse_cache_control(request), parse_cache_control(response), shared=shared, age=age
    ).action


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="30", foo="a\\"b,c"')
        self.assertEqual(cc, CacheControl(private=True, max_age=30))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-ext=1, must-understand"), CacheControl())

    def test_overflow_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_malformed_values_recorded_and_zeroed(self) -> None:
        for value in ("-1", "1.5", "abc", "", "+5", " ", "１２"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertEqual(cc.max_age, 0)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_value(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-3")
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))
        self.assertEqual((cc.s_maxage, cc.stale_while_revalidate), (0, 0))

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(action("max-age=-60", age=0), CacheAction.REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        self.assertEqual(action("max-age=600, s-maxage=1e3", age=5, shared=True), CacheAction.REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertIsNone(parse_delta_seconds("-42"))
        self.assertIsNone(parse_delta_seconds(None))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires_lifetime=30), 30)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires_lifetime=-5), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date_value=995, age_header="3"
        )
        # apparent_age=7, corrected_age_value=3+2=5 -> initial 7, resident 8.
        self.assertEqual(age, 15)

    def test_malformed_age_header_ignored(self) -> None:
        age = current_age(request_time=0, response_time=1, now=4, age_header="-9")
        self.assertEqual(age, 4)

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=10, date_value=50), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_and_stale(self) -> None:
        self.assertEqual(action("max-age=60", age=59), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60", age=60), CacheAction.REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        self.assertEqual(action("max-age=10, s-maxage=100", age=50, shared=True), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=10, s-maxage=100", age=50), CacheAction.REVALIDATE)

    def test_no_store_precedence(self) -> None:
        for response in ("no-store, max-age=600, immutable", "NO-STORE, no-cache, public"):
            with self.subTest(response=response):
                self.assertEqual(action(response, age=0), CacheAction.BYPASS)
        self.assertEqual(action("max-age=600", age=0, request="no-store"), CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action("private, max-age=60", age=0, shared=True), CacheAction.BYPASS)
        self.assertEqual(action("private, max-age=60", age=0), CacheAction.STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", age=0), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", age=0, request="no-cache"), CacheAction.REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(action("max-age=600", age=20, request="max-age=10"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", age=5, request="max-age=10"), CacheAction.STORE_FRESH)

    def test_immutable_skips_request_no_cache_while_fresh(self) -> None:
        self.assertEqual(action("max-age=600, immutable", age=1, request="no-cache"), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=600, immutable", age=601, request="no-cache"), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, age=30), CacheAction.STORE_FRESH)
        self.assertEqual(action(response, age=60), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, age=89), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, age=90), CacheAction.REVALIDATE)

    def test_must_revalidate_disables_stale_serving(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(action(response, age=70), CacheAction.REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_for_shared(self) -> None:
        response = "s-maxage=60, max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, age=70, shared=True), CacheAction.REVALIDATE)
        self.assertEqual(action(response, age=70), CacheAction.SERVE_STALE)

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), shared=False, age=5)
        self.assertEqual(
            (decision.action, decision.freshness_lifetime, decision.current_age),
            (CacheAction.STORE_FRESH, 60, 5),
        )
        self.assertEqual(decision.action.value, "store_fresh")


if __name__ == "__main__":
    unittest.main()
