import unittest

from repo_ready.http_cache_validator_d25o2_011 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NO_REQUEST = CacheControl()


def decide(response: str, age: int, *, request: str = "", **kwargs: bool) -> str:
    return decide_cache_action(
        parse_cache_control(request), parse_cache_control(response), age, **kwargs
    ).action


class TestParse(unittest.TestCase):
    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, "
            "no-store, immutable, private, public"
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

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=5", "max-age=99, private"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.private)

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Foo", private="X"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_large_value_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-1", "1.5", "abc", "+5", "1e3", '"'):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))

    def test_negative_and_non_integer_directives_recorded_as_invalid(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=soon")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, ("max-age", "s-maxage"))

    def test_invalid_first_occurrence_is_not_replaced(self) -> None:
        cc = parse_cache_control("max-age=abc, max-age=60")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==3, ,,=x')
        self.assertIsInstance(cc, CacheControl)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(decide("max-age=-1", 0), REVALIDATE)
        self.assertEqual(decide("max-age=ten", 0), REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=600, s-maxage=x", 10, shared=True), REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=x", 10), STORE_FRESH)

    def test_malformed_stale_while_revalidate_gives_no_window(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-30", 15), REVALIDATE)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_lifetime_without_directives_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_rfc_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1100, date_value=990, age_value=5
        )
        # apparent age 12 beats corrected Age 5 + 2; plus 98 seconds resident.
        self.assertEqual(age, 110)

    def test_current_age_uses_corrected_age_header(self) -> None:
        age = current_age(request_time=1000, response_time=1004, now=1010, age_value=30)
        self.assertEqual(age, 40)

    def test_current_age_clock_skew_clamped(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date_value=2000)
        self.assertEqual(age, 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide_cache_action(NO_REQUEST, parse_cache_control("max-age=60"), 30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))
        self.assertTrue(decision.is_fresh)

    def test_stale_at_exact_lifetime(self) -> None:
        self.assertEqual(decide("max-age=60", 60), REVALIDATE)

    def test_s_maxage_override_decides_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", 50, shared=True), STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", 50), REVALIDATE)
        self.assertEqual(decide("max-age=100, s-maxage=10", 50, shared=True), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        self.assertEqual(decide(response, 0), BYPASS)
        self.assertEqual(decide(response, 0, shared=True), BYPASS)
        self.assertEqual(decide("max-age=600, no-cache, NO-STORE", 0), BYPASS)
        self.assertEqual(decide("max-age=600", 0, request="no-store, no-cache"), BYPASS)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, 59), STORE_FRESH)
        self.assertEqual(decide(response, 75), SERVE_STALE)
        self.assertEqual(decide(response, 90), SERVE_STALE)
        self.assertEqual(decide(response, 91), REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60, stale-while-revalidate=30", 70), REVALIDATE)

    def test_private_response_shared_vs_private_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", 0, shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=60", 0), STORE_FRESH)

    def test_authenticated_request_in_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=60", 0, shared=True, authenticated=True), BYPASS)
        self.assertEqual(
            decide("public, max-age=60", 0, shared=True, authenticated=True), STORE_FRESH
        )
        self.assertEqual(decide("s-maxage=60", 0, shared=True, authenticated=True), STORE_FRESH)
        self.assertEqual(decide("max-age=60", 0, authenticated=True), STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", 0), REVALIDATE)

    def test_request_directives(self) -> None:
        self.assertEqual(decide("max-age=600", 10, request="no-cache"), REVALIDATE)
        self.assertEqual(decide("max-age=600", 10, request="max-age=5"), REVALIDATE)
        self.assertEqual(decide("max-age=600", 10, request="max-age=20"), STORE_FRESH)

    def test_immutable_fresh_ignores_request_revalidation(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide(response, 10, request="no-cache"), STORE_FRESH)
        self.assertEqual(decide(response, 10, request="max-age=0"), STORE_FRESH)
        self.assertEqual(decide(response, 700, request="no-cache"), REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        request = parse_cache_control("max-age=30")
        response = parse_cache_control("max-age=60, stale-while-revalidate=10")
        first = decide_cache_action(request, response, 65, shared=True)
        self.assertEqual(first, decide_cache_action(request, response, 65, shared=True))


if __name__ == "__main__":
    unittest.main()
