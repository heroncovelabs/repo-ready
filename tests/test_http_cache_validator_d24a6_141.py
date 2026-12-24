import unittest

from repo_ready.http_cache_validator_d24a6_141 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    compute_freshness_lifetime,
    decide,
    parse_cache_control,
    parse_delta_seconds,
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())

    def test_huge_delta_seconds_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"}))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        for raw in (None, "", "-1", "1.0", "abc", "1e3", "²"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('==, "unterminated, max-age=abc')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=ten", shared=False, current_age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=60", "max-age=-1", shared=False, current_age=10)
        self.assertEqual(decision.action, STORE_FRESH)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(compute_freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(compute_freshness_lifetime(parse_cache_control("s-maxage=600"), shared=False), 0)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(compute_freshness_lifetime(cc, shared=True, expires=1300, date=1000), 300)
        self.assertEqual(compute_freshness_lifetime(cc, shared=True, expires=900, date=1000), 0)
        self.assertEqual(compute_freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            request_time=1000, response_time=1002, now=1100, age_value=10, date_value=995
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 98
        self.assertEqual(age, 110)

    def test_apparent_age_wins_over_age_header(self) -> None:
        age = compute_current_age(request_time=1000, response_time=1000, now=1000, date_value=900)
        self.assertEqual(age, 100)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_current_age(request_time=0, response_time=0, now=0, age_value=-1)
        with self.assertRaises(ValueError):
            compute_current_age(request_time=10, response_time=5, now=20)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", shared=False, current_age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, shared=True, current_age=120).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=120).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("no-store, max-age=600, immutable", None),
            ("max-age=600, stale-while-revalidate=60", "No-Store"),
            ("NO-STORE, no-cache, public", None),
        ):
            with self.subTest(response=response, request=request):
                decision = decide(response, request, shared=True, current_age=0)
                self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, current_age=0).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False, current_age=0).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, current_age=59).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, current_age=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=89).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, current_age=90).action, REVALIDATE)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", shared=False, current_age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "no-cache", shared=False, current_age=0).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = decide("max-age=600, immutable", "no-cache", shared=False, current_age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide("max-age=600, immutable", "no-cache", shared=False, current_age=601)
        self.assertEqual(stale.action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        decision = decide("max-age=600", "max-age=30", shared=False, current_age=31)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        first = decide(*args, shared=True, current_age=70)
        self.assertEqual(first, decide(*args, shared=True, current_age=70))
        self.assertEqual(first.reason, "response is within its stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
