import unittest

from repo_ready.http_cache_validator_d25o6a_059 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)

T0 = 1_700_000_000.0


def _decide(request: str, response: str, *, shared: bool, elapsed: float, **kwargs):
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
    )


def _action(request: str, response: str, *, shared: bool = False, elapsed: float = 0) -> str:
    return _decide(request, response, shared=shared, elapsed=elapsed).action


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored_and_first_valid_age_wins(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=10, max-age=99, must-understand")
        self.assertEqual(cc.max_age, 10)

    def test_large_delta_seconds_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, max-age, s-maxage="
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed,
            ("max-age", "s-maxage", "stale-while-revalidate", "max-age", "s-maxage"),
        )

    def test_non_ascii_digits_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age=١٢").malformed, ("max-age",))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = _decide("", "max-age=-1", shared=False, elapsed=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed", decision.reasons[0])

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        response = "max-age=60, s-maxage=oops"
        self.assertEqual(_action("", response, shared=False, elapsed=10), STORE_FRESH)
        self.assertEqual(_action("", response, shared=True, elapsed=10), REVALIDATE)

    def test_malformed_age_header(self) -> None:
        self.assertEqual(parse_age_header("42"), 42)
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("4.2"))
        self.assertIsNone(parse_age_header(None))


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = "max-age=60, s-maxage=300"
        self.assertEqual(_action("", response, shared=True, elapsed=120), STORE_FRESH)
        self.assertEqual(_action("", response, shared=False, elapsed=120), REVALIDATE)

    def test_expires_fallback_and_no_heuristic(self) -> None:
        empty = CacheControl()
        self.assertEqual(freshness_lifetime(empty, shared=False, expires=T0 + 90, date=T0), 90)
        self.assertEqual(freshness_lifetime(empty, shared=False, expires=T0 - 5, date=T0), 0)
        self.assertEqual(freshness_lifetime(empty, shared=False), 0)

    def test_current_age_rfc_9111_calculation(self) -> None:
        age = current_age(
            request_time=T0,
            response_time=T0 + 2,
            now=T0 + 12,
            date=T0 - 3,
            age=4,
        )
        # apparent_age=5, corrected_age_value=4+2=6, resident_time=10
        self.assertEqual(age, 16)

    def test_current_age_without_date_or_age(self) -> None:
        self.assertEqual(current_age(request_time=T0, response_time=T0, now=T0 + 7), 7)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = _decide("", "max-age=60", shared=True, elapsed=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, s-maxage=600, stale-while-revalidate=60, immutable, no-store"
        self.assertEqual(_action("", response, shared=True), BYPASS)
        self.assertEqual(_action("no-store", "max-age=600"), BYPASS)
        self.assertEqual(_action("", "no-cache, NO-STORE"), BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_action("", "private, max-age=60", shared=True), BYPASS)
        self.assertEqual(_action("", "private, max-age=60", shared=False), STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(_action("", "no-cache, max-age=60"), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(_action("", response, shared=True, elapsed=70), SERVE_STALE)
        self.assertEqual(_action("", response, shared=True, elapsed=90), REVALIDATE)
        self.assertEqual(_action("", "max-age=60", shared=True, elapsed=70), REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(_action("no-cache", "max-age=60"), REVALIDATE)
        self.assertEqual(_action("no-cache", "max-age=60, immutable"), STORE_FRESH)
        self.assertEqual(_action("no-cache", "max-age=60, immutable", elapsed=61), REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(_action("max-age=10", "max-age=60", elapsed=20), REVALIDATE)
        self.assertEqual(_action("max-age=30", "max-age=60", elapsed=20), STORE_FRESH)

    def test_age_header_contributes_to_staleness(self) -> None:
        decision = _decide("", "max-age=60", shared=True, elapsed=10, age=55)
        self.assertEqual(decision.current_age, 65)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = _decide("", "max-age=60, stale-while-revalidate=30", shared=True, elapsed=70)
        second = _decide("", "max-age=60, stale-while-revalidate=30", shared=True, elapsed=70)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
