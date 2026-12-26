import unittest

from repo_ready.http_cache_validator_d26o8a_159 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

# Response received instantly at t=1000 and evaluated `elapsed` seconds later.
T0 = 1000


def evaluate(response, *, request=None, shared=False, elapsed=0, **kwargs):
    return evaluate_cache(
        request,
        response,
        shared=shared,
        date=T0,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_case_insensitive_names_and_whitespace(self) -> None:
        cc = parse_cache_control("  MAX-AGE=10 ,S-MaxAge=20,No-Store,PUBLIC ")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=3").max_age, 3)

    def test_oversized_delta_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", " ", "+5", "１２"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_directives_recorded_not_raised(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==3, ,=x')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = evaluate("max-age=abc")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("malformed response directive: max-age", decision.reasons)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        self.assertEqual(evaluate("max-age=60, s-maxage=-5").action, STORE_FRESH)
        self.assertEqual(
            evaluate("max-age=60, s-maxage=-5", shared=True).action, REVALIDATE
        )

    def test_malformed_age_header_ignored(self) -> None:
        decision = evaluate("max-age=60", age_header="-3")
        self.assertEqual(decision.current_age, 0)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertIn("malformed Age header ignored", decision.reasons)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=999), 10)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date=100, request_time=105, response_time=110, now=150, age_value=20
        )
        # corrected_initial_age = max(10, 20 + 5) = 25; resident_time = 40
        self.assertEqual(age, 65)

    def test_clock_skew_clamped(self) -> None:
        age = current_age(date=200, request_time=120, response_time=110, now=100)
        self.assertEqual(age, 0)

    def test_non_integer_times_rejected(self) -> None:
        for bad in (1.5, True, "10"):
            with self.subTest(date=bad), self.assertRaises(TypeError):
                current_age(date=bad, request_time=0, response_time=0, now=0)


class TestEvaluateCache(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate("max-age=60", elapsed=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_stale_without_window_revalidates(self) -> None:
        self.assertEqual(evaluate("max-age=60", elapsed=60).action, REVALIDATE)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(evaluate(header, shared=True, elapsed=50).action, STORE_FRESH)
        self.assertEqual(evaluate(header, shared=False, elapsed=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        decision = evaluate("max-age=600, immutable, public, no-store", elapsed=1)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(
            evaluate("max-age=600, no-cache, NO-STORE", shared=True).action, BYPASS
        )
        self.assertEqual(evaluate("max-age=600", request="no-store").action, BYPASS)

    def test_private_response_and_shared_cache(self) -> None:
        self.assertEqual(evaluate("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(evaluate("private, max-age=60").action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=60").action, REVALIDATE)
        self.assertEqual(evaluate("max-age=60", request="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, elapsed=30).action, STORE_FRESH)
        self.assertEqual(evaluate(header, elapsed=75).action, SERVE_STALE)
        self.assertEqual(evaluate(header, elapsed=90).action, SERVE_STALE)
        self.assertEqual(evaluate(header, elapsed=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked(self) -> None:
        self.assertEqual(
            evaluate("max-age=60, stale-while-revalidate=30, must-revalidate", elapsed=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            evaluate("s-maxage=60, stale-while-revalidate=30", shared=True, elapsed=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            evaluate(
                "max-age=60, stale-while-revalidate=30, proxy-revalidate",
                shared=True,
                elapsed=70,
            ).action,
            REVALIDATE,
        )

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(
            evaluate("max-age=600", request="max-age=0", elapsed=10).action, REVALIDATE
        )
        self.assertEqual(
            evaluate("max-age=600, immutable", request="max-age=0", elapsed=10).action,
            STORE_FRESH,
        )

    def test_age_header_counts_toward_age(self) -> None:
        decision = evaluate("max-age=60", age_header="50", elapsed=15)
        self.assertEqual(decision.current_age, 65)
        self.assertEqual(decision.action, REVALIDATE)

    def test_deterministic(self) -> None:
        first = evaluate("max-age=60, stale-while-revalidate=30", elapsed=70)
        second = evaluate("max-age=60, stale-while-revalidate=30", elapsed=70)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
