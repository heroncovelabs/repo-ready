import unittest

from repo_ready.http_cache_validator_d26o8a_147 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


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
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_empty_values_are_invalid(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_missing_value_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, {"max-age"})
        self.assertEqual(parse_cache_control("max-age=").invalid, {"max-age"})

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('=, "unterminated, max-age==3, ,,=')
        self.assertIsInstance(cc, CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-3", "+3", "1e3", "4.0", "x"):
            self.assertIsNone(parse_delta_seconds(bad))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        lifetime = freshness_lifetime(response, shared=False, date=0, expires=600)
        self.assertEqual(lifetime, 0)
        decision = decide(response, shared=False, lifetime=lifetime, age=1)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            parse_cache_control("max-age=soon"),
            shared=False,
            lifetime=600,
            age=1,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=110, age_header="-50"
        )
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        kwargs = {"request_time": 0, "response_time": 0, "now": 300}
        shared = evaluate(header, shared=True, **kwargs)
        private = evaluate(header, shared=False, **kwargs)
        self.assertEqual(shared.action, STORE_FRESH)
        self.assertEqual(shared.freshness_lifetime, 600)
        self.assertEqual(private.action, REVALIDATE)
        self.assertEqual(private.freshness_lifetime, 60)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=100, expires=400), 300
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=400, expires=100), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100,
            response_time=102,
            now=150,
            date=95,
            age_header="10",
        )
        # corrected_initial_age = max(102 - 95, 10 + 2) = 12; resident = 48
        self.assertEqual(age, 60)

    def test_clock_skew_does_not_produce_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=500)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, immutable, public")
        decision = decide(response, shared=False, lifetime=600, age=0)
        self.assertEqual(decision.action, BYPASS)
        decision = decide(
            parse_cache_control("max-age=600"),
            parse_cache_control("no-store, no-cache"),
            shared=True,
            lifetime=600,
            age=0,
        )
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        response = parse_cache_control("no-store, stale-while-revalidate=100")
        decision = decide(response, shared=False, lifetime=0, age=5)
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(
            decide(response, shared=True, lifetime=60, age=0).action, BYPASS
        )
        self.assertEqual(
            decide(response, shared=False, lifetime=60, age=0).action, STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        decision = decide(response, shared=False, lifetime=600, age=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        plain = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide(plain, request, shared=False, lifetime=600, age=10).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(immutable, request, shared=False, lifetime=600, age=10).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide(immutable, request, shared=False, lifetime=600, age=700).action,
            REVALIDATE,
        )

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(
            decide(response, request, shared=False, lifetime=600, age=10).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide(response, request, shared=False, lifetime=600, age=31).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        actions = [
            decide(response, shared=False, lifetime=60, age=age).action
            for age in (59, 60, 90, 91)
        ]
        self.assertEqual(actions, [STORE_FRESH, SERVE_STALE, SERVE_STALE, REVALIDATE])

    def test_stale_without_swr_revalidates(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(response, shared=False, lifetime=60, age=61)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 61))

    def test_evaluate_is_deterministic(self) -> None:
        kwargs = {
            "shared": True,
            "request_time": 0,
            "response_time": 1,
            "now": 70,
            "age_header": "5",
        }
        header = "S-MaxAge=60, Stale-While-Revalidate=20"
        first = evaluate(header, **kwargs)
        self.assertEqual(first, evaluate(header, **kwargs))
        self.assertEqual(first.action, SERVE_STALE)
        self.assertEqual(first.current_age, 75)


if __name__ == "__main__":
    unittest.main()
