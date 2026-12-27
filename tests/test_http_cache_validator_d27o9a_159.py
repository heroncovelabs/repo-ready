import unittest

from repo_ready.http_cache_validator_d27o9a_159 import (
    DELTA_SECONDS_MAX,
    CacheAction,
    CacheControl,
    compute_current_age,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_response_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Public, MAX-AGE=60, S-MaxAge=120, Stale-While-Revalidate=30, "
            "IMMUTABLE, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.must_revalidate)
        self.assertFalse(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_parses_request_directives(self) -> None:
        cc = parse_cache_control("No-Cache, no-store, max-age=0")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.max_age, 0)

    def test_qualified_field_lists_with_quoted_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-User", no-cache="Authorization"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("set-cookie", "x-user"))
        self.assertEqual(cc.no_cache_fields, ("authorization",))

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in ("max-age=-5", "max-age=1.5", "max-age=abc", "max-age=", "max-age"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_directives_do_not_hide_valid_ones(self) -> None:
        cc = parse_cache_control("s-maxage=-1, stale-while-revalidate=x, max-age=60, public")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_delta_seconds_overflow_is_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 5000), DELTA_SECONDS_MAX)
        self.assertEqual(parse_delta_seconds("0000000000005"), 5)
        self.assertIsNone(parse_delta_seconds(" 5"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, expires=1100.0, date=1000.0), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_invalid_freshness_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=1.5"), shared=False), 0)
        cc = parse_cache_control("s-maxage=-3, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = compute_current_age(
            request_time=1000.0, response_time=1002.0, now=1012.0, date=995.0, age="3"
        )
        # apparent 7 vs corrected 3 + 2 delay -> 7, plus 10s resident.
        self.assertEqual(age, 17)

    def test_age_header_dominates_when_larger(self) -> None:
        age = compute_current_age(request_time=1000.0, response_time=1001.0, now=1001.0, age="50")
        self.assertEqual(age, 51)

    def test_malformed_age_header_is_ignored(self) -> None:
        for raw in ("-10", "abc", "1.5", ""):
            with self.subTest(age=raw):
                age = compute_current_age(
                    request_time=1000.0, response_time=1000.0, now=1005.0, age=raw
                )
                self.assertEqual(age, 5)


class TestEvaluate(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = evaluate(parse_cache_control("max-age=60"), shared=False, current_age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(evaluate(cc, shared=True, current_age=50).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(cc, shared=False, current_age=50).action, CacheAction.REVALIDATE)

    def test_stale_s_maxage_forbids_serving_stale_in_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=10, stale-while-revalidate=60")
        self.assertEqual(evaluate(cc, shared=True, current_age=20).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("max-age=600, immutable, stale-while-revalidate=60, NO-STORE")
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = evaluate(cc, shared=shared, current_age=0)
                self.assertEqual(decision.action, CacheAction.BYPASS)
        request_no_store = parse_cache_control("no-store")
        decision = evaluate(
            parse_cache_control("max-age=600"), request_no_store, shared=False, current_age=0
        )
        self.assertEqual(decision.action, CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(evaluate(cc, shared=True, current_age=0).action, CacheAction.BYPASS)
        self.assertEqual(evaluate(cc, shared=False, current_age=0).action, CacheAction.STORE_FRESH)
        qualified = parse_cache_control('private="Set-Cookie", max-age=60')
        self.assertEqual(
            evaluate(qualified, shared=True, current_age=0).action, CacheAction.STORE_FRESH
        )

    def test_authorized_requests_need_explicit_shared_permission(self) -> None:
        plain = parse_cache_control("max-age=60")
        public = parse_cache_control("public, max-age=60")
        self.assertEqual(
            evaluate(plain, shared=True, current_age=0, authorization=True).action,
            CacheAction.BYPASS,
        )
        self.assertEqual(
            evaluate(public, shared=True, current_age=0, authorization=True).action,
            CacheAction.STORE_FRESH,
        )

    def test_no_cache_forces_revalidation(self) -> None:
        fresh = parse_cache_control("max-age=60")
        self.assertEqual(
            evaluate(parse_cache_control("no-cache, max-age=60"), shared=False, current_age=0).action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            evaluate(fresh, parse_cache_control("no-cache"), shared=False, current_age=0).action,
            CacheAction.REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(evaluate(cc, shared=False, current_age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(evaluate(cc, shared=False, current_age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(cc, shared=True, current_age=90).action, CacheAction.SERVE_STALE)
        self.assertEqual(evaluate(cc, shared=False, current_age=91).action, CacheAction.REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(evaluate(cc, shared=False, current_age=70).action, CacheAction.REVALIDATE)

    def test_immutable_ignores_request_max_age_while_fresh(self) -> None:
        request = parse_cache_control("max-age=0")
        normal = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            evaluate(normal, request, shared=False, current_age=5).action, CacheAction.REVALIDATE
        )
        self.assertEqual(
            evaluate(immutable, request, shared=False, current_age=5).action,
            CacheAction.STORE_FRESH,
        )

    def test_malformed_headers_are_handled_conservatively(self) -> None:
        response = parse_cache_control("max-age=-60, stale-while-revalidate=1.5")
        decision = evaluate(response, shared=False, current_age=0)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        request = parse_cache_control("max-age=soon")
        decision = evaluate(
            parse_cache_control("max-age=60"), request, shared=False, current_age=0
        )
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_negative_current_age_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate(CacheControl(), shared=False, current_age=-1)

    def test_action_values(self) -> None:
        self.assertEqual(
            sorted(action.value for action in CacheAction),
            ["bypass", "revalidate", "serve_stale", "store_fresh"],
        )


if __name__ == "__main__":
    unittest.main()
