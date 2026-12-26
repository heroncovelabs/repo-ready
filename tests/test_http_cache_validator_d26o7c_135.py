import unittest

from repo_ready.http_cache_validator_d26o7c_135 import (
    ACTIONS,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public, "
            "must-revalidate, proxy-revalidate"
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
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", foo=bar')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)
        cc = parse_cache_control("max-age=5, max-age=-1")
        self.assertEqual((cc.max_age, cc.invalid), (5, ()))

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_dropped(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=abc",
            "max-age=1.5",
            "max-age=",
            "max-age",
            'max-age="10',
            "max-age=10s",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_directives_do_not_affect_others(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, public, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = evaluate("max-age=-1", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_malformed_swr_does_not_serve_stale(self) -> None:
        decision = evaluate("max-age=10, stale-while-revalidate=-3", age=11, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_garbage_header_does_not_crash(self) -> None:
        decision = evaluate('=,,"\\,max-age==3,;;', "max-age=oops", age=5, shared=True)
        self.assertIn(decision.action, ACTIONS)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-1"))
        self.assertIsNone(parse_age("3.5"))


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_action(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(evaluate(header, age=120, shared=True).action, "store_fresh")
        self.assertEqual(evaluate(header, age=120, shared=False).action, "revalidate")

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age(self) -> None:
        age = current_age(
            date_value=1000,
            request_time=1005,
            response_time=1010,
            now=1100,
            age_value=20,
        )
        # corrected initial age = max(10, 20 + 5) = 25; resident time = 90.
        self.assertEqual(age, 115)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1030)
        self.assertEqual(age, 30)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = evaluate("max-age=100", age=50, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (100, 50))

    def test_response_exactly_at_lifetime_is_stale(self) -> None:
        self.assertEqual(evaluate("max-age=100", age=100, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=1000, immutable, stale-while-revalidate=100, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(evaluate(header, age=0, shared=shared).action, "bypass")

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(evaluate("max-age=100", "no-store", age=0, shared=False).action, "bypass")

    def test_private_response(self) -> None:
        self.assertEqual(evaluate("private, max-age=100", age=0, shared=True).action, "bypass")
        self.assertEqual(
            evaluate("private, max-age=100", age=0, shared=False).action, "store_fresh"
        )

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(evaluate("no-cache, max-age=100", age=0, shared=False).action, "revalidate")
        self.assertEqual(evaluate("max-age=100", "no-cache", age=0, shared=False).action, "revalidate")

    def test_request_max_age(self) -> None:
        self.assertEqual(evaluate("max-age=100", "max-age=10", age=20, shared=False).action, "revalidate")
        self.assertEqual(
            evaluate("max-age=100", "max-age=30", age=20, shared=False).action, "store_fresh"
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        header = "max-age=100, immutable"
        self.assertEqual(evaluate(header, "no-cache", age=10, shared=False).action, "store_fresh")
        self.assertEqual(evaluate(header, "no-cache", age=200, shared=False).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(evaluate(header, age=59, shared=False).action, "store_fresh")
        self.assertEqual(evaluate(header, age=60, shared=False).action, "serve_stale")
        self.assertEqual(evaluate(header, age=90, shared=False).action, "serve_stale")
        self.assertEqual(evaluate(header, age=91, shared=False).action, "revalidate")

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(evaluate(header, age=110, shared=True).action, "serve_stale")
        self.assertEqual(evaluate(header, age=110, shared=False).action, "revalidate")

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(evaluate(header, age=70, shared=False).action, "revalidate")

    def test_proxy_revalidate_applies_to_shared_cache_only(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(evaluate(header, age=70, shared=True).action, "revalidate")
        self.assertEqual(evaluate(header, age=70, shared=False).action, "serve_stale")

    def test_decide_without_request(self) -> None:
        decision = decide(parse_cache_control("max-age=5"), age=1, shared=True)
        self.assertEqual(decision.action, "store_fresh")
        self.assertTrue(decision.reason)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-age=100")
        first = evaluate(*args, age=75, shared=True)
        self.assertEqual(first, evaluate(*args, age=75, shared=True))


if __name__ == "__main__":
    unittest.main()
