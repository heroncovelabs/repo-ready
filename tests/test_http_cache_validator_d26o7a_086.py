import unittest

from repo_ready.http_cache_validator_d26o7a_086 import (
    DELTA_SECONDS_CAP,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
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

    def test_empty_and_missing_headers_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, frozenset())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_first_valid_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, DELTA_SECONDS_CAP)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )
        self.assertEqual(parse_cache_control("max-age").invalid, {"max-age"})
        self.assertEqual(parse_cache_control("max-age=").invalid, {"max-age"})

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "7" '), 7)
        for bad in (None, "", "-3", "+3", "1e3", "3.0", "ten", " 1 2"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-60", shared=False), 0)
        decision = decide_cache_action(None, "max-age=abc", age=0, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=-5", "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for age_value in ("-10", "abc", "1.5", -10):
            self.assertEqual(
                current_age(
                    request_time=100, response_time=100, now=130, age_value=age_value
                ),
                30,
            )


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(freshness_lifetime(header, shared=True), 600)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_no_freshness_information_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        # apparent_age = 5, corrected_age_value = 20 + 2, resident_time = 100
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1102,
            date_value=997,
            age_value="20",
        )
        self.assertEqual(age, 122)

    def test_current_age_uses_apparent_age_when_larger(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1010, date_value=950
        )
        self.assertEqual(age, 60)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=59, shared=True)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_stale_response_is_revalidated(self) -> None:
        decision = decide_cache_action(None, "max-age=60", age=60, shared=True)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(
            decide_cache_action(None, header, age=50, shared=True).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action(None, header, age=50, shared=False).action,
            "revalidate",
        )

    def test_no_store_takes_precedence_over_everything(self) -> None:
        response = "max-age=600, s-maxage=600, immutable, public, no-store"
        for shared in (True, False):
            decision = decide_cache_action(None, response, age=0, shared=shared)
            self.assertEqual(decision.action, "bypass")
        decision = decide_cache_action("No-Store", "max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, "bypass")
        decision = decide_cache_action(None, "no-cache, no-store", age=0, shared=True)
        self.assertEqual(decision.action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=True).action, "bypass"
        )
        self.assertEqual(
            decide_cache_action(None, response, age=0, shared=False).action,
            "store_fresh",
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide_cache_action(None, "no-cache, max-age=60", age=0, shared=False).action,
            "revalidate",
        )
        self.assertEqual(
            decide_cache_action("no-cache", "max-age=60", age=0, shared=False).action,
            "revalidate",
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        decision = decide_cache_action("max-age=5", "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_immutable_fresh_response_ignores_request_reload(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(
            decide_cache_action("no-cache", response, age=10, shared=False).action,
            "store_fresh",
        )
        self.assertEqual(
            decide_cache_action("no-cache", response, age=700, shared=False).action,
            "revalidate",
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        actions = [
            decide_cache_action(None, response, age=age, shared=True).action
            for age in (59, 60, 90, 91)
        ]
        self.assertEqual(actions, ["store_fresh", "serve_stale", "serve_stale", "revalidate"])

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        cases = [
            ("max-age=60, stale-while-revalidate=30, must-revalidate", False),
            ("max-age=60, stale-while-revalidate=30, proxy-revalidate", True),
            ("s-maxage=60, stale-while-revalidate=30", True),
        ]
        for response, shared in cases:
            decision = decide_cache_action(None, response, age=70, shared=shared)
            self.assertEqual(decision.action, "revalidate", response)
        decision = decide_cache_action(
            None, "max-age=60, stale-while-revalidate=30, proxy-revalidate",
            age=70, shared=False,
        )
        self.assertEqual(decision.action, "serve_stale")

    def test_request_no_cache_blocks_serving_stale(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        decision = decide_cache_action("no-cache", response, age=70, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_decisions_are_deterministic(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        first = decide_cache_action(None, response, age=70, shared=True)
        second = decide_cache_action(None, parse_cache_control(response), age=70, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
