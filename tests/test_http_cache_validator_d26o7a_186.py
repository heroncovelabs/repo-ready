import unittest

from repo_ready.http_cache_validator_d26o7a_186 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    current_age,
    decide_cache_action,
    evaluate,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseDirectivesTests(unittest.TestCase):
    def test_max_age_parsed(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertIsNone(cc.s_maxage)

    def test_directive_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self):
        cc = parse_cache_control("max-age=5, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_private_public_parsed(self):
        self.assertTrue(parse_cache_control("immutable").immutable)
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertTrue(parse_cache_control("Public").public)

    def test_private_with_field_argument_is_flag(self):
        cc = parse_cache_control('private="Set-Cookie", max-age=3')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 3)

    def test_quoted_numeric_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=7, x")
        self.assertEqual(cc.max_age, 7)
        self.assertFalse(cc.malformed)

    def test_none_and_empty_header(self):
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control("").malformed, frozenset())

    def test_iterable_of_header_values_joined(self):
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_value_above_2_31_clamped(self):
        cc = parse_cache_control(f"max-age={2**31 + 1000}")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), MAX_DELTA_SECONDS)

    def test_value_exactly_2_31_kept(self):
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=1.5", "max-age=abc", "max-age=+5", "max-age=1e3", "max-age=0x10"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_missing_value_is_malformed(self):
        for raw in ("max-age", "max-age=", 'max-age=""', "s-maxage= "):
            with self.subTest(raw=raw):
                name = "s-maxage" if raw.startswith("s-") else "max-age"
                self.assertTrue(parse_cache_control(raw).is_malformed(name))

    def test_conflicting_duplicates_are_malformed(self):
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.is_malformed("max-age"))

    def test_identical_duplicates_are_fine(self):
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)

    def test_malformed_stale_while_revalidate(self):
        cc = parse_cache_control("stale-while-revalidate=-3")
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.is_malformed("stale-while-revalidate"))

    def test_parse_delta_seconds_rejects_bad_input(self):
        for raw in (None, "", "-1", " ", "1 2", '"-5"', "5s"):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_delta_seconds(raw))

    def test_malformed_age_header_treated_as_maximum_age(self):
        self.assertEqual(current_age("-4", 0), MAX_DELTA_SECONDS)
        self.assertEqual(current_age("junk", 10), MAX_DELTA_SECONDS + 10)

    def test_malformed_age_header_is_never_fresh(self):
        d = evaluate(None, "max-age=60", shared=False, age_header="-1")
        self.assertNotEqual(d.action, CacheAction.STORE_FRESH)

    def test_negative_resident_seconds_treated_as_zero(self):
        self.assertEqual(current_age(None, -50), 0)


class FreshnessLifetimeTests(unittest.TestCase):
    def test_max_age_used_by_private_cache(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_only_in_shared_cache(self):
        cc = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)
        self.assertIsNone(freshness_lifetime(cc, shared=False))

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_max_age_gives_zero(self):
        cc = parse_cache_control("max-age=oops")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_explicit_lifetime_is_none(self):
        self.assertIsNone(freshness_lifetime(parse_cache_control("no-cache"), shared=True))

    def test_s_maxage_above_limit_clamped(self):
        cc = parse_cache_control(f"s-maxage={2**40}")
        self.assertEqual(freshness_lifetime(cc, shared=True), 2**31)


class CurrentAgeTests(unittest.TestCase):
    def test_age_header_plus_resident_time(self):
        self.assertEqual(current_age("30", 12), 42)

    def test_no_age_header(self):
        self.assertEqual(current_age(None, 7), 7)


class DecisionTests(unittest.TestCase):
    def test_fresh_response_stored_fresh(self):
        d = evaluate(None, "max-age=60", shared=False, resident_seconds=10)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)

    def test_stale_without_swr_revalidates(self):
        d = evaluate(None, "max-age=60", shared=False, resident_seconds=60)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_no_freshness_information_revalidates(self):
        d = evaluate(None, "public", shared=True)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_s_maxage_override_in_shared_cache_decision(self):
        # max-age=60 would still be fresh at age 30, but s-maxage=10 is not.
        shared = evaluate(None, "max-age=60, s-maxage=10", shared=True, resident_seconds=30)
        private = evaluate(None, "max-age=60, s-maxage=10", shared=False, resident_seconds=30)
        self.assertEqual(shared.action, CacheAction.REVALIDATE)
        self.assertEqual(private.action, CacheAction.STORE_FRESH)

    def test_malformed_s_maxage_makes_shared_response_stale(self):
        # Falling back to max-age=60 would make age 5 fresh; it must not.
        d = evaluate(None, "max-age=60, s-maxage=bad", shared=True, resident_seconds=5)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_malformed_s_maxage_in_shared_cache_with_swr_serves_stale(self):
        d = evaluate(
            None,
            "max-age=60, s-maxage=bad, stale-while-revalidate=30",
            shared=True,
            resident_seconds=5,
        )
        self.assertEqual(d.action, CacheAction.SERVE_STALE)

    def test_malformed_s_maxage_private_cache_uses_max_age(self):
        d = evaluate(None, "max-age=60, s-maxage=bad", shared=False, resident_seconds=5)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)

    def test_no_store_in_response_takes_precedence_over_fresh(self):
        d = evaluate(None, "max-age=600, no-store", shared=False, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.BYPASS)

    def test_no_store_in_response_takes_precedence_over_swr(self):
        d = evaluate(None, "max-age=1, stale-while-revalidate=99, no-store", shared=False, resident_seconds=5)
        self.assertEqual(d.action, CacheAction.BYPASS)

    def test_no_store_in_request_takes_precedence_over_fresh(self):
        d = evaluate("no-store", "max-age=600", shared=True, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.BYPASS)
        self.assertEqual(d.reason, "request no-store")

    def test_no_store_beats_no_cache(self):
        d = evaluate("no-cache", "no-store", shared=False)
        self.assertEqual(d.action, CacheAction.BYPASS)

    def test_stale_while_revalidate_serves_stale_inside_window(self):
        d = evaluate(None, "max-age=10, stale-while-revalidate=30", shared=False, resident_seconds=25)
        self.assertEqual(d.action, CacheAction.SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self):
        d = evaluate(None, "max-age=10, stale-while-revalidate=30", shared=False, resident_seconds=40)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_zero_window_revalidates(self):
        d = evaluate(None, "max-age=10, stale-while-revalidate=0", shared=False, resident_seconds=10)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_malformed_swr_is_ignored(self):
        d = evaluate(None, "max-age=10, stale-while-revalidate=-5", shared=False, resident_seconds=11)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_no_cache_response_forces_revalidation_over_swr(self):
        d = evaluate(None, "max-age=60, no-cache, stale-while-revalidate=30", shared=False, resident_seconds=1)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_request_no_cache_forces_revalidation(self):
        d = evaluate("no-cache", "max-age=60", shared=False, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_private_response_bypasses_shared_cache(self):
        d = evaluate(None, "private, max-age=60", shared=True, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.BYPASS)

    def test_private_response_stored_by_private_cache(self):
        d = evaluate(None, "private, max-age=60", shared=False, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)

    def test_request_max_age_tighter_than_response(self):
        d = evaluate("max-age=5", "max-age=60", shared=False, resident_seconds=6)
        self.assertEqual(d.action, CacheAction.REVALIDATE)
        self.assertEqual(d.reason, "request max-age exceeded")

    def test_request_max_age_zero_with_age_zero_is_fresh(self):
        d = evaluate("max-age=0", "max-age=60", shared=False, resident_seconds=0)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)

    def test_age_header_counts_toward_staleness(self):
        d = evaluate(None, "max-age=60", shared=False, age_header="59", resident_seconds=2)
        self.assertEqual(d.action, CacheAction.REVALIDATE)

    def test_immutable_does_not_change_decision(self):
        d = evaluate(None, "max-age=60, immutable", shared=False, resident_seconds=1)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)

    def test_decision_is_deterministic(self):
        args = ("max-age=10, stale-while-revalidate=5", "max-age=10, stale-while-revalidate=5")
        first = evaluate(*args, shared=True, resident_seconds=12)
        second = evaluate(*args, shared=True, resident_seconds=12)
        self.assertEqual(first, second)

    def test_decide_with_parsed_inputs(self):
        req = parse_cache_control("max-age=0")
        resp = parse_cache_control("max-age=100")
        d = decide_cache_action(req, resp, shared=True, age=0, lifetime=100)
        self.assertEqual(d.action, CacheAction.STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
