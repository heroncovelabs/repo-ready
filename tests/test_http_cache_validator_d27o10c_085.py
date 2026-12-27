import unittest

from repo_ready.http_cache_validator_d27o10c_085 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    CacheDecision,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=30, S-MaxAge=40, No-Cache, NO-STORE, Stale-While-Revalidate=5, Immutable, PRIVATE, Public, Must-Revalidate")
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertEqual(cc.stale_while_revalidate, 5)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)

    def test_quoted_numeric_value_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_string_with_comma_does_not_split(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization", max-age=10')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_empty_or_none_header_gives_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("   "), CacheControl())

    def test_value_above_2_31_clamped(self) -> None:
        self.assertEqual(parse_cache_control(f"max-age={2**31 + 1000}").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=\"UCI\", max-age=5")
        self.assertEqual(cc.max_age, 5)


class TestMalformed(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for value in ("1.5", "abc", "+5", "1e3", "0x10", "", '""', '"12', "١٢"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage")
        self.assertIn("s-maxage", cc.malformed)
        self.assertIsNone(cc.s_maxage)

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=1, max-age=2")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_duplicates_are_not_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=7, max-age=7").max_age, 7)

    def test_malformed_age_header_safe(self) -> None:
        for value in ("-3", "abc", "1.0", ""):
            with self.subTest(value=value):
                self.assertEqual(parse_age(value), (0, True))
        self.assertEqual(parse_age(None), (0, False))
        self.assertEqual(parse_age("42"), (42, False))

    def test_malformed_age_header_does_not_crash_decision(self) -> None:
        decision = decide_cache_action(
            shared=False, response_cache_control="max-age=100", age_header="-9"
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertIn("age", decision.malformed)

    def test_malformed_headers_never_raise(self) -> None:
        for header in ("max-age=-1", "s-maxage=x", "stale-while-revalidate=-2", ",,,", '"', "=", "max-age=="):
            with self.subTest(header=header):
                decision = decide_cache_action(
                    shared=True, response_cache_control=header, age_header="junk"
                )
                self.assertIsInstance(decision, CacheDecision)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_shared_s_maxage_zero_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("s-maxage=500")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestSMaxageOverride(unittest.TestCase):
    def test_shared_cache_honours_s_maxage_for_freshness(self) -> None:
        # max-age alone would be stale at age 60; s-maxage keeps it fresh.
        decision = decide_cache_action(
            shared=True,
            response_cache_control="max-age=10, s-maxage=100",
            age_header="60",
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime_s, 100)

    def test_private_cache_ignores_s_maxage_in_decision(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, s-maxage=100",
            age_header="60",
        )
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime_s, 10)

    def test_malformed_s_maxage_in_shared_cache_is_stale_not_max_age(self) -> None:
        decision = decide_cache_action(
            shared=True,
            response_cache_control="max-age=3600, s-maxage=-1",
            age_header="0",
        )
        self.assertEqual(decision.freshness_lifetime_s, 0)
        self.assertEqual(decision.action, "revalidate")
        self.assertIn("response:s-maxage", decision.malformed)

    def test_malformed_s_maxage_in_shared_cache_quoted_junk(self) -> None:
        decision = decide_cache_action(
            shared=True,
            response_cache_control='max-age=3600, s-maxage="abc"',
        )
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime_s, 0)

    def test_malformed_s_maxage_in_private_cache_ignored(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=3600, s-maxage=-1",
        )
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime_s, 3600)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh_max_age(self) -> None:
        decision = decide_cache_action(
            shared=False, response_cache_control="no-store, max-age=1000"
        )
        self.assertEqual(decision.action, "bypass")
        self.assertFalse(decision.is_fresh)

    def test_response_no_store_beats_stale_while_revalidate(self) -> None:
        decision = decide_cache_action(
            shared=True,
            response_cache_control="no-store, max-age=1, stale-while-revalidate=100",
            age_header="5",
        )
        self.assertEqual(decision.action, "bypass")

    def test_request_no_store_beats_fresh_response(self) -> None:
        decision = decide_cache_action(
            shared=False,
            request_cache_control="no-store",
            response_cache_control="max-age=1000",
        )
        self.assertEqual(decision.action, "bypass")
        self.assertEqual(decision.reason, "request no-store")

    def test_no_store_beats_no_cache(self) -> None:
        decision = decide_cache_action(
            shared=False, response_cache_control="no-cache, no-store"
        )
        self.assertEqual(decision.action, "bypass")


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_within_window_serves_stale(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, stale-while-revalidate=30",
            age_header="20",
        )
        self.assertEqual(decision.action, "serve_stale")
        self.assertFalse(decision.is_fresh)

    def test_past_window_revalidates(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, stale-while-revalidate=30",
            age_header="40",
        )
        self.assertEqual(decision.action, "revalidate")

    def test_must_revalidate_disables_stale_serving(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, stale-while-revalidate=30, must-revalidate",
            age_header="20",
        )
        self.assertEqual(decision.action, "revalidate")

    def test_no_cache_disables_stale_serving(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, stale-while-revalidate=30, no-cache",
            age_header="20",
        )
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_swr_ignored(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=10, stale-while-revalidate=-5",
            age_header="11",
        )
        self.assertEqual(decision.action, "revalidate")
        self.assertIn("response:stale-while-revalidate", decision.malformed)


class TestCacheActions(unittest.TestCase):
    def test_request_no_cache_forces_revalidate(self) -> None:
        decision = decide_cache_action(
            shared=False,
            request_cache_control="no-cache",
            response_cache_control="max-age=1000",
        )
        self.assertEqual(decision.action, "revalidate")

    def test_request_max_age_exceeded_revalidates(self) -> None:
        decision = decide_cache_action(
            shared=False,
            request_cache_control="max-age=5",
            response_cache_control="max-age=1000",
            age_header="10",
        )
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "request max-age exceeded")

    def test_shared_cache_bypasses_private_response(self) -> None:
        decision = decide_cache_action(
            shared=True, response_cache_control="private, max-age=100"
        )
        self.assertEqual(decision.action, "bypass")

    def test_private_cache_stores_private_response(self) -> None:
        decision = decide_cache_action(
            shared=False, response_cache_control="private, max-age=100"
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_immutable_fresh_response_stored_fresh(self) -> None:
        decision = decide_cache_action(
            shared=True, response_cache_control="max-age=31536000, immutable"
        )
        self.assertEqual(decision.action, "store_fresh")

    def test_age_and_resident_time_combine(self) -> None:
        decision = decide_cache_action(
            shared=False,
            response_cache_control="max-age=100",
            age_header="30",
            resident_time_s=50.5,
        )
        self.assertEqual(decision.current_age_s, 80.5)
        self.assertEqual(decision.action, "store_fresh")

    def test_age_exactly_at_lifetime_is_stale(self) -> None:
        decision = decide_cache_action(
            shared=False, response_cache_control="max-age=100", age_header="100"
        )
        self.assertEqual(decision.action, "revalidate")

    def test_no_directives_is_not_fresh(self) -> None:
        decision = decide_cache_action(shared=True)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime_s, 0)

    def test_invalid_resident_time_rejected(self) -> None:
        for value in (-1.0, float("nan"), float("inf"), True, "5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decide_cache_action(shared=False, resident_time_s=value)

    def test_decision_is_deterministic(self) -> None:
        kwargs = dict(
            shared=True,
            request_cache_control="max-age=50",
            response_cache_control="s-maxage=40, stale-while-revalidate=10",
            age_header="45",
        )
        self.assertEqual(decide_cache_action(**kwargs), decide_cache_action(**kwargs))


if __name__ == "__main__":
    unittest.main()
