import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o1_155 as mod
from repo_ready.http_cache_validator_d25o1_155 import (
    ACTIONS,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    decideCacheAction,
    currentAge,
    freshnessLifetime,
    parseCacheControl,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("bypass", "store_fresh", "serve_stale", "revalidate"))

    def test_aliases(self) -> None:
        self.assertIs(mod.parse_cache_control, parseCacheControl)
        self.assertIs(mod.decide_cache_action, decideCacheAction)
        self.assertIs(mod.current_age, currentAge)
        self.assertIs(mod.freshness_lifetime, freshnessLifetime)

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CacheControl().no_store = True  # type: ignore[misc]


class TestParsing(unittest.TestCase):
    def test_none_and_blank(self) -> None:
        self.assertEqual(parseCacheControl(None), CacheControl())
        self.assertEqual(parseCacheControl(""), CacheControl())
        self.assertEqual(parseCacheControl(" , ,"), CacheControl())

    def test_case_insensitive_names(self) -> None:
        control = parseCacheControl("Max-Age=60, PRIVATE, No-Cache")
        self.assertEqual(control.max_age, 60)
        self.assertTrue(control.private)
        self.assertTrue(control.no_cache)
        self.assertFalse(control.public)

    def test_all_directives(self) -> None:
        control = parseCacheControl(
            "max-age=1, s-maxage=2, stale-while-revalidate=3, stale-if-error=4, "
            "no-cache, no-store, must-revalidate, proxy-revalidate, immutable, public"
        )
        self.assertEqual(
            (control.max_age, control.s_maxage, control.stale_while_revalidate, control.stale_if_error),
            (1, 2, 3, 4),
        )
        self.assertTrue(control.no_cache and control.no_store and control.must_revalidate)
        self.assertTrue(control.proxy_revalidate and control.immutable and control.public)
        self.assertFalse(control.private)
        self.assertEqual(control.malformed, ())

    def test_quoted_delta_is_accepted(self) -> None:
        self.assertEqual(parseCacheControl('max-age="120"').max_age, 120)

    def test_unknown_directives_are_ignored(self) -> None:
        control = parseCacheControl("community=\"UCI\", foo, max-age=5")
        self.assertEqual(control.max_age, 5)
        self.assertEqual(control.malformed, ())

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parseCacheControl("max-age=0").max_age, 0)

    def test_malformed_negative_and_non_integer_ages(self) -> None:
        for header in ["max-age=-1", "max-age=1.5", "max-age=abc", "max-age=", "max-age", "max-age=1e3"]:
            with self.subTest(header=header):
                control = parseCacheControl(header)
                self.assertIsNone(control.max_age)
                self.assertEqual(control.malformed, ("max-age",))

    def test_malformed_s_maxage(self) -> None:
        control = parseCacheControl("s-maxage=+3")
        self.assertIsNone(control.s_maxage)
        self.assertEqual(control.malformed, ("s-maxage",))

    def test_malformed_does_not_block_other_directives(self) -> None:
        control = parseCacheControl("max-age=-5, s-maxage=10, no-store")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.s_maxage, 10)
        self.assertTrue(control.no_store)
        self.assertEqual(control.malformed, ("max-age",))

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(60)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_applies_to_both(self) -> None:
        control = parseCacheControl("max-age=60")
        self.assertEqual(freshnessLifetime(control), 60)
        self.assertEqual(freshnessLifetime(control, shared=True), 60)

    def test_s_maxage_overrides_only_for_shared(self) -> None:
        control = parseCacheControl("s-maxage=30, max-age=60")
        self.assertEqual(freshnessLifetime(control), 60)
        self.assertEqual(freshnessLifetime(control, shared=True), 30)

    def test_s_maxage_alone(self) -> None:
        control = parseCacheControl("s-maxage=30")
        self.assertEqual(freshnessLifetime(control), 0)
        self.assertEqual(freshnessLifetime(control, shared=True), 30)

    def test_no_directives_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime(CacheControl()), 0)

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            freshnessLifetime("max-age=1")  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(currentAge(100, 100, 130), 30)

    def test_age_header_adds_to_age(self) -> None:
        # response_delay 2 + Age 50, resident 0
        self.assertEqual(currentAge(100, 102, 102, ageHeader="50"), 52)

    def test_date_skew_uses_apparent_age_when_larger(self) -> None:
        # Date is 40s before response: apparent age 40 beats corrected age 2
        self.assertEqual(currentAge(100, 102, 112, dateValue=62, ageHeader="1"), 50)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ["-5", "abc", "1.5", "", "  "]:
            with self.subTest(header=header):
                self.assertEqual(currentAge(100, 100, 110, ageHeader=header), 10)

    def test_integer_age_header(self) -> None:
        self.assertEqual(currentAge(0, 0, 5, ageHeader=7), 12)
        self.assertEqual(currentAge(0, 0, 5, ageHeader=-7), 5)

    def test_invalid_times_raise(self) -> None:
        with self.assertRaises(ValueError):
            currentAge(100, 90, 120)
        with self.assertRaises(ValueError):
            currentAge(100, 110, 105)
        with self.assertRaises(ValueError):
            currentAge(-1, 0, 0)
        with self.assertRaises(TypeError):
            currentAge(True, 0, 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        decision = decideCacheAction(parseCacheControl("max-age=10"), age=5)
        self.assertEqual((decision.action, decision.reason), (STORE_FRESH, "fresh"))

    def test_exactly_at_lifetime_is_stale(self) -> None:
        self.assertEqual(decideCacheAction(parseCacheControl("max-age=10"), age=10).action, REVALIDATE)

    def test_no_freshness_info_revalidates(self) -> None:
        self.assertEqual(decideCacheAction(CacheControl(), age=0).action, REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        response = parseCacheControl("s-maxage=30, max-age=60")
        self.assertEqual(decideCacheAction(response, shared=True, age=40).action, REVALIDATE)
        self.assertEqual(decideCacheAction(response, shared=False, age=40).action, STORE_FRESH)

    def test_no_store_precedence(self) -> None:
        response = parseCacheControl("no-store, max-age=100")
        self.assertEqual(decideCacheAction(response, age=0).action, BYPASS)
        request = parseCacheControl("no-store")
        self.assertEqual(decideCacheAction(parseCacheControl("max-age=100"), request, age=0).action, BYPASS)

    def test_no_store_beats_no_cache_and_swr(self) -> None:
        response = parseCacheControl("no-store, no-cache, max-age=10, stale-while-revalidate=50")
        self.assertEqual(decideCacheAction(response, age=20).action, BYPASS)

    def test_private_is_bypassed_by_shared_cache_only(self) -> None:
        response = parseCacheControl("private, max-age=100")
        self.assertEqual(decideCacheAction(response, shared=True, age=0).action, BYPASS)
        self.assertEqual(decideCacheAction(response, shared=False, age=0).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        response = parseCacheControl("no-cache, max-age=100")
        self.assertEqual(decideCacheAction(response, age=0).action, REVALIDATE)
        request = parseCacheControl("no-cache")
        self.assertEqual(decideCacheAction(parseCacheControl("max-age=100"), request, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parseCacheControl("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decideCacheAction(response, age=5).action, STORE_FRESH)
        self.assertEqual(decideCacheAction(response, age=20).action, SERVE_STALE)
        self.assertEqual(decideCacheAction(response, age=40).action, SERVE_STALE)
        self.assertEqual(decideCacheAction(response, age=41).action, REVALIDATE)

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        response = parseCacheControl("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decideCacheAction(response, age=20).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = parseCacheControl("s-maxage=10, max-age=1000, stale-while-revalidate=5")
        self.assertEqual(decideCacheAction(response, shared=True, age=14).action, SERVE_STALE)
        self.assertEqual(decideCacheAction(response, shared=True, age=16).action, REVALIDATE)

    def test_bad_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decideCacheAction("max-age=1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decideCacheAction(CacheControl(), request="no-store")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decideCacheAction(CacheControl(), age="3")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decideCacheAction(CacheControl(), age=-1)


if __name__ == "__main__":
    unittest.main()
