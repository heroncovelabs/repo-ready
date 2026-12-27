import unittest

from repo_ready import http_cache_validator_d27o9a_086 as mod
from repo_ready.http_cache_validator_d27o9a_086 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParsing(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        cc = parse_cache_control("MAX-AGE=60, Public, NO-Store")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.public)
        self.assertTrue(cc.no_store)

    def test_quoted_delta_value(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_all_known_directives(self) -> None:
        cc = parse_cache_control(
            "s-maxage=5, stale-while-revalidate=10, no-cache, no-transform, "
            "must-revalidate, proxy-revalidate, private, immutable, only-if-cached, max-stale=7, min-fresh=8"
        )
        self.assertEqual((cc.s_maxage, cc.stale_while_revalidate, cc.max_stale, cc.min_fresh), (5, 10, 7, 8))
        self.assertTrue(cc.no_cache and cc.no_transform and cc.must_revalidate and cc.proxy_revalidate)
        self.assertTrue(cc.private and cc.immutable and cc.only_if_cached)
        self.assertFalse(cc.public or cc.no_store)
        self.assertEqual(cc.errors, ())

    def test_unknown_directive_is_kept(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=2")
        self.assertEqual(cc.unknown, ("x-custom",))
        self.assertEqual(cc.max_age, 2)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_negative_age_is_rejected_without_crash(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(len(cc.errors), 1)
        self.assertIn("max-age", cc.errors[0])

    def test_non_integer_age_is_rejected(self) -> None:
        for header in ("max-age=abc", "max-age=1.5", "s-maxage=", "max-age", "max-age=+3", 'max-age=""'):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(len(cc.errors), 1)

    def test_malformed_does_not_drop_valid_directives(self) -> None:
        cc = parse_cache_control("max-age=oops, no-store, s-maxage=9")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)

    def test_empty_directive_is_reported(self) -> None:
        cc = parse_cache_control("=5, public")
        self.assertTrue(cc.public)
        self.assertEqual(len(cc.errors), 1)

    def test_non_string_header_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(42)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_for_both_caches(self) -> None:
        cc = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_s_maxage_overrides_max_age_for_shared_only(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_zero_is_respected(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_private_is_not_fresh_in_shared_cache(self) -> None:
        cc = parse_cache_control("private, max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_no_freshness_info_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime("max-age=1", shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_header_plus_resident_time(self) -> None:
        # Date == response_time, so apparent age 0; Age header 10; resident 5.
        self.assertEqual(current_age(10, date_value=100, response_time=100, request_time=100, now=105), 15)

    def test_no_age_header_counts_resident_time(self) -> None:
        self.assertEqual(current_age(None, date_value=100, response_time=100, request_time=100, now=130), 30)

    def test_apparent_age_dominates_small_age_header(self) -> None:
        # Response Date is 20 s before it arrived: apparent age 20 beats Age 5.
        self.assertEqual(current_age(5, date_value=80, response_time=100, request_time=100, now=100), 20)

    def test_response_delay_is_added(self) -> None:
        self.assertEqual(current_age(0, date_value=100, response_time=103, request_time=100, now=103), 3)

    def test_negative_age_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(-1, date_value=0, response_time=0, request_time=0, now=0)

    def test_non_int_age_header_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age("5", date_value=0, response_time=0, request_time=0, now=0)  # type: ignore[arg-type]

    def test_time_ordering_enforced(self) -> None:
        with self.assertRaises(ValueError):
            current_age(None, date_value=0, response_time=5, request_time=6, now=10)
        with self.assertRaises(ValueError):
            current_age(None, date_value=0, response_time=5, request_time=5, now=4)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual(decision.action, "store_fresh")
        self.assertTrue(decision.fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), shared=False, age=60)
        self.assertEqual(decision.action, "revalidate")
        self.assertFalse(decision.fresh)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=5")
        shared = decide(CacheControl(), response, shared=True, age=10)
        private = decide(CacheControl(), response, shared=False, age=10)
        self.assertEqual(shared.action, "revalidate")
        self.assertEqual(private.action, "store_fresh")

    def test_no_store_precedence_over_fresh(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60, no-store"), shared=False, age=0)
        self.assertEqual(decision.action, "bypass")
        self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_wins(self) -> None:
        decision = decide(parse_cache_control("no-store"), parse_cache_control("max-age=60"), shared=True, age=0)
        self.assertEqual(decision.action, "bypass")

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=1, stale-while-revalidate=100, no-store")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=5).action, "bypass")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        decision = decide(CacheControl(), response, shared=False, age=80)
        self.assertEqual(decision.action, "serve_stale")
        self.assertEqual(decision.stale_window, 30)
        self.assertFalse(decision.fresh)

    def test_stale_while_revalidate_boundary(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=90).action, "serve_stale")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=91).action, "revalidate")

    def test_stale_without_window_revalidates(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=60"), shared=False, age=100)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.stale_window, 0)

    def test_request_no_cache_forces_revalidate(self) -> None:
        decision = decide(parse_cache_control("no-cache"), parse_cache_control("max-age=60"), shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_response_no_cache_forces_revalidate(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=0).action, "revalidate")

    def test_private_response_not_stored_by_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(CacheControl(), response, shared=True, age=0).action, "revalidate")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=0).action, "store_fresh")

    def test_no_freshness_information_revalidates(self) -> None:
        decision = decide(CacheControl(), CacheControl(), shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")

    def test_malformed_max_age_gives_no_freshness(self) -> None:
        decision = decide(CacheControl(), parse_cache_control("max-age=-1"), shared=False, age=0)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_actions_are_known(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decide("max-age=1", CacheControl(), shared=False, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(CacheControl(), CacheControl(), shared=False, age=-1)
        with self.assertRaises(TypeError):
            decide(CacheControl(), CacheControl(), shared=1, age=0)  # type: ignore[arg-type]


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)


if __name__ == "__main__":
    unittest.main()
