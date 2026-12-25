import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o3_147 as mod
from repo_ready.http_cache_validator_d25o3_147 import (
    ACTIONS,
    CacheControl,
    CacheDecision,
    currentAge,
    decideCacheAction,
    freshnessLifetime,
    parseCacheControl,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParsing(unittest.TestCase):
    def test_case_insensitive_directives(self) -> None:
        cc = parseCacheControl("Max-Age=60, S-MAXAGE=120, NO-CACHE, Immutable, PUBLIC")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)
        self.assertEqual(cc.malformed, ())
        self.assertEqual(cc.unknown, ())

    def test_quoted_delta_and_stale_while_revalidate(self) -> None:
        cc = parseCacheControl('max-age="30", stale-while-revalidate=5, stale-if-error=7')
        self.assertEqual((cc.max_age, cc.stale_while_revalidate, cc.stale_if_error), (30, 5, 7))

    def test_private_with_field_list_and_no_store(self) -> None:
        cc = parseCacheControl('private="Set-Cookie", no-store, no-transform, must-revalidate, proxy-revalidate')
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.no_transform)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_collected(self) -> None:
        cc = parseCacheControl("Community=\"UCI\", max-age=1")
        self.assertEqual(cc.unknown, ("community",))
        self.assertEqual(cc.max_age, 1)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parseCacheControl(None), CacheControl())
        self.assertEqual(parseCacheControl(""), CacheControl())
        self.assertEqual(parseCacheControl(" , "), CacheControl())

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parseCacheControl("max-age=0").max_age, 0)

    def test_malformed_negative_and_non_integer_ages(self) -> None:
        cc = parseCacheControl("max-age=-1, s-maxage=abc, stale-while-revalidate=1.5, stale-if-error=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIsNone(cc.stale_if_error)
        self.assertEqual(cc.malformed, ("max-age=-1", "s-maxage=abc", "stale-while-revalidate=1.5", "stale-if-error="))

    def test_missing_argument_is_malformed(self) -> None:
        cc = parseCacheControl("max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_duplicate_delta_is_malformed(self) -> None:
        cc = parseCacheControl("max-age=10, max-age=20")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ("max-age=20",))

    def test_flag_with_bad_argument_is_malformed(self) -> None:
        cc = parseCacheControl("no-store=yes, no-cache=")
        self.assertFalse(cc.no_store)
        self.assertFalse(cc.no_cache)
        self.assertEqual(cc.malformed, ("no-store=yes", "no-cache="))

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(60)  # type: ignore[arg-type]

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parseCacheControl("no-store").no_store = False  # type: ignore[misc]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parseCacheControl("max-age=60, s-maxage=120")
        self.assertEqual(freshnessLifetime(cc, shared=True), 120)
        self.assertEqual(freshnessLifetime(cc, shared=False), 60)

    def test_max_age_used_when_no_s_maxage(self) -> None:
        self.assertEqual(freshnessLifetime(parseCacheControl("max-age=60"), shared=True), 60)

    def test_no_lifetime_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime(parseCacheControl("public"), shared=True), 0)

    def test_wrong_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            freshnessLifetime("max-age=1", shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_header_plus_resident_time(self) -> None:
        self.assertEqual(currentAge("10", 5), 15)
        self.assertEqual(currentAge(" 7 ", 3), 10)

    def test_missing_or_malformed_age_counts_as_zero(self) -> None:
        self.assertEqual(currentAge(None, 4), 4)
        self.assertEqual(currentAge("-5", 0), 0)
        self.assertEqual(currentAge("abc", 10), 10)
        self.assertEqual(currentAge("", 2), 2)
        self.assertEqual(currentAge("1.5", 2), 2)

    def test_negative_resident_seconds_raises(self) -> None:
        with self.assertRaises(ValueError):
            currentAge("1", -1)

    def test_non_int_resident_seconds_raises(self) -> None:
        with self.assertRaises(TypeError):
            currentAge("1", 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            currentAge("1", True)  # type: ignore[arg-type]


class TestDecisions(unittest.TestCase):
    NONE = CacheControl()

    def decide(self, response: str, age: int = 0, *, shared: bool = True, request: str = "") -> CacheDecision:
        return decideCacheAction(
            parseCacheControl(request), parseCacheControl(response), shared=shared, current_age=age
        )

    def test_s_maxage_override_in_shared_cache(self) -> None:
        shared = self.decide("max-age=60, s-maxage=120", age=100, shared=True)
        self.assertEqual((shared.action, shared.freshness_lifetime), ("store_fresh", 120))
        private = self.decide("max-age=60, s-maxage=120", age=100, shared=False)
        self.assertEqual((private.action, private.freshness_lifetime), ("revalidate", 60))

    def test_fresh_boundary(self) -> None:
        self.assertEqual(self.decide("max-age=10", age=9).action, "store_fresh")
        self.assertEqual(self.decide("max-age=10", age=10).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        decision = self.decide("no-store, max-age=100, s-maxage=100", age=0)
        self.assertEqual(decision.action, "bypass")
        self.assertEqual(decision.reason, "no-store")
        request_side = self.decide("max-age=100", age=0, request="no-store")
        self.assertEqual(request_side.action, "bypass")

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(self.decide("no-store, no-cache").action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(self.decide("private, max-age=100", shared=True).action, "bypass")
        self.assertEqual(self.decide("private, max-age=100", shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("no-cache, max-age=100", age=0).action, "revalidate")
        self.assertEqual(self.decide("max-age=100", age=0, request="no-cache").action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        inside = self.decide("max-age=10, stale-while-revalidate=30", age=40)
        self.assertEqual((inside.action, inside.reason), ("serve_stale", "stale within stale-while-revalidate"))
        edge = self.decide("max-age=10, stale-while-revalidate=30", age=40)
        self.assertEqual(edge.action, "serve_stale")
        outside = self.decide("max-age=10, stale-while-revalidate=30", age=41)
        self.assertEqual(outside.action, "revalidate")

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        decision = self.decide("max-age=10, stale-while-revalidate=30, must-revalidate", age=15)
        self.assertEqual(decision.action, "revalidate")

    def test_proxy_revalidate_only_blocks_shared_cache(self) -> None:
        response = "max-age=10, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(self.decide(response, age=15, shared=True).action, "revalidate")
        self.assertEqual(self.decide(response, age=15, shared=False).action, "serve_stale")

    def test_stale_without_window_revalidates(self) -> None:
        decision = self.decide("max-age=10", age=11)
        self.assertEqual((decision.action, decision.freshness_lifetime, decision.current_age), ("revalidate", 10, 11))

    def test_no_directives_revalidate(self) -> None:
        self.assertEqual(self.decide("", age=0).action, "revalidate")

    def test_malformed_max_age_gives_zero_lifetime(self) -> None:
        decision = self.decide("max-age=-1", age=0)
        self.assertEqual((decision.action, decision.freshness_lifetime), ("revalidate", 0))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decideCacheAction("max-age=1", self.NONE, shared=True, current_age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decideCacheAction(self.NONE, self.NONE, shared=True, current_age=-1)
        with self.assertRaises(TypeError):
            decideCacheAction(self.NONE, self.NONE, shared=True, current_age=1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
