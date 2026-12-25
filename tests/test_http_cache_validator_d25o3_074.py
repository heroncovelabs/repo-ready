import unittest

from repo_ready import http_cache_validator_d25o3_074 as mod
from repo_ready.http_cache_validator_d25o3_074 import (
    ACTIONS,
    CacheControl,
    currentAge,
    decideCacheAction,
    freshnessLifetime,
    parseAge,
    parseCacheControl,
)


class TestSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parseCacheControl(None), CacheControl())
        self.assertEqual(parseCacheControl(""), CacheControl())
        self.assertEqual(parseCacheControl(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        control = parseCacheControl("MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, Immutable, PRIVATE")
        self.assertEqual(control.max_age, 60)
        self.assertEqual(control.s_maxage, 120)
        self.assertEqual(control.stale_while_revalidate, 30)
        self.assertTrue(control.no_cache)
        self.assertTrue(control.no_store)
        self.assertTrue(control.immutable)
        self.assertTrue(control.private)
        self.assertFalse(control.public)
        self.assertEqual(control.invalid, ())

    def test_public_and_must_revalidate(self) -> None:
        control = parseCacheControl("public, proxy-revalidate")
        self.assertTrue(control.public)
        self.assertTrue(control.must_revalidate)

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parseCacheControl('max-age="15"').max_age, 15)

    def test_quoted_comma_does_not_split(self) -> None:
        control = parseCacheControl('private="Set-Cookie, Foo", max-age=5')
        self.assertEqual(control.max_age, 5)
        self.assertEqual(control.invalid, ())

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parseCacheControl(60)  # type: ignore[arg-type]

    def test_negative_age_is_invalid(self) -> None:
        control = parseCacheControl("max-age=-1")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age=-1",))

    def test_non_integer_age_is_invalid(self) -> None:
        control = parseCacheControl("s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(control.s_maxage)
        self.assertIsNone(control.stale_while_revalidate)
        self.assertEqual(control.invalid, ("s-maxage=1.5", "stale-while-revalidate=abc"))

    def test_missing_argument_is_invalid(self) -> None:
        control = parseCacheControl("max-age, max-age=")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age", "max-age="))

    def test_flag_with_argument_is_invalid(self) -> None:
        self.assertEqual(parseCacheControl("no-store=1").invalid, ("no-store=1",))

    def test_unknown_directive_is_reported(self) -> None:
        self.assertEqual(parseCacheControl("community=\"x\"").invalid, ('community="x"',))

    def test_conflicting_duplicates_are_dropped(self) -> None:
        control = parseCacheControl("max-age=10, max-age=20")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age (conflicting values)",))

    def test_repeated_equal_duplicates_are_kept(self) -> None:
        control = parseCacheControl("max-age=10, max-age=10")
        self.assertEqual(control.max_age, 10)
        self.assertEqual(control.invalid, ())

    def test_malformed_value_does_not_crash_other_directives(self) -> None:
        control = parseCacheControl("max-age=-5, no-cache")
        self.assertTrue(control.no_cache)


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parseAge("0"), 0)
        self.assertEqual(parseAge(" 42 "), 42)
        self.assertEqual(parseAge('"7"'), 7)
        self.assertEqual(parseAge(9), 9)

    def test_invalid(self) -> None:
        for value in ["", "-1", "+1", "1.0", "1e3", "abc", None, True, -3, 1.5]:
            with self.subTest(value=value):
                self.assertIsNone(parseAge(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_by_both_caches(self) -> None:
        self.assertEqual(freshnessLifetime("max-age=60", shared=False), 60)
        self.assertEqual(freshnessLifetime("max-age=60", shared=True), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = "max-age=60, s-maxage=300"
        self.assertEqual(freshnessLifetime(response, shared=True), 300)
        self.assertEqual(freshnessLifetime(response, shared=False), 60)

    def test_s_maxage_zero_is_honoured(self) -> None:
        self.assertEqual(freshnessLifetime("max-age=60, s-maxage=0", shared=True), 0)

    def test_s_maxage_alone_ignored_by_private_cache(self) -> None:
        self.assertEqual(freshnessLifetime("s-maxage=30", shared=False), 0)
        self.assertEqual(freshnessLifetime("s-maxage=30", shared=True), 30)

    def test_no_directive_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime(None, shared=True), 0)

    def test_malformed_max_age_is_zero(self) -> None:
        self.assertEqual(freshnessLifetime("max-age=-10", shared=False), 0)

    def test_accepts_parsed_record(self) -> None:
        self.assertEqual(freshnessLifetime(CacheControl(max_age=9), shared=False), 9)

    def test_bad_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            freshnessLifetime(12, shared=True)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def base(self, **overrides: object) -> float:
        values: dict[str, object] = {
            "date": 1000.0,
            "age_header": None,
            "request_time": 1000.0,
            "response_time": 1000.0,
            "now": 1000.0,
        }
        values.update(overrides)
        return currentAge(**values)  # type: ignore[arg-type]

    def test_fresh_response_has_resident_age_only(self) -> None:
        self.assertEqual(self.base(now=1030.0), 30.0)

    def test_age_header_counts(self) -> None:
        self.assertEqual(self.base(age_header="100", now=1000.0), 100.0)

    def test_apparent_age_from_clock_skew(self) -> None:
        # Date is 20s before the response arrived, which is more than Age=5.
        self.assertEqual(self.base(date=980.0, age_header="5"), 20.0)

    def test_transit_time_added_to_age_header(self) -> None:
        self.assertEqual(self.base(age_header="5", request_time=990.0, response_time=1000.0, now=1000.0), 15.0)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for value in ["-4", "soon", ""]:
            with self.subTest(value=value):
                self.assertEqual(self.base(age_header=value, now=1010.0), 10.0)

    def test_order_violations_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.base(request_time=1001.0)
        with self.assertRaises(ValueError):
            self.base(response_time=1001.0)

    def test_non_finite_or_negative_time_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.base(now=float("nan"))
        with self.assertRaises(ValueError):
            self.base(date=-1.0)
        with self.assertRaises(TypeError):
            self.base(now="1000")


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, response: str, *, age: float, shared: bool = True, request: str | None = None):
        return decideCacheAction(request, response, shared=shared, age=age)

    def test_fresh_stores(self) -> None:
        decision = self.decide("max-age=60", age=10)
        self.assertEqual((decision.action, decision.reason), ("store_fresh", "fresh"))
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 10.0)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = self.decide("max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.reason, "stale")

    def test_no_store_wins_over_fresh(self) -> None:
        self.assertEqual(self.decide("max-age=60, no-store", age=0).action, "bypass")
        self.assertEqual(self.decide("max-age=60, no-store", age=0).reason, "no-store")

    def test_request_no_store_wins(self) -> None:
        decision = self.decide("max-age=60, stale-while-revalidate=60", age=61, request="no-store")
        self.assertEqual((decision.action, decision.reason), ("bypass", "no-store"))

    def test_no_store_wins_over_no_cache(self) -> None:
        self.assertEqual(self.decide("no-cache, no-store", age=0).action, "bypass")

    def test_private_bypasses_shared_cache_only(self) -> None:
        shared = self.decide("private, max-age=60", age=0, shared=True)
        self.assertEqual((shared.action, shared.reason), ("bypass", "private"))
        private = self.decide("private, max-age=60", age=0, shared=False)
        self.assertEqual(private.action, "store_fresh")

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        decision = self.decide("no-cache, max-age=60", age=1)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "no-cache"))

    def test_request_no_cache_forces_revalidation(self) -> None:
        decision = self.decide("max-age=60", age=1, request="no-cache")
        self.assertEqual((decision.action, decision.reason), ("revalidate", "request-no-cache"))

    def test_s_maxage_drives_shared_decision(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide(response, age=50, shared=True).action, "store_fresh")
        self.assertEqual(self.decide(response, age=50, shared=False).action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        decision = self.decide("max-age=60, stale-while-revalidate=30", age=75, shared=False)
        self.assertEqual((decision.action, decision.reason), ("serve_stale", "stale-while-revalidate"))

    def test_stale_while_revalidate_window_boundary(self) -> None:
        self.assertEqual(self.decide("max-age=60, stale-while-revalidate=30", age=89, shared=False).action, "serve_stale")
        self.assertEqual(self.decide("max-age=60, stale-while-revalidate=30", age=90, shared=False).action, "revalidate")

    def test_must_revalidate_disables_serve_stale(self) -> None:
        decision = self.decide("max-age=60, stale-while-revalidate=30, must-revalidate", age=70, shared=False)
        self.assertEqual(decision.action, "revalidate")

    def test_stale_beyond_window_revalidates(self) -> None:
        decision = self.decide("max-age=60, stale-while-revalidate=30", age=200, shared=False)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "stale"))

    def test_no_freshness_info_revalidates(self) -> None:
        self.assertEqual(self.decide("", age=0).action, "revalidate")

    def test_malformed_max_age_does_not_store_fresh(self) -> None:
        self.assertEqual(self.decide("max-age=-1", age=0).action, "revalidate")

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.decide("max-age=60", age=-1)

    def test_non_finite_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.decide("max-age=60", age=float("inf"))


if __name__ == "__main__":
    unittest.main()
