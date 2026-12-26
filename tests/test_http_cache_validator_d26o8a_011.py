import unittest

from repo_ready.http_cache_validator_d26o8a_011 import (
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=120, No-Cache, PUBLIC, Immutable")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 120))
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)
        self.assertFalse(cc.private or cc.no_store)

    def test_swr_private_nostore(self) -> None:
        cc = parse_cache_control("private, no-store, stale-while-revalidate=30")
        self.assertTrue(cc.private and cc.no_store)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_malformed(self) -> None:
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertEqual(len(cc.errors), 1)
        self.assertEqual(parse_cache_control(None).errors, ())
        self.assertEqual(parse_cache_control("").max_age, None)

    def test_quoted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="10"').max_age, 10)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide("max-age=10, s-maxage=100", resident_time=50).action, "store_fresh")
        self.assertEqual(
            decide("max-age=10, s-maxage=100", resident_time=50, shared=False).action,
            "revalidate",
        )

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, public").action, "bypass")
        self.assertEqual(decide("max-age=100", "no-store").action, "bypass")

    def test_private_in_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100").action, "bypass")
        self.assertEqual(decide("private, max-age=100", shared=False).action, "store_fresh")

    def test_no_cache(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100").action, "revalidate")

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide(h, resident_time=5).action, "store_fresh")
        self.assertEqual(decide(h, resident_time=15).action, "serve_stale")
        self.assertEqual(decide(h, resident_time=30).action, "revalidate")

    def test_malformed_headers_safe(self) -> None:
        d = decide("max-age=-1, s-maxage=x", age_header="junk")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.lifetime, 0)

    def test_age(self) -> None:
        self.assertEqual(current_age("7", 3), 10)
        self.assertEqual(current_age("-7", 3), 3)
        self.assertEqual(current_age("x"), 0)


if __name__ == "__main__":
    unittest.main()
