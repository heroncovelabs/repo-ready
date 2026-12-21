import unittest

from repo_ready.bot_bridge_cursor_pagination_walker import (
    STOP_COMPLETE,
    STOP_CYCLE,
    STOP_MAX_PAGES,
    PaginationError,
    walk_pages,
)


def make_fetch(pages):
    calls = []

    def fetch(cursor):
        calls.append(cursor)
        return pages[cursor]

    fetch.calls = calls
    return fetch


class TestWalkPages(unittest.TestCase):
    def test_aggregates_in_order(self) -> None:
        fetch = make_fetch({
            None: {"items": [1, 2], "next_cursor": "a"},
            "a": {"items": [3], "next_cursor": "b"},
            "b": {"items": [4]},
        })
        r = walk_pages(fetch)
        self.assertEqual(r.items, [1, 2, 3, 4])
        self.assertEqual(r.pages, 3)
        self.assertEqual(r.cursors, [None, "a", "b"])
        self.assertTrue(r.complete)
        self.assertEqual(r.stop_reason, STOP_COMPLETE)
        self.assertIsNone(r.next_cursor)

    def test_single_empty_page(self) -> None:
        r = walk_pages(make_fetch({None: {}}))
        self.assertEqual(r.items, [])
        self.assertEqual(r.pages, 1)
        self.assertTrue(r.complete)

    def test_start_cursor(self) -> None:
        fetch = make_fetch({"x": {"items": ["public repo"]}})
        r = walk_pages(fetch, start_cursor="x")
        self.assertEqual(fetch.calls, ["x"])
        self.assertEqual(r.items, ["public repo"])

    def test_empty_string_next_cursor_ends(self) -> None:
        r = walk_pages(make_fetch({None: {"items": [1], "next_cursor": ""}}))
        self.assertTrue(r.complete)

    def test_cycle_detected(self) -> None:
        fetch = make_fetch({
            None: {"items": [1], "next_cursor": "a"},
            "a": {"items": [2], "next_cursor": "b"},
            "b": {"items": [3], "next_cursor": "a"},
        })
        r = walk_pages(fetch)
        self.assertEqual(r.stop_reason, STOP_CYCLE)
        self.assertFalse(r.complete)
        self.assertEqual(r.next_cursor, "a")
        self.assertEqual(r.items, [1, 2, 3])
        self.assertEqual(fetch.calls, [None, "a", "b"])

    def test_self_cycle(self) -> None:
        fetch = make_fetch({"a": {"items": [1], "next_cursor": "a"}})
        r = walk_pages(fetch, start_cursor="a")
        self.assertEqual(r.stop_reason, STOP_CYCLE)
        self.assertEqual(r.pages, 1)

    def test_max_pages_bound(self) -> None:
        fetch = make_fetch({
            None: {"items": [1], "next_cursor": "a"},
            "a": {"items": [2], "next_cursor": "b"},
            "b": {"items": [3]},
        })
        r = walk_pages(fetch, max_pages=2)
        self.assertEqual(r.stop_reason, STOP_MAX_PAGES)
        self.assertEqual(r.pages, 2)
        self.assertEqual(r.next_cursor, "b")
        self.assertEqual(fetch.calls, [None, "a"])

    def test_exactly_max_pages_complete(self) -> None:
        fetch = make_fetch({
            None: {"items": [1], "next_cursor": "a"},
            "a": {"items": [2]},
        })
        r = walk_pages(fetch, max_pages=2)
        self.assertTrue(r.complete)

    def test_invalid_max_pages(self) -> None:
        for bad in (0, -1, True, 1.5, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(PaginationError):
                    walk_pages(make_fetch({}), max_pages=bad)

    def test_not_callable(self) -> None:
        with self.assertRaises(PaginationError):
            walk_pages("nope")

    def test_malformed_pages(self) -> None:
        bad_pages = [
            [],
            {"items": "abc"},
            {"items": [], "next_cursor": 5},
        ]
        for page in bad_pages:
            with self.subTest(page=page):
                with self.assertRaises(PaginationError):
                    walk_pages(lambda c, p=page: p)

    def test_to_dict_and_determinism(self) -> None:
        pages = {
            None: {"items": ["private repo"], "next_cursor": "a"},
            "a": {"items": ["Graded"]},
        }
        a = walk_pages(make_fetch(pages)).to_dict()
        b = walk_pages(make_fetch(pages)).to_dict()
        self.assertEqual(a, b)
        self.assertEqual(a["items"], ["private repo", "Graded"])
        self.assertTrue(a["complete"])

    def test_fetch_errors_propagate(self) -> None:
        def boom(cursor):
            raise RuntimeError("fail")

        with self.assertRaises(RuntimeError):
            walk_pages(boom)


if __name__ == "__main__":
    unittest.main()
