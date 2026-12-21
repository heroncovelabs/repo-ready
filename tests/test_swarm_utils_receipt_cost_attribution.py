import json
import unittest
from decimal import Decimal

from repo_ready.swarm_utils_receipt_cost_attribution import (
    CostAttribution,
    CostAttributionError,
    WaveCostReceipt,
    attribute_wave_costs,
    render_attribution_markdown,
    subsystem_directory,
)


def receipt(**overrides: object) -> WaveCostReceipt:
    values: dict[str, object] = {
        "receipt_id": "r-1",
        "milestone": "m1-baseline",
        "wave": 0,
        "task_tier": "Graded",
        "touched_paths": ("src/repo_ready/scan.py",),
        "settled_cost": "10.00",
    }
    values.update(overrides)
    return WaveCostReceipt(**values)


def sample_receipts() -> list[WaveCostReceipt]:
    return [
        receipt(
            receipt_id="r-1",
            milestone="m1-baseline",
            task_tier="Graded",
            touched_paths=("src/repo_ready/scan.py", "tests/test_scan.py"),
            settled_cost="10.01",
        ),
        receipt(
            receipt_id="r-2",
            milestone="m1-baseline",
            wave=1,
            task_tier="standard",
            touched_paths=("README.md",),
            settled_cost="4.00",
            repo_visibility="private repo",
        ),
        receipt(
            receipt_id="r-3",
            milestone="m2-upgrade",
            wave=1,
            task_tier="Graded",
            touched_paths=("src/repo_ready/cli.py",),
            settled_cost=6,
        ),
        receipt(
            receipt_id="r-4",
            milestone="m2-upgrade",
            task_tier="Graded",
            touched_paths=("docs/guide.md",),
            settled_cost="99.99",
            status="pending",
        ),
    ]


class TestSubsystemDirectory(unittest.TestCase):
    def test_uses_leading_directory_parts(self) -> None:
        self.assertEqual(subsystem_directory("src/repo_ready/scan.py"), "src/repo_ready")
        self.assertEqual(subsystem_directory("src/repo_ready/a/b/c.py"), "src/repo_ready")
        self.assertEqual(subsystem_directory("src/repo_ready/a/b/c.py", depth=1), "src")
        self.assertEqual(subsystem_directory("tests/test_scan.py"), "tests")

    def test_root_files_map_to_dot(self) -> None:
        self.assertEqual(subsystem_directory("README.md"), ".")
        self.assertEqual(subsystem_directory("./README.md"), ".")

    def test_normalizes_backslashes(self) -> None:
        self.assertEqual(subsystem_directory("src\\pkg\\mod.py"), "src/pkg")

    def test_rejects_invalid_depth(self) -> None:
        for depth in (0, -1, True, "2"):
            with self.assertRaises(CostAttributionError):
                subsystem_directory("src/a.py", depth=depth)  # type: ignore[arg-type]

    def test_rejects_non_relative_paths(self) -> None:
        for path in ("/etc/passwd", "../outside.py", "src/../../x.py", "", "  ", "."):
            with self.assertRaises(CostAttributionError):
                subsystem_directory(path)


class TestWaveCostReceipt(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        r = receipt(
            milestone="  m1  ",
            touched_paths=["tests/b.py", "./src/a.py", "tests/b.py"],
            settled_cost=Decimal("3.5"),
        )
        self.assertEqual(r.milestone, "m1")
        self.assertEqual(r.touched_paths, ("src/a.py", "tests/b.py"))
        self.assertEqual(r.settled_cost, Decimal("3.50"))
        self.assertEqual(str(r.settled_cost), "3.50")
        self.assertEqual(r.repo_visibility, "public repo")
        self.assertTrue(r.is_settled)

    def test_rejects_blank_labels(self) -> None:
        for name in ("receipt_id", "milestone", "task_tier"):
            for value in ("", "   ", None, 3):
                with self.assertRaises(CostAttributionError):
                    receipt(**{name: value})

    def test_rejects_invalid_wave(self) -> None:
        for wave in (-1, True, 1.0, "0"):
            with self.assertRaises(CostAttributionError):
                receipt(wave=wave)

    def test_rejects_invalid_costs(self) -> None:
        for cost in (1.5, True, None, "abc", "NaN", "Infinity", "-0.01", "0.001"):
            with self.assertRaises(CostAttributionError):
                receipt(settled_cost=cost)

    def test_rejects_unknown_visibility_and_status(self) -> None:
        with self.assertRaises(CostAttributionError):
            receipt(repo_visibility="internal")
        with self.assertRaises(CostAttributionError):
            receipt(status="refunded")

    def test_rejects_bad_touched_paths(self) -> None:
        for paths in ((), "src/a.py", None, ("/abs.py",), ("src/../../x.py",)):
            with self.assertRaises(CostAttributionError):
                receipt(touched_paths=paths)


class TestAttributeWaveCosts(unittest.TestCase):
    def test_breakdowns(self) -> None:
        result = attribute_wave_costs(sample_receipts())
        self.assertIsInstance(result, CostAttribution)
        self.assertEqual(result.total, Decimal("20.01"))
        self.assertEqual(result.settled_receipts, 3)
        self.assertEqual(result.excluded_receipts, 1)
        self.assertEqual(
            result.by_milestone,
            (("m1-baseline", Decimal("14.01")), ("m2-upgrade", Decimal("6.00"))),
        )
        self.assertEqual(
            result.by_task_tier,
            (("Graded", Decimal("16.01")), ("standard", Decimal("4.00"))),
        )
        self.assertEqual(
            result.by_repo_visibility,
            (("private repo", Decimal("4.00")), ("public repo", Decimal("16.01"))),
        )
        self.assertEqual(
            result.by_subsystem,
            (
                (".", Decimal("4.00")),
                ("src/repo_ready", Decimal("11.01")),
                ("tests", Decimal("5.00")),
            ),
        )

    def test_every_breakdown_sums_to_total(self) -> None:
        result = attribute_wave_costs(sample_receipts())
        for rows in (
            result.by_milestone,
            result.by_subsystem,
            result.by_task_tier,
            result.by_repo_visibility,
        ):
            self.assertEqual(sum(amount for _, amount in rows), result.total)

    def test_split_leftover_cents_go_to_sorted_subsystems(self) -> None:
        r = receipt(
            touched_paths=("c/x.py", "a/x.py", "b/x.py", "a/y.py"),
            settled_cost="0.05",
        )
        result = attribute_wave_costs([r], depth=1)
        self.assertEqual(
            result.by_subsystem,
            (("a", Decimal("0.02")), ("b", Decimal("0.02")), ("c", Decimal("0.01"))),
        )

    def test_depth_changes_subsystem_granularity(self) -> None:
        r = receipt(touched_paths=("src/a/x.py", "src/b/y.py"), settled_cost="2.00")
        self.assertEqual(attribute_wave_costs([r], depth=1).by_subsystem, (("src", Decimal("2.00")),))
        self.assertEqual(
            attribute_wave_costs([r], depth=2).by_subsystem,
            (("src/a", Decimal("1.00")), ("src/b", Decimal("1.00"))),
        )

    def test_independent_of_input_order(self) -> None:
        receipts = sample_receipts()
        self.assertEqual(
            attribute_wave_costs(receipts), attribute_wave_costs(list(reversed(receipts)))
        )

    def test_empty_and_unsettled_inputs(self) -> None:
        empty = attribute_wave_costs([])
        self.assertEqual(empty.total, Decimal("0.00"))
        self.assertEqual(empty.by_subsystem, ())
        voided = attribute_wave_costs([receipt(status="voided")])
        self.assertEqual(voided.total, Decimal("0.00"))
        self.assertEqual(voided.settled_receipts, 0)
        self.assertEqual(voided.excluded_receipts, 1)
        self.assertEqual(voided.by_milestone, ())

    def test_zero_cost_receipt_is_attributed(self) -> None:
        result = attribute_wave_costs([receipt(settled_cost="0")])
        self.assertEqual(result.by_milestone, (("m1-baseline", Decimal("0.00")),))

    def test_rejects_duplicates_and_foreign_items(self) -> None:
        with self.assertRaises(CostAttributionError):
            attribute_wave_costs([receipt(), receipt(status="pending")])
        with self.assertRaises(CostAttributionError):
            attribute_wave_costs([{"receipt_id": "r-1"}])  # type: ignore[list-item]
        with self.assertRaises(CostAttributionError):
            attribute_wave_costs([receipt()], depth=0)

    def test_accepts_generators(self) -> None:
        result = attribute_wave_costs(r for r in sample_receipts())
        self.assertEqual(result.total, Decimal("20.01"))


class TestOutputs(unittest.TestCase):
    def test_to_dict_is_json_ready(self) -> None:
        data = attribute_wave_costs(sample_receipts()).to_dict()
        self.assertEqual(data["total"], "20.01")
        self.assertEqual(data["by_task_tier"], {"Graded": "16.01", "standard": "4.00"})
        self.assertEqual(
            data["by_repo_visibility"], {"private repo": "4.00", "public repo": "16.01"}
        )
        text = json.dumps(data, sort_keys=True)
        self.assertEqual(json.loads(text), data)

    def test_markdown_report(self) -> None:
        text = render_attribution_markdown(attribute_wave_costs(sample_receipts()))
        self.assertTrue(text.startswith("# Settled wave cost attribution\n"))
        self.assertIn("- Total settled cost: 20.01", text)
        self.assertIn("| `src/repo_ready` | 11.01 |", text)
        self.assertIn("| `Graded` | 16.01 |", text)
        self.assertIn("| `private repo` | 4.00 |", text)
        self.assertTrue(text.rstrip().endswith("The Ormas team"))
        self.assertEqual(
            text, render_attribution_markdown(attribute_wave_costs(sample_receipts()))
        )

    def test_markdown_report_for_empty_attribution(self) -> None:
        text = render_attribution_markdown(attribute_wave_costs([]))
        self.assertEqual(text.count("| _none_ | 0.00 |"), 4)


if __name__ == "__main__":
    unittest.main()
