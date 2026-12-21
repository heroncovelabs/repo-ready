"""Deterministic unit tests for the miner delivery scorecard."""

from __future__ import annotations

import pytest

from repo_ready.bt_subnet_miner_delivery_scorecard import (
    REPO_PRIVATE,
    REPO_PUBLIC,
    DeliveryScorecard,
    MinerDeliveryStats,
    build_scorecard,
    median,
    render_scorecard_markdown,
)


def record(
    miner: str = "miner-a",
    repo: str = "public",
    accepted: object = True,
    wall_time_s: object = 100.0,
    estimate_s: object = 100.0,
    settled_s: object = 100.0,
) -> dict[str, object]:
    """Build one delivery record with overridable fields."""
    return {
        "miner": miner,
        "repo": repo,
        "accepted": accepted,
        "wall_time_s": wall_time_s,
        "estimate_s": estimate_s,
        "settled_s": settled_s,
    }


def test_repo_kind_constants() -> None:
    assert REPO_PUBLIC == "public"
    assert REPO_PRIVATE == "private"


def test_empty_input_yields_zeroed_overall() -> None:
    scorecard = build_scorecard([])
    assert isinstance(scorecard, DeliveryScorecard)
    assert scorecard.miners == ()
    assert scorecard.skipped == 0
    overall = scorecard.overall
    assert overall.miner == "overall"
    assert overall.deliveries == 0
    assert overall.graded == 0
    assert overall.accepted == 0
    assert overall.acceptance_rate == 0.0
    assert overall.median_wall_time_s == 0.0
    assert overall.settled_to_estimate == 0.0
    assert overall.public_repo_deliveries == 0
    assert overall.private_repo_deliveries == 0


def test_acceptance_rate_counts_only_graded_deliveries() -> None:
    scorecard = build_scorecard(
        [
            record(accepted=True),
            record(accepted=False),
            record(accepted=None),
        ]
    )
    stats = scorecard.miners[0]
    assert stats.deliveries == 3
    assert stats.graded == 2
    assert stats.accepted == 1
    assert stats.acceptance_rate == 0.5


def test_acceptance_rate_is_zero_when_nothing_graded() -> None:
    scorecard = build_scorecard([record(accepted=None), record(accepted=None)])
    stats = scorecard.miners[0]
    assert stats.graded == 0
    assert stats.acceptance_rate == 0.0


def test_acceptance_rate_rounds_to_four_places() -> None:
    scorecard = build_scorecard(
        [record(accepted=True), record(accepted=False), record(accepted=False)]
    )
    assert scorecard.miners[0].acceptance_rate == 0.3333


def test_median_wall_time_odd_and_even() -> None:
    odd = build_scorecard(
        [record(wall_time_s=30.0), record(wall_time_s=10.0), record(wall_time_s=20.0)]
    )
    assert odd.miners[0].median_wall_time_s == 20.0

    even = build_scorecard(
        [record(wall_time_s=40.0), record(wall_time_s=10.0), record(wall_time_s=20.0),
         record(wall_time_s=30.0)]
    )
    assert even.miners[0].median_wall_time_s == 25.0


def test_median_helper() -> None:
    assert median([]) == 0.0
    assert median([5.0]) == 5.0
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 3.0, 2.0]) == 2.5


def test_settled_to_estimate_uses_sums() -> None:
    scorecard = build_scorecard(
        [
            record(estimate_s=100.0, settled_s=120.0),
            record(estimate_s=300.0, settled_s=270.0),
        ]
    )
    # (120 + 270) / (100 + 300) = 0.975
    assert scorecard.miners[0].settled_to_estimate == 0.975


def test_settled_to_estimate_zero_when_no_estimate() -> None:
    scorecard = build_scorecard([record(estimate_s=0.0, settled_s=50.0)])
    assert scorecard.miners[0].settled_to_estimate == 0.0


def test_settled_to_estimate_rounds_to_four_places() -> None:
    scorecard = build_scorecard([record(estimate_s=3.0, settled_s=1.0)])
    assert scorecard.miners[0].settled_to_estimate == 0.3333


def test_repo_kind_counts() -> None:
    scorecard = build_scorecard(
        [
            record(repo="public"),
            record(repo="PUBLIC"),
            record(repo="private"),
        ]
    )
    stats = scorecard.miners[0]
    assert stats.public_repo_deliveries == 2
    assert stats.private_repo_deliveries == 1


def test_miners_are_grouped_and_sorted() -> None:
    scorecard = build_scorecard(
        [
            record(miner="miner-b", accepted=True),
            record(miner="miner-a", accepted=False),
            record(miner="miner-b", accepted=False),
        ]
    )
    assert [stats.miner for stats in scorecard.miners] == ["miner-a", "miner-b"]
    assert scorecard.miners[0].acceptance_rate == 0.0
    assert scorecard.miners[1].acceptance_rate == 0.5
    assert scorecard.overall.deliveries == 3
    assert scorecard.overall.accepted == 1
    assert scorecard.overall.acceptance_rate == 0.3333


def test_miner_names_are_stripped() -> None:
    scorecard = build_scorecard([record(miner="  miner-a  "), record(miner="miner-a")])
    assert len(scorecard.miners) == 1
    assert scorecard.miners[0].miner == "miner-a"
    assert scorecard.miners[0].deliveries == 2


def test_output_is_independent_of_input_order() -> None:
    records = [
        record(miner="miner-b", accepted=True, wall_time_s=10.0),
        record(miner="miner-a", accepted=False, wall_time_s=90.0),
        record(miner="miner-a", accepted=True, wall_time_s=30.0),
    ]
    assert build_scorecard(records) == build_scorecard(list(reversed(records)))


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-mapping",
        None,
        42,
        ["miner-a"],
        {},
        {"miner": "", "repo": "public", "wall_time_s": 1.0, "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": 7, "repo": "public", "wall_time_s": 1.0, "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": "m", "repo": "mirror", "wall_time_s": 1.0, "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": "m", "repo": "public", "wall_time_s": -1.0, "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": "m", "repo": "public", "wall_time_s": True, "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": "m", "repo": "public", "wall_time_s": "1", "estimate_s": 1.0, "settled_s": 1.0},
        {"miner": "m", "repo": "public", "wall_time_s": 1.0, "estimate_s": None, "settled_s": 1.0},
        {"miner": "m", "repo": "public", "wall_time_s": 1.0, "estimate_s": 1.0},
        {
            "miner": "m",
            "repo": "public",
            "accepted": "yes",
            "wall_time_s": 1.0,
            "estimate_s": 1.0,
            "settled_s": 1.0,
        },
    ],
)
def test_malformed_records_are_skipped_and_counted(bad: object) -> None:
    scorecard = build_scorecard([bad, record()])
    assert scorecard.skipped == 1
    assert scorecard.overall.deliveries == 1
    assert scorecard.overall.accepted == 1


def test_non_finite_numbers_are_skipped() -> None:
    scorecard = build_scorecard(
        [
            record(wall_time_s=float("nan")),
            record(estimate_s=float("inf")),
            record(settled_s=float("-inf")),
        ]
    )
    assert scorecard.skipped == 3
    assert scorecard.miners == ()


def test_integer_inputs_are_accepted() -> None:
    scorecard = build_scorecard([record(wall_time_s=10, estimate_s=4, settled_s=5)])
    stats = scorecard.miners[0]
    assert stats.median_wall_time_s == 10.0
    assert stats.settled_to_estimate == 1.25


@pytest.mark.parametrize("bad", ["records", b"records", None, 3, {"miner": "m"}])
def test_non_sequence_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        build_scorecard(bad)  # type: ignore[arg-type]


def test_stats_are_frozen() -> None:
    stats = build_scorecard([record()]).miners[0]
    assert isinstance(stats, MinerDeliveryStats)
    with pytest.raises(Exception):
        stats.accepted = 5  # type: ignore[misc]


def test_markdown_renders_aggregates_and_signature() -> None:
    scorecard = build_scorecard(
        [
            record(miner="miner-a", repo="public", accepted=True, wall_time_s=10.0),
            record(miner="miner-b", repo="private", accepted=False, wall_time_s=30.0),
        ]
    )
    text = render_scorecard_markdown(scorecard)
    assert text.startswith("# Miner delivery scorecard")
    assert "50.0%" in text
    assert "Median delivery wall time: 20.0s" in text
    assert "Settled-to-estimate ratio: 1.0000" in text
    assert "Public repo deliveries: 1" in text
    assert "Private repo deliveries: 1" in text
    assert "| miner-a |" in text
    assert "| miner-b |" in text
    assert text.rstrip().endswith("_Signed: The Ormas team._")


def test_markdown_handles_empty_scorecard() -> None:
    text = render_scorecard_markdown(build_scorecard([]))
    assert "_no valid deliveries_" in text
    assert "Malformed records skipped" not in text


def test_markdown_reports_skipped_records() -> None:
    text = render_scorecard_markdown(build_scorecard([record(), "bad"]))
    assert "Malformed records skipped: 1" in text


def test_markdown_escapes_table_cells() -> None:
    text = render_scorecard_markdown(build_scorecard([record(miner="miner|a")]))
    assert "miner\\|a" in text


def test_markdown_is_deterministic() -> None:
    records = [record(miner="miner-b"), record(miner="miner-a", accepted=False)]
    first = render_scorecard_markdown(build_scorecard(records))
    second = render_scorecard_markdown(build_scorecard(list(reversed(records))))
    assert first == second


def test_terminology_avoids_personal_and_provider_names() -> None:
    text = render_scorecard_markdown(build_scorecard([record()])).lower()
    for forbidden in ("openai", "anthropic", "claude", "gpt", "gemini", "llama", "margin", "reserve"):
        assert forbidden not in text
    assert "graded" in text
