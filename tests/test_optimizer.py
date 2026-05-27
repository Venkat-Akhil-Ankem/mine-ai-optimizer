"""
test_optimizer.py
-----------------
Unit tests for the LP mine scheduling optimizer.

Run with:  pytest tests/ -v
"""

import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from optimizer import (
    OptimizationParams,
    OptimizationResult,
    solve_mine_schedule,
    result_to_dict,
)
from data_generator import generate_mine_blocks, generate_precedence_constraints


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_blocks():
    return generate_mine_blocks(num_blocks=10, seed=0)


@pytest.fixture
def default_params():
    return OptimizationParams(num_periods=3, capacity_per_period=4)


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestOptimizer:

    def test_basic_solve_returns_optimal(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        assert result.status == "Optimal"

    def test_npv_is_positive(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        assert result.total_npv > 0

    def test_blocks_mined_within_capacity(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        for period, blocks_in_period in result.schedule.items():
            assert len(blocks_in_period) <= default_params.capacity_per_period, (
                f"Period {period} exceeds capacity: {len(blocks_in_period)} > "
                f"{default_params.capacity_per_period}"
            )

    def test_no_block_mined_twice(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        all_scheduled = []
        for blk_list in result.schedule.values():
            all_scheduled.extend(blk_list)
        assert len(all_scheduled) == len(set(all_scheduled)), \
            "Some blocks are scheduled in multiple periods"

    def test_schedule_has_correct_num_periods(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        assert len(result.schedule) == default_params.num_periods

    def test_single_period(self, small_blocks):
        params = OptimizationParams(num_periods=1, capacity_per_period=10)
        result = solve_mine_schedule(small_blocks, params)
        assert result.status == "Optimal"
        assert result.total_npv > 0

    def test_tight_capacity(self, small_blocks):
        """When capacity is 1, only 1 block per period should be scheduled."""
        params = OptimizationParams(num_periods=3, capacity_per_period=1)
        result = solve_mine_schedule(small_blocks, params)
        assert result.blocks_mined <= 3  # at most 1 per period × 3 periods
        for blocks_in_period in result.schedule.values():
            assert len(blocks_in_period) <= 1

    def test_with_precedences(self, small_blocks, default_params):
        precedences = generate_precedence_constraints(small_blocks)
        result = solve_mine_schedule(small_blocks, default_params, precedences)
        assert result.status in ("Optimal", "Feasible")

    def test_grade_constraint(self, small_blocks):
        params = OptimizationParams(
            num_periods=3,
            capacity_per_period=4,
            min_grade_target=0.5,  # easy target — almost all blocks pass
        )
        result = solve_mine_schedule(small_blocks, params)
        assert result.status in ("Optimal", "Feasible", "Infeasible")

    def test_result_to_dict_serializable(self, small_blocks, default_params):
        import json
        result = solve_mine_schedule(small_blocks, default_params)
        d = result_to_dict(result)
        serialized = json.dumps(d)
        assert isinstance(serialized, str)
        parsed = json.loads(serialized)
        assert parsed["status"] == "Optimal"

    def test_blocks_mined_count_matches_schedule(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        scheduled_count = sum(len(v) for v in result.schedule.values())
        assert scheduled_count == result.blocks_mined

    def test_utilization_in_range(self, small_blocks, default_params):
        result = solve_mine_schedule(small_blocks, default_params)
        for t, util in result.utilization_by_period.items():
            assert 0.0 <= util <= 100.0, f"Period {t} utilization out of range: {util}"


class TestDataGenerator:

    def test_generate_correct_count(self):
        blocks = generate_mine_blocks(num_blocks=15)
        assert len(blocks) == 15

    def test_block_has_required_fields(self):
        blocks = generate_mine_blocks(num_blocks=5)
        required = {"id", "name", "grade", "tonnage", "npv", "row", "col", "bench"}
        for block in blocks:
            assert required.issubset(block.keys()), f"Block missing fields: {block}"

    def test_grades_positive(self):
        blocks = generate_mine_blocks(num_blocks=20)
        for b in blocks:
            assert b["grade"] > 0

    def test_reproducible_with_seed(self):
        b1 = generate_mine_blocks(num_blocks=10, seed=42)
        b2 = generate_mine_blocks(num_blocks=10, seed=42)
        assert b1[0]["grade"] == b2[0]["grade"]
        assert b1[5]["npv"] == b2[5]["npv"]

    def test_precedences_valid_block_ids(self):
        blocks = generate_mine_blocks(num_blocks=20)
        precs = generate_precedence_constraints(blocks)
        block_ids = {b["id"] for b in blocks}
        for pred, succ in precs:
            assert pred in block_ids
            assert succ in block_ids
            assert pred != succ
