"""
test_ai_interface.py
--------------------
Unit tests for the AI interface module.
Uses mocking so tests run without a real Anthropic API key.
"""

import sys
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_interface import parse_query_to_params, explain_results, _fallback_explanation
from optimizer import OptimizationParams, OptimizationResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_mock_client(response_text: str) -> MagicMock:
    """Build a mock Anthropic client that returns a fixed text response."""
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text=response_text)]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    return mock_client


def make_sample_result() -> OptimizationResult:
    return OptimizationResult(
        status="Optimal",
        total_npv=42.5,
        schedule={1: [0, 1, 2], 2: [3, 4, 5], 3: [6, 7]},
        blocks_mined=8,
        blocks_available=10,
        utilization_by_period={1: 75.0, 2: 75.0, 3: 50.0},
        avg_grade_by_period={1: 1.8, 2: 1.6, 3: 2.0},
        npv_by_period={1: 20.0, 2: 15.0, 3: 7.5},
        solver_message="Test",
        model_stats={"num_variables": 30, "num_constraints": 25,
                     "num_blocks_input": 10, "num_periods": 3},
    )


# ── Tests: parse_query_to_params ──────────────────────────────────────────────

class TestParseQueryToParams:

    def test_valid_json_response(self):
        mock_json = json.dumps({
            "num_blocks": 15,
            "num_periods": 4,
            "capacity_per_period": 5,
            "discount_rate": 0.12,
            "min_grade_target": 1.5,
            "enforce_precedence": True,
        })
        client = make_mock_client(mock_json)
        params, num_blocks = parse_query_to_params("test query", client=client)
        assert isinstance(params, OptimizationParams)
        assert num_blocks == 15
        assert params.num_periods == 4
        assert params.capacity_per_period == 5
        assert abs(params.discount_rate - 0.12) < 1e-9
        assert params.min_grade_target == 1.5

    def test_json_with_markdown_fences(self):
        """LLM sometimes wraps JSON in ```json ... ```"""
        mock_response = '```json\n{"num_blocks": 20, "num_periods": 3, "capacity_per_period": 8, "discount_rate": 0.10, "min_grade_target": null, "enforce_precedence": true}\n```'
        client = make_mock_client(mock_response)
        params, num_blocks = parse_query_to_params("20 blocks 3 periods", client=client)
        assert num_blocks == 20
        assert params.num_periods == 3

    def test_malformed_json_returns_defaults(self):
        client = make_mock_client("This is not JSON at all!")
        params, num_blocks = parse_query_to_params("something", client=client)
        assert isinstance(params, OptimizationParams)
        # Should fall back to defaults
        assert params.num_periods == 3
        assert params.capacity_per_period == 8

    def test_partial_json_uses_defaults_for_missing(self):
        partial = json.dumps({"num_blocks": 25, "num_periods": 5})
        client = make_mock_client(partial)
        params, num_blocks = parse_query_to_params("25 blocks 5 periods", client=client)
        assert num_blocks == 25
        assert params.num_periods == 5
        assert params.capacity_per_period == 8   # default
        assert abs(params.discount_rate - 0.10) < 1e-9  # default

    def test_null_grade_target(self):
        mock_json = json.dumps({
            "num_blocks": 10, "num_periods": 2,
            "capacity_per_period": 5, "discount_rate": 0.10,
            "min_grade_target": None, "enforce_precedence": True,
        })
        client = make_mock_client(mock_json)
        params, _ = parse_query_to_params("test", client=client)
        assert params.min_grade_target is None


# ── Tests: explain_results ────────────────────────────────────────────────────

class TestExplainResults:

    def test_returns_string(self):
        result = make_sample_result()
        explanation_text = "The optimizer found an optimal schedule with 8 blocks mined."
        client = make_mock_client(explanation_text)
        explanation = explain_results(result, "test query", client=client)
        assert isinstance(explanation, str)
        assert len(explanation) > 0

    def test_calls_api_once(self):
        result = make_sample_result()
        client = make_mock_client("Some explanation.")
        explain_results(result, "test query", client=client)
        client.messages.create.assert_called_once()

    def test_fallback_explanation_no_client(self):
        result = make_sample_result()
        explanation = _fallback_explanation(result)
        assert "Optimal" in explanation
        assert "42.5" in explanation or "42" in explanation

    def test_fallback_includes_all_periods(self):
        result = make_sample_result()
        explanation = _fallback_explanation(result)
        assert "Period 1" in explanation
        assert "Period 2" in explanation
        assert "Period 3" in explanation
