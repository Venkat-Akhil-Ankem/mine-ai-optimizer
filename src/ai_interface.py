"""
ai_interface.py
---------------
Integrates the Anthropic Claude API into the mine optimizer pipeline.

Two responsibilities:
  1. PARSE: Convert a natural-language query into structured optimizer parameters (JSON)
  2. EXPLAIN: Convert raw optimization results into a plain-English summary

This demonstrates core GenAI / prompt engineering patterns:
  - Structured output extraction from LLMs
  - Chaining LLM calls with downstream tools
  - Robust JSON parsing with fallback defaults
  - System vs. user prompt design
"""

import os
import json
import re
import sys
from pathlib import Path
from typing import Optional

import anthropic
from dotenv import load_dotenv

# Add src/ to path so we can import sibling modules
sys.path.insert(0, str(Path(__file__).parent))

from optimizer import OptimizationParams, OptimizationResult, solve_mine_schedule, result_to_dict
from data_generator import generate_mine_blocks, generate_precedence_constraints

load_dotenv()

# ── Prompt Templates ──────────────────────────────────────────────────────────

PARSE_SYSTEM_PROMPT = """You are an operations research assistant specializing in open-pit mine scheduling.
Your job is to extract structured optimization parameters from a user's natural language description.

Always respond with ONLY a valid JSON object — no markdown, no explanation, no extra text.
Use these exact keys:
{
  "num_blocks": <integer, default 20>,
  "num_periods": <integer, default 3>,
  "capacity_per_period": <integer, default 8>,
  "discount_rate": <float between 0.0 and 0.5, default 0.10>,
  "min_grade_target": <float or null, default null>,
  "enforce_precedence": <boolean, default true>
}

Rules:
- If a value is not mentioned, use the default.
- num_blocks must be between 5 and 100.
- num_periods must be between 1 and 10.
- capacity_per_period must be at least 1 and at most num_blocks.
- discount_rate is annual; 10% = 0.10.
- min_grade_target is in g/t; only set if user mentions grade targets.
"""

EXPLAIN_SYSTEM_PROMPT = """You are a mine planning engineer and AI assistant.
You will be given optimization results from a mine production scheduling model.
Write a clear, professional explanation of the results for a non-technical audience.

Your explanation should:
1. State whether an optimal solution was found.
2. Summarize the total NPV and how many blocks were scheduled.
3. Briefly describe the schedule period by period (which period is most productive, etc).
4. Note any interesting patterns (e.g., early-period mining maximizes NPV due to discounting).
5. Keep it concise — 4 to 6 sentences maximum.

Do NOT use bullet points. Write in flowing paragraphs.
"""


# ── Core Functions ────────────────────────────────────────────────────────────

def parse_query_to_params(
    user_query: str,
    client: Optional[anthropic.Anthropic] = None,
) -> OptimizationParams:
    """
    Use Claude to extract optimizer parameters from a natural-language query.

    Parameters
    ----------
    user_query : The user's plain-English description of their mine problem.
    client     : Optional pre-built Anthropic client (useful for testing).

    Returns
    -------
    OptimizationParams populated from the LLM response (with safe defaults).
    """
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Set it in your .env file."
            )
        client = anthropic.Anthropic(api_key=api_key)

    print("🤖 Calling Claude to parse your query...")

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        system=PARSE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_query}],
    )

    raw = message.content[0].text.strip()
    print(f"   LLM raw response: {raw}")

    # Robust JSON extraction — handles accidental markdown fences
    json_match = re.search(r'\{.*\}', raw, re.DOTALL)
    if not json_match:
        print("   ⚠️  Could not parse JSON from LLM. Using defaults.")
        return OptimizationParams()

    try:
        parsed = json.loads(json_match.group())
    except json.JSONDecodeError:
        print("   ⚠️  JSON decode error. Using defaults.")
        return OptimizationParams()

    # Build OptimizationParams with safe type coercion
    return OptimizationParams(
        num_periods=int(parsed.get("num_periods", 3)),
        capacity_per_period=int(parsed.get("capacity_per_period", 8)),
        discount_rate=float(parsed.get("discount_rate", 0.10)),
        min_grade_target=parsed.get("min_grade_target"),
        enforce_precedence=bool(parsed.get("enforce_precedence", True)),
    ), int(parsed.get("num_blocks", 20))


def explain_results(
    result: OptimizationResult,
    original_query: str,
    client: Optional[anthropic.Anthropic] = None,
) -> str:
    """
    Use Claude to generate a plain-English explanation of optimization results.

    Parameters
    ----------
    result         : The OptimizationResult from the LP solver.
    original_query : The user's original query (for context).
    client         : Optional pre-built Anthropic client.

    Returns
    -------
    A human-readable explanation string.
    """
    if client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            return _fallback_explanation(result)
        client = anthropic.Anthropic(api_key=api_key)

    result_dict = result_to_dict(result)

    user_content = f"""
The user asked: "{original_query}"

Optimization results:
- Status: {result_dict['status']}
- Total discounted NPV: ${result_dict['total_npv']:.2f}k
- Blocks scheduled: {result_dict['blocks_mined']} out of {result_dict['blocks_available']} ore blocks
- Schedule by period:
{_format_schedule_for_prompt(result)}
- Model had {result_dict['model_stats']['num_variables']} decision variables
  and {result_dict['model_stats']['num_constraints']} constraints.

Write a clear, professional explanation of these results.
"""

    print("🤖 Calling Claude to explain the results...")
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=400,
        system=EXPLAIN_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )

    return message.content[0].text.strip()


def _format_schedule_for_prompt(result: OptimizationResult) -> str:
    lines = []
    for t, block_ids in result.schedule.items():
        grade = result.avg_grade_by_period.get(t, 0)
        npv = result.npv_by_period.get(t, 0)
        util = result.utilization_by_period.get(t, 0)
        lines.append(
            f"  Period {t}: {len(block_ids)} blocks | NPV ${npv:.2f}k | "
            f"Avg grade {grade} g/t | Capacity used {util}%"
        )
    return "\n".join(lines)


def _fallback_explanation(result: OptimizationResult) -> str:
    """Simple rule-based fallback if no API key is available."""
    lines = [
        f"Optimization completed with status: {result.status}.",
        f"Total discounted NPV: ${result.total_npv:.2f}k.",
        f"{result.blocks_mined} of {result.blocks_available} ore blocks were scheduled.",
    ]
    for t, blocks in result.schedule.items():
        lines.append(
            f"Period {t}: {len(blocks)} blocks | NPV ${result.npv_by_period[t]:.2f}k"
        )
    return " ".join(lines)


def run_full_pipeline(user_query: str) -> dict:
    """
    End-to-end pipeline:
      1. Parse query → params (LLM call 1)
      2. Generate synthetic mine data
      3. Solve LP
      4. Explain results (LLM call 2)

    Returns a dict suitable for JSON serialization / API response.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    client = anthropic.Anthropic(api_key=api_key) if api_key else None

    # Step 1: Parse query
    try:
        params, num_blocks = parse_query_to_params(user_query, client)
    except Exception as e:
        print(f"   Parse failed: {e}. Using defaults.")
        params = OptimizationParams()
        num_blocks = 20

    print(f"   Params: {num_blocks} blocks, {params.num_periods} periods, "
          f"capacity={params.capacity_per_period}, grade_target={params.min_grade_target}")

    # Step 2: Generate data
    blocks = generate_mine_blocks(num_blocks=num_blocks)
    precedences = generate_precedence_constraints(blocks) if params.enforce_precedence else []

    # Step 3: Solve LP
    print("⚙️  Solving LP...")
    result = solve_mine_schedule(blocks, params, precedences)
    print(f"   Status: {result.status} | NPV: ${result.total_npv:.2f}k")

    # Step 4: Explain
    if client:
        explanation = explain_results(result, user_query, client)
    else:
        explanation = _fallback_explanation(result)

    return {
        "query": user_query,
        "params": {
            "num_blocks": num_blocks,
            "num_periods": params.num_periods,
            "capacity_per_period": params.capacity_per_period,
            "discount_rate": params.discount_rate,
            "min_grade_target": params.min_grade_target,
        },
        "result": result_to_dict(result),
        "explanation": explanation,
        "blocks_sample": blocks[:5],  # first 5 blocks for display
    }


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  ⛏️  Mine AI Optimizer — CLI Mode")
    print("=" * 60)
    print("Type a natural language description of your mine scheduling")
    print("problem, then press Enter. Type 'quit' to exit.\n")

    SAMPLE_QUERIES = [
        "Schedule 15 blocks over 3 periods, max 6 blocks per period.",
        "I have 20 ore blocks to mine over 4 years. Max capacity 7 per year. Target grade > 1.5 g/t.",
        "Optimize 25 blocks over 5 periods with capacity 6 per period and 10% discount rate.",
    ]

    print("Example queries:")
    for i, q in enumerate(SAMPLE_QUERIES, 1):
        print(f"  {i}. {q}")
    print()

    while True:
        user_input = input("Your query > ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        print()
        output = run_full_pipeline(user_input)

        print("\n" + "─" * 60)
        print(f"📊 RESULTS")
        print("─" * 60)
        print(f"Status:        {output['result']['status']}")
        print(f"Total NPV:     ${output['result']['total_npv']:.2f}k")
        print(f"Blocks mined:  {output['result']['blocks_mined']} / {output['result']['blocks_available']}")
        print()
        for t in range(1, output['params']['num_periods'] + 1):
            ts = str(t)
            n = len(output['result']['schedule'].get(ts, []))
            npv = output['result']['npv_by_period'].get(ts, 0)
            grade = output['result']['avg_grade_by_period'].get(ts, 0)
            print(f"  Period {t}: {n} blocks | NPV ${npv:.2f}k | Grade {grade} g/t")

        print()
        print("💬 AI Explanation:")
        print(output['explanation'])
        print("─" * 60 + "\n")
