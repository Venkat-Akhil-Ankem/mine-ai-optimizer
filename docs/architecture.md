# System Architecture

## Overview

The Mine AI Optimizer uses a **two-LLM-call pipeline** wrapped around a classical LP solver.

```
User Input (natural language)
        │
        ▼
┌────────────────────────────────┐
│  LLM CALL 1: Query Parser      │
│  Model:  claude-sonnet-4       │
│  Input:  user's free text      │
│  Output: JSON parameters       │
│  File:   ai_interface.py       │
│  Prompt: PARSE_SYSTEM_PROMPT   │
└──────────────┬─────────────────┘
               │  {num_blocks, num_periods,
               │   capacity, discount_rate, ...}
               ▼
┌────────────────────────────────┐
│  DATA GENERATOR                │
│  File: data_generator.py       │
│  Generates synthetic blocks    │
│  with grade, tonnage, NPV      │
└──────────────┬─────────────────┘
               │  list of Block dicts
               ▼
┌────────────────────────────────┐
│  LP OPTIMIZER                  │
│  File: optimizer.py            │
│  Library: PuLP + CBC solver    │
│  Model: MIP (binary variables) │
│  Objective: max discounted NPV │
│  Constraints:                  │
│    - Each block mined ≤ 1x     │
│    - Capacity per period       │
│    - Precedence (bench order)  │
│    - Grade blending (optional) │
└──────────────┬─────────────────┘
               │  OptimizationResult
               │  (schedule, NPV, KPIs)
               ▼
┌────────────────────────────────┐
│  LLM CALL 2: Result Explainer  │
│  Model:  claude-sonnet-4       │
│  Input:  optimization results  │
│  Output: plain-English summary │
│  File:   ai_interface.py       │
│  Prompt: EXPLAIN_SYSTEM_PROMPT │
└──────────────┬─────────────────┘
               │  explanation string
               ▼
┌────────────────────────────────┐
│  PRESENTATION LAYER            │
│  Web:  Flask app (app.py)      │
│  CLI:  ai_interface __main__   │
└────────────────────────────────┘
```

## Key Design Decisions

### 1. Structured Output from LLM
Rather than parsing open-ended text, we prompt the LLM to emit **only JSON**
with a fixed schema. This is more reliable than regex-based extraction and
demonstrates the "LLM as structured parser" pattern common in production GenAI.

### 2. Separation of Concerns
- `data_generator.py` — pure data; no AI, no optimization
- `optimizer.py` — pure OR; no AI, no web framework
- `ai_interface.py` — orchestration layer connecting AI ↔ OR
- `app.py` — presentation only; delegates all logic to ai_interface

This makes each module independently testable.

### 3. Graceful Degradation
If the LLM returns malformed JSON, defaults kick in and the LP still runs.
If no API key is set, a rule-based fallback explanation is used.
The OR core always works without a live API.

### 4. LP Relaxation Strategy
For speed and demo purposes, PuLP is configured with binary variables.
For large real-world instances (MineLib benchmark scale, 10k+ blocks),
you would use a LP relaxation + rounding or a commercial solver (Gurobi, CPLEX).

## Data Flow Diagram

```
.env  ──→  ANTHROPIC_API_KEY ──→  anthropic.Anthropic()
                                         │
user query ──────────────────────────────┤
                                         ▼
                                  parse_query_to_params()
                                         │
                                         ▼
                             generate_mine_blocks(num_blocks)
                                         │
                                         ▼
                              solve_mine_schedule(blocks, params)
                                         │
                                         ▼
                               explain_results(result, query)
                                         │
                                         ▼
                                  JSON response / CLI output
```

## File Responsibilities

| File | Responsibility | Dependencies |
|---|---|---|
| `data_generator.py` | Synthetic mine data | numpy |
| `optimizer.py` | LP formulation & solving | pulp, numpy |
| `ai_interface.py` | LLM calls + orchestration | anthropic, optimizer, data_generator |
| `app.py` | Web server & HTML UI | flask, ai_interface |
| `tests/test_optimizer.py` | OR unit tests | pytest, optimizer, data_generator |
| `tests/test_ai_interface.py` | AI unit tests (mocked) | pytest, unittest.mock |
