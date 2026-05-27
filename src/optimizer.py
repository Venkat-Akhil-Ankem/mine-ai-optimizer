"""
optimizer.py
------------
Linear Programming model for open-pit mine production scheduling.

This module formulates and solves the classic mine block scheduling problem:
  - Decide WHICH blocks to mine in WHICH time period
  - Subject to: capacity limits, precedence (slope stability), grade targets
  - Objective: maximize total discounted NPV

This is a simplified version of problems found in the MineLib benchmark library
(Espinoza et al., 2013 — https://mansci-web.uai.cl/minelib/).

Mathematical Formulation
------------------------
Sets:
  B = set of ore blocks {0, ..., N-1}
  T = set of time periods {1, ..., P}

Decision Variables:
  x[i][t] ∈ {0, 1}  = 1 if block i is mined in period t

Objective (Maximize NPV):
  max  Σ_i Σ_t  npv[i] * discount[t] * x[i][t]

Subject to:
  (1) Each block mined at most once:
        Σ_t x[i][t] <= 1   for all i ∈ B

  (2) Capacity per period:
        Σ_i x[i][t] <= capacity[t]   for all t ∈ T

  (3) Precedence (bench mining order):
        Σ_τ<=t x[pred][τ] >= Σ_τ<=t x[succ][τ]   for each (pred, succ) pair

  (4) Grade blending (optional):
        Σ_i grade[i]*x[i][t] / Σ_i x[i][t] >= min_grade   for all t
        (linearized as: Σ_i (grade[i] - min_grade) * x[i][t] >= 0)
"""

from dataclasses import dataclass, field
from typing import Optional
import pulp
import numpy as np


@dataclass
class OptimizationParams:
    """Parameters controlling the LP optimization run."""
    num_periods: int = 3
    capacity_per_period: int = 8          # max blocks mined per period
    discount_rate: float = 0.10           # annual discount rate (10%)
    min_grade_target: Optional[float] = None  # minimum avg grade per period
    enforce_precedence: bool = True
    time_limit_seconds: int = 30          # solver time limit


@dataclass
class OptimizationResult:
    """Results returned after solving the LP."""
    status: str                           # "Optimal", "Feasible", "Infeasible"
    total_npv: float                      # total discounted NPV achieved
    schedule: dict[int, list[int]]        # {period: [block_ids mined]}
    blocks_mined: int                     # total blocks scheduled
    blocks_available: int                 # total blocks in input
    utilization_by_period: dict[int, float]   # capacity used each period
    avg_grade_by_period: dict[int, float]     # average ore grade per period
    npv_by_period: dict[int, float]           # NPV contribution per period
    solver_message: str = ""
    model_stats: dict = field(default_factory=dict)


def solve_mine_schedule(
    blocks: list[dict],
    params: OptimizationParams,
    precedences: Optional[list[tuple[int, int]]] = None,
) -> OptimizationResult:
    """
    Formulate and solve the mine production scheduling LP.

    Parameters
    ----------
    blocks       : list of block dicts (from data_generator or user data)
    params       : OptimizationParams instance
    precedences  : list of (predecessor_id, successor_id) tuples

    Returns
    -------
    OptimizationResult with schedule and KPIs
    """
    if precedences is None:
        precedences = []

    # Filter to ore blocks only (waste blocks have negative NPV — skip them)
    ore_blocks = [b for b in blocks if b.get("npv", 0) > 0]
    if not ore_blocks:
        ore_blocks = blocks  # fallback: use all blocks

    n_blocks = len(ore_blocks)
    T = list(range(1, params.num_periods + 1))
    block_ids = [b["id"] for b in ore_blocks]
    block_by_id = {b["id"]: b for b in ore_blocks}

    # Discount factors: period t gets factor 1/(1+r)^(t-1)
    discount = {t: 1.0 / (1 + params.discount_rate) ** (t - 1) for t in T}

    # ── Build PuLP model ──────────────────────────────────────────────────────
    model = pulp.LpProblem("Mine_Block_Scheduling", pulp.LpMaximize)

    # Decision variables: x[i][t] = 1 if block i mined in period t
    x = {
        (i, t): pulp.LpVariable(f"x_{i}_{t}", cat="Binary")
        for i in block_ids
        for t in T
    }

    # ── Objective: maximize discounted NPV ────────────────────────────────────
    model += pulp.lpSum(
        block_by_id[i]["npv"] * discount[t] * x[(i, t)]
        for i in block_ids
        for t in T
    ), "Maximize_NPV"

    # ── Constraints ───────────────────────────────────────────────────────────

    # (1) Each block mined at most once across all periods
    for i in block_ids:
        model += (
            pulp.lpSum(x[(i, t)] for t in T) <= 1,
            f"Mine_Once_{i}"
        )

    # (2) Capacity per period
    for t in T:
        model += (
            pulp.lpSum(x[(i, t)] for i in block_ids) <= params.capacity_per_period,
            f"Capacity_Period_{t}"
        )

    # (3) Precedence constraints (simplified: predecessor must be mined first)
    ore_id_set = set(block_ids)
    for pred_id, succ_id in precedences:
        if pred_id in ore_id_set and succ_id in ore_id_set:
            for t in T:
                model += (
                    pulp.lpSum(x[(pred_id, tau)] for tau in T if tau <= t) >=
                    pulp.lpSum(x[(succ_id, tau)] for tau in T if tau <= t),
                    f"Prec_{pred_id}_{succ_id}_t{t}"
                )

    # (4) Grade blending constraint (optional)
    if params.min_grade_target is not None:
        for t in T:
            model += (
                pulp.lpSum(
                    (block_by_id[i]["grade"] - params.min_grade_target) * x[(i, t)]
                    for i in block_ids
                ) >= 0,
                f"Grade_Blend_Period_{t}"
            )

    # ── Solve ─────────────────────────────────────────────────────────────────
    solver = pulp.PULP_CBC_CMD(
        msg=0,
        timeLimit=params.time_limit_seconds,
    )
    model.solve(solver)

    status = pulp.LpStatus[model.status]

    # ── Extract results ───────────────────────────────────────────────────────
    schedule: dict[int, list[int]] = {t: [] for t in T}
    total_npv = 0.0
    npv_by_period: dict[int, float] = {t: 0.0 for t in T}
    grade_sum_by_period: dict[int, float] = {t: 0.0 for t in T}
    count_by_period: dict[int, int] = {t: 0 for t in T}

    for i in block_ids:
        for t in T:
            val = pulp.value(x[(i, t)])
            if val is not None and val > 0.5:
                schedule[t].append(i)
                discounted = block_by_id[i]["npv"] * discount[t]
                total_npv += discounted
                npv_by_period[t] += discounted
                grade_sum_by_period[t] += block_by_id[i]["grade"]
                count_by_period[t] += 1

    blocks_mined = sum(len(v) for v in schedule.values())

    utilization = {
        t: round(len(schedule[t]) / params.capacity_per_period * 100, 1)
        for t in T
    }
    avg_grade = {
        t: round(grade_sum_by_period[t] / count_by_period[t], 3)
        if count_by_period[t] > 0 else 0.0
        for t in T
    }

    return OptimizationResult(
        status=status,
        total_npv=round(total_npv, 2),
        schedule=schedule,
        blocks_mined=blocks_mined,
        blocks_available=n_blocks,
        utilization_by_period=utilization,
        avg_grade_by_period=avg_grade,
        npv_by_period={t: round(v, 2) for t, v in npv_by_period.items()},
        solver_message=f"PuLP/CBC solver — status: {status}",
        model_stats={
            "num_variables": len(x),
            "num_constraints": len(model.constraints),
            "num_blocks_input": n_blocks,
            "num_periods": params.num_periods,
        },
    )


def result_to_dict(result: OptimizationResult) -> dict:
    """Serialize OptimizationResult to a JSON-safe dict."""
    return {
        "status": result.status,
        "total_npv": result.total_npv,
        "blocks_mined": result.blocks_mined,
        "blocks_available": result.blocks_available,
        "schedule": {str(k): v for k, v in result.schedule.items()},
        "utilization_by_period": {str(k): v for k, v in result.utilization_by_period.items()},
        "avg_grade_by_period": {str(k): v for k, v in result.avg_grade_by_period.items()},
        "npv_by_period": {str(k): v for k, v in result.npv_by_period.items()},
        "solver_message": result.solver_message,
        "model_stats": result.model_stats,
    }


if __name__ == "__main__":
    # Quick self-test
    import sys
    sys.path.insert(0, ".")
    from data_generator import generate_mine_blocks, generate_precedence_constraints

    print("🔧 Running optimizer self-test...")
    blocks = generate_mine_blocks(num_blocks=20)
    precedences = generate_precedence_constraints(blocks)

    params = OptimizationParams(
        num_periods=3,
        capacity_per_period=8,
        discount_rate=0.10,
        min_grade_target=1.5,
    )

    result = solve_mine_schedule(blocks, params, precedences)

    print(f"Status:       {result.status}")
    print(f"Total NPV:    ${result.total_npv:.2f}k")
    print(f"Blocks mined: {result.blocks_mined} / {result.blocks_available}")
    for t, sched in result.schedule.items():
        print(f"  Period {t}: blocks {sched}  |  NPV ${result.npv_by_period[t]:.2f}k  |  Grade {result.avg_grade_by_period[t]} g/t")
