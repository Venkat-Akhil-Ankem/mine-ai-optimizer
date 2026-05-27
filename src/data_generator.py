"""
data_generator.py
-----------------
Generates synthetic open-pit mine block datasets for testing and demonstration.

Each "block" represents a unit of ore in the mine (think of it as a 3D cube of rock).
Real mines have thousands of blocks; here we simulate small datasets for demonstration.
"""

import json
import random
import numpy as np
from pathlib import Path


def generate_mine_blocks(
    num_blocks: int = 20,
    seed: int = 42,
    grade_mean: float = 1.8,
    grade_std: float = 0.6,
    tonnage_mean: float = 1000.0,
    tonnage_std: float = 200.0,
    metal_price: float = 50.0,   # $ per unit of metal
    mining_cost: float = 8.0,    # $ per tonne
    processing_cost: float = 12.0,
) -> list[dict]:
    """
    Generate a list of synthetic mine blocks with realistic attributes.

    Parameters
    ----------
    num_blocks      : number of ore blocks to generate
    seed            : random seed for reproducibility
    grade_mean      : mean ore grade (g/t or %)
    grade_std       : standard deviation of ore grade
    tonnage_mean    : mean tonnes per block
    tonnage_std     : std dev of tonnes per block
    metal_price     : revenue per unit of recovered metal
    mining_cost     : cost per tonne to mine
    processing_cost : cost per tonne to process

    Returns
    -------
    List of block dicts with keys:
        id, grade, tonnage, npv, row, col, bench
    """
    rng = np.random.default_rng(seed)

    blocks = []
    grid_size = max(4, int(np.ceil(np.sqrt(num_blocks))))

    for i in range(num_blocks):
        grade = float(max(0.1, rng.normal(grade_mean, grade_std)))
        tonnage = float(max(100.0, rng.normal(tonnage_mean, tonnage_std)))

        # Revenue = grade × tonnage × recovery_rate × metal_price
        recovery_rate = 0.85
        revenue = grade * tonnage * recovery_rate * metal_price / 1000.0

        # Cost = (mining_cost + processing_cost) × tonnage / 1000
        cost = (mining_cost + processing_cost) * tonnage / 1000.0

        # NPV of block (undiscounted base value)
        npv = round(revenue - cost, 2)

        # Spatial position in the pit (row, col, bench/level)
        row = i // grid_size
        col = i % grid_size
        bench = row // 2  # deeper benches have higher row numbers

        blocks.append({
            "id": i,
            "name": f"Block_{i:03d}",
            "grade": round(grade, 3),        # ore grade (g/t)
            "tonnage": round(tonnage, 1),    # tonnes
            "npv": npv,                       # net present value ($k)
            "row": row,
            "col": col,
            "bench": bench,
            "is_waste": npv < 0,             # waste block if NPV negative
        })

    return blocks


def generate_precedence_constraints(blocks: list[dict]) -> list[tuple[int, int]]:
    """
    Generate simple bench-mining precedence constraints.

    In open-pit mining, you cannot mine a deep block before mining
    the blocks above it (slope stability). Here we enforce:
      block at bench b must be preceded by its neighbor at bench b-1.

    Returns list of (predecessor_id, successor_id) tuples.
    """
    precedences = []
    block_map = {(b["row"], b["col"]): b["id"] for b in blocks}

    for block in blocks:
        if block["bench"] > 0:
            # Block above (one row up, same column)
            above_row = block["row"] - 1
            above_key = (above_row, block["col"])
            if above_key in block_map:
                precedences.append((block_map[above_key], block["id"]))

    return precedences


def save_sample_data(output_dir: str = "data", num_blocks: int = 20) -> dict:
    """Generate and save sample data files to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    blocks = generate_mine_blocks(num_blocks=num_blocks)
    precedences = generate_precedence_constraints(blocks)

    dataset = {
        "metadata": {
            "num_blocks": num_blocks,
            "num_ore_blocks": sum(1 for b in blocks if not b["is_waste"]),
            "num_waste_blocks": sum(1 for b in blocks if b["is_waste"]),
            "total_npv_potential": round(sum(b["npv"] for b in blocks if not b["is_waste"]), 2),
            "avg_grade": round(sum(b["grade"] for b in blocks) / len(blocks), 3),
        },
        "blocks": blocks,
        "precedences": [[p[0], p[1]] for p in precedences],
    }

    blocks_path = output_path / "sample_blocks.json"
    with open(blocks_path, "w") as f:
        json.dump(dataset, f, indent=2)

    # Also save a scenario config
    scenario = {
        "name": "Small Open-Pit Demo",
        "description": "A 20-block, 3-period open-pit mine scheduling scenario for demonstration.",
        "num_blocks": num_blocks,
        "num_periods": 3,
        "capacity_per_period": 8,
        "min_grade_target": 1.5,
        "discount_rate": 0.10,
    }
    scenario_path = output_path / "sample_scenario.json"
    with open(scenario_path, "w") as f:
        json.dump(scenario, f, indent=2)

    print(f"✅ Saved {num_blocks} blocks → {blocks_path}")
    print(f"✅ Saved scenario config → {scenario_path}")
    return dataset


if __name__ == "__main__":
    data = save_sample_data()
    print(f"\nSample stats:")
    m = data["metadata"]
    print(f"  Ore blocks:  {m['num_ore_blocks']}")
    print(f"  Waste blocks:{m['num_waste_blocks']}")
    print(f"  Total potential NPV: ${m['total_npv_potential']}k")
    print(f"  Average grade: {m['avg_grade']} g/t")
