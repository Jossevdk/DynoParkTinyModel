"""
DynoPark Tiny Model — Run All Scenarios

Orchestrates the full pipeline:
1. Load configuration
2. Generate shared demand realization
3. Run baseline simulation (fixed prices)
4. For each elasticity scenario (low, medium, high):
   a. Optimize price schedule
   b. Run optimized simulation
   c. Compute metrics and export data
   d. Generate standalone HTML dashboard
5. Validate constraints
"""

import json
import os
import time
import numpy as np
import pandas as pd

# Add project root to path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parking.demand import generate_demand
from parking.choice import get_flow_matrix, FACILITIES
from parking.sim import run_simulation, make_baseline_schedule
from parking.optimize import generate_optimized_schedule
from parking.metrics import hourly_to_dataframe, compute_summary_kpis
from parking.io import export_csv, export_json, prepare_dashboard_data, generate_dashboard_html


def load_config(path: str = None) -> dict:
    """Load configuration from JSON file."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(path) as f:
        return json.load(f)


def validate_results(baseline_df: pd.DataFrame, optimized_df: pd.DataFrame, scenario: str, config: dict):
    """Run validation checks on the simulation results."""
    n_hours = config["hours_per_year"]
    n_facilities = len(FACILITIES)
    expected_rows = n_hours * n_facilities

    # Check data completeness
    assert len(baseline_df) == expected_rows, \
        f"Baseline has {len(baseline_df)} rows, expected {expected_rows}"
    assert len(optimized_df) == expected_rows, \
        f"Optimized ({scenario}) has {len(optimized_df)} rows, expected {expected_rows}"

    # Check no negative occupancy
    assert (baseline_df["occupancy"] >= 0).all(), "Negative occupancy in baseline"
    assert (optimized_df["occupancy"] >= 0).all(), f"Negative occupancy in {scenario}"

    # Check revenue constraint: optimized >= 95% of baseline
    base_rev = baseline_df["revenue_this_hour"].sum()
    opt_rev = optimized_df["revenue_this_hour"].sum()
    floor = config["optimization"]["revenue_floor_pct"]
    pct = opt_rev / base_rev if base_rev > 0 else 0

    print(f"  [{scenario}] Revenue: baseline={base_rev:.2f}, optimized={opt_rev:.2f}, "
          f"ratio={pct:.4f} (floor={floor})")

    if pct < floor:
        print(f"  ⚠️  WARNING: Revenue constraint not met for {scenario}! "
              f"{pct:.2%} < {floor:.2%}. Continuing anyway.")
    else:
        print(f"  ✓  Revenue constraint met for {scenario}.")


def main():
    start_time = time.time()
    print("=" * 60)
    print("DynoPark Tiny Model — Dynamic Parking Price Optimization")
    print("=" * 60)

    # 1. Load config
    config = load_config()
    seed = config["random_seed"]
    scenarios = ["low", "medium", "high"]

    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "data")
    dash_dir = os.path.join(project_dir, "dashboards")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(dash_dir, exist_ok=True)

    # 2. Generate shared demand realization
    print("\n[1/4] Generating demand realization...")
    demand_rng = np.random.default_rng(seed)
    demand = generate_demand(config, demand_rng)
    total_arrivals = int(demand["arrivals"].sum())
    event_hours = int(demand["is_event"].sum())
    print(f"  Total arrivals: {total_arrivals:,}")
    print(f"  Event hours: {event_hours}")
    print(f"  Demand regimes: low={np.sum(demand['regimes']=='low')}, "
          f"high={np.sum(demand['regimes']=='high')}, "
          f"peak={np.sum(demand['regimes']=='peak')}")

    # 3. Run baseline simulation (same for all scenarios, using mid flow matrix from medium)
    print("\n[2/4] Running baseline simulation...")
    baseline_schedule = make_baseline_schedule(config)

    # Use the medium flow matrix for baseline (all states = mid)
    baseline_flow = get_flow_matrix(config, "medium")
    baseline_rng = np.random.default_rng(seed + 1000)
    baseline_records = run_simulation(config, demand, baseline_flow, baseline_schedule, baseline_rng)
    baseline_df = hourly_to_dataframe(baseline_records)

    base_rev = baseline_df["revenue_this_hour"].sum()
    print(f"  Baseline total revenue: €{base_rev:,.2f}")
    print(f"  Baseline records: {len(baseline_df)}")

    # Export baseline
    export_csv(baseline_df, os.path.join(data_dir, "static_baseline.csv"))

    # 4. Run optimized simulations for each scenario
    print("\n[3/4] Running optimized simulations...")
    for scenario in scenarios:
        print(f"\n  --- Scenario: {scenario.upper()} elasticity ---")
        t0 = time.time()

        flow_matrix = get_flow_matrix(config, scenario)

        # Optimize price schedule
        print(f"    Optimizing price schedule...")
        opt_rng = np.random.default_rng(seed + 2000 + hash(scenario) % 1000)
        optimized_schedule = generate_optimized_schedule(
            config, demand, flow_matrix, base_rev, opt_rng
        )

        # Run simulation with optimized schedule
        print(f"    Running optimized simulation...")
        sim_rng = np.random.default_rng(seed + 1000)  # Same RNG seed as baseline for fair comparison
        optimized_records = run_simulation(
            config, demand, flow_matrix, optimized_schedule, sim_rng
        )
        optimized_df = hourly_to_dataframe(optimized_records)

        opt_rev = optimized_df["revenue_this_hour"].sum()
        print(f"    Optimized revenue: €{opt_rev:,.2f} ({opt_rev/base_rev*100:.1f}% of baseline)")

        # Validate
        validate_results(baseline_df, optimized_df, scenario, config)

        # Export
        export_csv(optimized_df, os.path.join(data_dir, f"dynamic_optimized_{scenario}.csv"))

        # Summary KPIs
        summary = compute_summary_kpis(baseline_df, optimized_df, scenario)
        export_json(summary, os.path.join(data_dir, f"summary_{scenario}.json"))

        # Generate dashboard
        print(f"    Generating dashboard...")
        dashboard_data = prepare_dashboard_data(baseline_df, optimized_df, summary, config)
        generate_dashboard_html(
            dashboard_data, scenario,
            os.path.join(dash_dir, f"dashboard_{scenario}.html"),
            year=config["year"]
        )

        t1 = time.time()
        print(f"    Scenario {scenario} completed in {t1-t0:.1f}s")

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"All scenarios completed in {elapsed:.1f}s")
    print(f"\nOutputs:")
    print(f"  Data:       {data_dir}/")
    print(f"  Dashboards: {dash_dir}/")
    print(f"\nOpen any dashboard_*.html in a browser to view results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
