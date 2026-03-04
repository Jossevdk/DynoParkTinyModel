"""
Simulation engine: runs one year of hourly parking simulation.

Tracks per-facility occupancy, entries, turnaways, revenue, and price states.
Cars occupy slots for their sampled duration starting from their entry hour.
"""

import numpy as np
from datetime import datetime, timedelta
from .choice import FACILITIES, get_choice_probs, route_cars, get_flow_matrix
from .pricing import compute_car_revenue, compute_price_per_hour


def run_simulation(
    config: dict,
    demand: dict,
    flow_matrix: np.ndarray,
    price_schedule: dict,
    rng: np.random.Generator,
) -> list:
    """
    Run the hourly simulation for one year.
    
    Args:
        config: configuration dict
        demand: output from generate_demand()
        flow_matrix: 16x4 flow matrix for this scenario
        price_schedule: dict mapping hour -> {"Centre": state_str, "Border": state_str}
                        For baseline, all hours map to "mid".
        rng: numpy random generator
    
    Returns:
        List of dicts, one per (hour, facility) combination.
    """
    n_hours = config["hours_per_year"]
    capacities = {f: config["facilities"][f]["capacity"] for f in FACILITIES}
    year = config["year"]
    start_dt = datetime(year, 1, 1)

    # Occupancy tracking: for each facility, track departure times of parked cars
    # Use a simpler approach: track occupancy count per hour
    # departure_schedule[hour] = {facility: count_of_cars_departing}
    departure_schedule = {}

    current_occupancy = {f: 0 for f in FACILITIES}
    records = []

    for h in range(n_hours):
        dt = start_dt + timedelta(hours=h)
        timestamp = dt.isoformat()

        # Process departures for this hour
        if h in departure_schedule:
            for fac, count in departure_schedule[h].items():
                current_occupancy[fac] -= count
                current_occupancy[fac] = max(0, current_occupancy[fac])

        # Get price states
        centre_state = price_schedule[h]["Centre"]
        border_state = price_schedule[h]["Border"]

        # Get choice probabilities
        probs = get_choice_probs(flow_matrix, centre_state, border_state)

        # Number of arrivals
        n_arrivals = int(demand["arrivals"][h])
        durations = demand["durations"][h]

        # Route cars
        result = route_cars(n_arrivals, probs, current_occupancy, capacities, rng)
        assignments = result["assignments"]
        turnaways = result["turnaways"]

        # Process entries: assign durations to each facility's cars
        revenue_per_facility = {f: 0.0 for f in FACILITIES}
        avg_price_per_facility = {f: 0.0 for f in FACILITIES}

        # Distribute durations proportionally
        car_idx = 0
        for fac in FACILITIES:
            n_fac = assignments[fac]
            if n_fac == 0:
                continue

            fac_durations = durations[car_idx:car_idx + n_fac] if car_idx + n_fac <= len(durations) else durations[car_idx:]
            car_idx += n_fac

            # Handle case where we run out of pre-sampled durations
            if len(fac_durations) < n_fac:
                extra = n_fac - len(fac_durations)
                extra_durs = rng.choice(
                    config["demand"]["duration_values"],
                    size=extra,
                    p=np.array(config["demand"]["duration_probabilities"]) / sum(config["demand"]["duration_probabilities"])
                )
                fac_durations = np.concatenate([fac_durations, extra_durs])

            # Determine state for this facility
            if fac == "Centre":
                state = centre_state
            elif fac == "Border":
                state = border_state
            else:
                state = "mid"  # fixed pricing facilities

            # Calculate revenue and schedule departures
            total_rev = 0.0
            total_price = 0.0
            for dur in fac_durations:
                dur = int(dur)
                rev = compute_car_revenue(fac, state, dur, config)
                total_rev += rev
                total_price += compute_price_per_hour(fac, state, dur, config)

                # Schedule departure
                dep_hour = h + dur
                if dep_hour < n_hours:
                    if dep_hour not in departure_schedule:
                        departure_schedule[dep_hour] = {f: 0 for f in FACILITIES}
                    departure_schedule[dep_hour][fac] += 1

            revenue_per_facility[fac] = total_rev
            avg_price_per_facility[fac] = total_price / n_fac if n_fac > 0 else 0.0

            # Update occupancy
            current_occupancy[fac] += n_fac

        # Record data for each facility
        for fac in FACILITIES:
            cap = capacities[fac]
            occ = current_occupancy[fac]
            if fac == "Centre":
                state = centre_state
            elif fac == "Border":
                state = border_state
            else:
                state = "fixed"

            # Compute a nominal 1-hour price for charting to avoid duration-mix artifacts
            nom_price = compute_price_per_hour(fac, state, 1, config)

            records.append({
                "timestamp": timestamp,
                "hour": h,
                "facility": fac,
                "capacity": cap,
                "occupancy": occ,
                "occupancy_rate": occ / cap if cap > 0 else 0.0,
                "entries": assignments[fac],
                "turnaways": turnaways if fac == FACILITIES[0] else 0,  # count once
                "price_state": state,
                "nominal_price": round(nom_price, 2),
                "avg_price_per_hour_for_entries": round(avg_price_per_facility[fac], 4),
                "revenue_this_hour": round(revenue_per_facility[fac], 2),
            })

    return records


def make_baseline_schedule(config: dict) -> dict:
    """Create a price schedule where Centre and Border are always 'mid'."""
    n_hours = config["hours_per_year"]
    return {h: {"Centre": "mid", "Border": "mid"} for h in range(n_hours)}
