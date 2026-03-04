"""
Choice model: routes arriving cars to facilities using flow matrices.

Flow matrices are 16x4 (16 state-pair combinations × 4 facilities).
Row index = centre_state_idx * 4 + border_state_idx
State indices: low=0, mid=1, peak=2, event=3.
Columns: [Centre, Border, Competitor, Street].

When a facility is full, its probability is set to 0 and the row is
renormalized among remaining open facilities.
"""

import numpy as np

STATES = ["low", "mid", "peak", "event"]
STATE_IDX = {s: i for i, s in enumerate(STATES)}
FACILITIES = ["Centre", "Border", "Competitor", "Street"]
FAC_IDX = {f: i for i, f in enumerate(FACILITIES)}


def get_flow_matrix(config: dict, scenario: str) -> np.ndarray:
    """Load and normalize the flow matrix for a given scenario.
    Returns ndarray of shape (16, 4) with rows summing to 1."""
    raw = np.array(config["flow_matrices"][scenario]["matrix"], dtype=float)
    assert raw.shape == (16, 4), f"Flow matrix must be 16x4, got {raw.shape}"
    # Normalize rows to sum to 1
    row_sums = raw.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0  # avoid division by zero
    return raw / row_sums


def get_choice_probs(flow_matrix: np.ndarray, centre_state: str, border_state: str) -> np.ndarray:
    """Look up the 4-element probability vector for a given state pair."""
    ci = STATE_IDX[centre_state]
    bi = STATE_IDX[border_state]
    row_idx = ci * 4 + bi
    return flow_matrix[row_idx].copy()


def route_cars(
    n_cars: int,
    probs: np.ndarray,
    occupancy: dict,
    capacities: dict,
    rng: np.random.Generator,
) -> dict:
    """
    Route n_cars to facilities.
    Returns dict with:
        - assignments: dict facility_name -> count of cars routed
        - turnaways: int count of cars that could not park anywhere
    """
    assignments = {f: 0 for f in FACILITIES}
    turnaways = 0

    if n_cars == 0:
        return {"assignments": assignments, "turnaways": turnaways}

    # Vectorized initial choices
    initial_choices = rng.choice(len(FACILITIES), size=n_cars, p=probs)

    for choice_idx in initial_choices:
        facility = FACILITIES[choice_idx]

        if occupancy[facility] + assignments[facility] < capacities[facility]:
            assignments[facility] += 1
        else:
            # Facility is full, re-route once
            fallback_probs = probs.copy()
            # Set full facilities to 0
            for fi, fn in enumerate(FACILITIES):
                if occupancy[fn] + assignments[fn] >= capacities[fn]:
                    fallback_probs[fi] = 0.0

            total = fallback_probs.sum()
            if total > 0:
                fallback_probs /= total
                new_choice = rng.choice(len(FACILITIES), p=fallback_probs)
                new_facility = FACILITIES[new_choice]
                if occupancy[new_facility] + assignments[new_facility] < capacities[new_facility]:
                    assignments[new_facility] += 1
                else:
                    turnaways += 1
            else:
                turnaways += 1

    return {"assignments": assignments, "turnaways": turnaways}
