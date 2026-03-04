"""
Optimizer: greedy hourly controller that selects price states for Centre and Border.

For each hour:
1. Determine demand regime from lambda.
2. Enumerate allowed state pairs.
3. For each candidate pair, estimate performance over next H hours via fast rollout.
4. Choose pair maximizing: Score = sum(J_h) + alpha * Revenue_h
5. Revenue safeguard: penalize low-price states if cumulative revenue is below target.

Objective per hour: J_t = -w_c * Occ_Centre + w_r * Occ_Border - w_s * Occ_Street

Supports three target modes (set via config["optimization"]["target_mode"]):
  - "occupancy_targets": penalize deviation from per-regime occupancy targets (default)
  - "flow_distribution": penalize deviation from desired car distribution across facilities
  - "max_switch": penalize probability shifts exceeding max limits vs baseline
"""

import numpy as np
from .choice import FACILITIES, get_choice_probs, get_flow_matrix
from .pricing import get_allowed_states, compute_car_revenue, get_multiplier


def compute_objective(occupancy: dict, config: dict) -> float:
    """Compute the weighted objective J_t for one hour."""
    w = config["optimization"]["objective_weights"]
    
    return (-w["w_c"] * occupancy["Centre"]
            + w["w_r"] * occupancy["Border"]
            - w["w_s"] * occupancy["Street"])


def _compute_target_penalty_occupancy(
    est_occ: dict, capacities: dict, regime: str, occ_targets: dict
) -> float:
    """Option 1: penalize deviation from per-regime occupancy targets."""
    penalty = 0.0
    for fac in ["Centre", "Border"]:
        if fac in occ_targets:
            target = occ_targets[fac][regime]
            actual_rate = est_occ[fac] / capacities[fac]
            penalty -= abs(actual_rate - target) * 0.5
    return penalty


def _compute_target_penalty_flow_distribution(
    probs: np.ndarray, flow_targets: dict
) -> float:
    """Option 2: penalize deviation of choice probabilities from desired distribution.

    probs is the 4-element probability vector [Centre, Border, Competitor, Street].
    flow_targets is e.g. {"Centre": 0.25, "Border": 0.30, ...}.
    """
    penalty = 0.0
    for fi, fac in enumerate(FACILITIES):
        if fac in flow_targets:
            target = flow_targets[fac]
            penalty -= abs(probs[fi] - target) * 0.5
    return penalty


def _compute_target_penalty_max_switch(
    probs: np.ndarray, baseline_probs: np.ndarray, max_switch_cfg: dict
) -> float:
    """Option 3: strongly penalize probability shifts exceeding max-switch limits.

    Limits how much probability mass can shift away from Centre or Street.
    - centre_to_border_pct: max fraction of Centre's baseline prob that can leave
    - street_to_border_pct: max fraction of Street's baseline prob that can leave

    E.g. if baseline Centre prob = 0.30 and limit = 0.05, at most 0.05 * 0.30 = 0.015
    of probability can shift from Centre to Border.  Centre prob cannot drop below
    0.30 - 0.015 = 0.285.

    Uses a penalty weight of 500 per unit excess (matching the scale of the
    occupancy objective, which is in the hundreds).
    """
    PENALTY_WEIGHT = 500.0  # strong but not infinite

    # Facility indices: Centre=0, Border=1, Competitor=2, Street=3
    centre_shift = max(0.0, baseline_probs[0] - probs[0])  # how much left Centre
    street_shift = max(0.0, baseline_probs[3] - probs[3])  # how much left Street

    max_centre = max_switch_cfg["centre_to_border_pct"] * baseline_probs[0]
    max_street = max_switch_cfg["street_to_border_pct"] * baseline_probs[3]

    penalty = 0.0
    if centre_shift > max_centre:
        penalty -= (centre_shift - max_centre) * PENALTY_WEIGHT
    if street_shift > max_street:
        penalty -= (street_shift - max_street) * PENALTY_WEIGHT
    return penalty


def generate_optimized_schedule(
    config: dict,
    demand: dict,
    flow_matrix: np.ndarray,
    baseline_revenue: float,
    rng: np.random.Generator,
) -> dict:
    """
    Generate an optimized price schedule using a greedy controller.
    
    Uses a simplified approach: for each hour, evaluate candidate state pairs
    based on current occupancy and demand regime, without a full rollout simulation
    (for runtime efficiency). The controller uses heuristic scoring that considers:
    - Occupancy targets vs current occupancy
    - Revenue safeguard
    - Event periods
    
    Returns dict mapping hour -> {"Centre": state, "Border": state}
    """
    n_hours = config["hours_per_year"]
    opt_cfg = config["optimization"]
    alpha = opt_cfg["alpha_revenue"]
    revenue_floor = opt_cfg["revenue_floor_pct"]
    revenue_penalty = opt_cfg["revenue_penalty_weight"]
    capacities = {f: config["facilities"][f]["capacity"] for f in FACILITIES}

    # ── target mode dispatch ──────────────────────────────────────────
    # Switch: "occupancy_targets" | "flow_distribution" | "max_switch"
    target_mode = opt_cfg.get("target_mode", "max_switch")

    # Option 1 data
    occ_targets = opt_cfg.get("occupancy_targets", {})

    # Option 2 data
    flow_targets = opt_cfg.get("flow_distribution_targets", {})

    # Option 3 data
    max_switch_cfg = opt_cfg.get("max_switch_limits", {})
    baseline_probs = get_choice_probs(flow_matrix, "mid", "mid")  # baseline = mid/mid
    # ──────────────────────────────────────────────────────────────────

    schedule = {}
    cumulative_revenue = 0.0
    expected_hourly_baseline_rev = baseline_revenue / n_hours
    
    # Track occupancy for heuristic decisions
    current_occupancy = {f: 0 for f in FACILITIES}
    departure_schedule = {}
    
    for h in range(n_hours):
        # Process departures
        if h in departure_schedule:
            for fac, count in departure_schedule[h].items():
                current_occupancy[fac] -= count
                current_occupancy[fac] = max(0, current_occupancy[fac])
        
        is_event = bool(demand["is_event"][h])
        regime = demand["regimes"][h]
        arrivals_count = int(demand["arrivals"][h])
        durations = demand["durations"][h]
        
        allowed_states = get_allowed_states(is_event)
        
        # Revenue progress: fraction of year elapsed vs fraction of revenue earned
        year_progress = (h + 1) / n_hours
        target_cumulative = baseline_revenue * revenue_floor * year_progress
        revenue_gap = target_cumulative - cumulative_revenue  # positive = behind target
        
        best_score = -np.inf
        best_pair = ("mid", "mid")
        
        for cs in allowed_states:
            for bs in allowed_states:
                # Get choice probabilities for this state pair
                probs = get_choice_probs(flow_matrix, cs, bs)
                
                # Estimate revenue from arrivals
                est_revenue = 0.0
                for i in range(min(arrivals_count, len(durations))):
                    dur = int(durations[i])
                    for fi, fac in enumerate(FACILITIES):
                        state = cs if fac == "Centre" else (bs if fac == "Border" else "mid")
                        est_revenue += probs[fi] * compute_car_revenue(fac, state, dur, config)
                
                # Estimate post-arrival occupancy
                est_occ = {}
                for fi, fac in enumerate(FACILITIES):
                    new_cars = int(probs[fi] * arrivals_count)
                    est_occ[fac] = current_occupancy[fac] + new_cars
                    est_occ[fac] = min(est_occ[fac], capacities[fac])
                
                # Occupancy objective (always active — drives directional goal)
                obj = compute_objective(est_occ, config)
                
                # ── target penalty (mode-dependent) ───────────────────
                if target_mode == "occupancy_targets":
                    target_penalty = _compute_target_penalty_occupancy(
                        est_occ, capacities, regime, occ_targets
                    )
                elif target_mode == "flow_distribution":
                    target_penalty = _compute_target_penalty_flow_distribution(
                        probs, flow_targets
                    )
                elif target_mode == "max_switch":
                    target_penalty = _compute_target_penalty_max_switch(
                        probs, baseline_probs, max_switch_cfg
                    )
                else:
                    raise ValueError(f"Unknown target_mode: {target_mode!r}")
                # ──────────────────────────────────────────────────────
                
                # Revenue component
                dynamic_alpha = alpha * 10.0 if revenue_gap > 0 else alpha
                rev_score = dynamic_alpha * est_revenue
                
                # Revenue safeguard
                safeguard = 0.0
                
                # Total Score Definition
                score = obj + rev_score + target_penalty + safeguard
                
                if score > best_score:
                    best_score = score
                    best_pair = (cs, bs)
        
        schedule[h] = {"Centre": best_pair[0], "Border": best_pair[1]}
        
        # Simulate this hour roughly for tracking
        probs = get_choice_probs(flow_matrix, best_pair[0], best_pair[1])
        for i in range(min(arrivals_count, len(durations))):
            dur = int(durations[i])
            # Probabilistic assignment (simplified tracking)
            chosen_fac_idx = rng.choice(len(FACILITIES), p=probs)
            fac = FACILITIES[chosen_fac_idx]
            
            if current_occupancy[fac] < capacities[fac]:
                current_occupancy[fac] += 1
                dep_hour = h + dur
                if dep_hour < n_hours:
                    if dep_hour not in departure_schedule:
                        departure_schedule[dep_hour] = {f: 0 for f in FACILITIES}
                    departure_schedule[dep_hour][fac] += 1
                
                state = best_pair[0] if fac == "Centre" else (best_pair[1] if fac == "Border" else "mid")
                cumulative_revenue += compute_car_revenue(fac, state, dur, config)
    
    return schedule
