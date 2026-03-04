"""
Pricing logic: state multipliers, price computation, and revenue calculation.

Dynamic facilities (Centre, Border) have 4 price states:
  low (0.9×mid), mid (1.0×mid), peak (1.1×mid), event (1.3×mid).
  
Fixed facilities (Competitor, Street) always use baseline prices.

Price depends on:
  - Facility
  - State at entry time (for dynamic facilities)
  - Duration bucket (<4h vs >=4h)
"""

from .choice import STATES


def get_multiplier(state: str, config: dict) -> float:
    """Get the price multiplier for a given state."""
    return config["state_multipliers"][state]


def compute_price_per_hour(facility: str, state: str, duration: int, config: dict) -> float:
    """
    Compute the price per hour a car pays.
    
    For dynamic facilities, applies the state multiplier to the baseline rate.
    For fixed facilities, uses the baseline rate directly.
    """
    bp = config["baseline_prices"][facility]
    threshold = bp["long_threshold_h"]

    if duration < threshold:
        base_rate = bp["short_rate"]
    else:
        base_rate = bp["long_rate"]

    if config["facilities"][facility]["dynamic"]:
        multiplier = get_multiplier(state, config)
        return base_rate * multiplier
    else:
        return base_rate


def compute_car_revenue(facility: str, state: str, duration: int, config: dict) -> float:
    """Compute total revenue for one car."""
    price_per_hour = compute_price_per_hour(facility, state, duration, config)
    return price_per_hour * duration


def get_allowed_states(is_event_hour: bool) -> list:
    """Return list of allowed pricing states for dynamic facilities."""
    if is_event_hour:
        return ["low", "mid", "peak", "event"]
    else:
        return ["low", "mid", "peak"]
